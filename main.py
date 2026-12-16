import json
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from itertools import product
from typing import Dict, List, Optional, Tuple

import uvicorn
from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel


class LawLink(BaseModel):
    law_id: Optional[int] = None
    article: Optional[str] = None
    point_article: Optional[str] = None
    subpoint_article: Optional[str] = None


class LinksResponse(BaseModel):
    links: List[LawLink]


class TextRequest(BaseModel):
    text: str


_QUOTES_RE = re.compile(r"[«»“”„‟\"‹›‚‘’`']")
_DASHES_RE = re.compile(r"[‐‑‒–—―−]")
_SPACES_RE = re.compile(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]")
_NUM_SIGN_RE = re.compile(r"(?:№|(?<![a-zа-я])no?)\s*\.?\s*(?=\d)")
_MONTHS = {
    "январ": "01", "феврал": "02", "март": "03", "апрел": "04", "ма": "05",
    "июн": "06", "июл": "07", "август": "08", "сентябр": "09", "октябр": "10",
    "ноябр": "11", "декабр": "12",
}
_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(январ|феврал|март|апрел|ма|июн|июл|август|сентябр|октябр|ноябр|декабр)"
    r"[а-я]*\s+(\d{4})"
)
_NUM_DATE_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b")
_DOC_NUM_RE = re.compile(r"(?<![\d.])(\d+)\s*-\s*(фз|рп|кз|фкз|[iv]{1,3})(?![a-zа-я])")
_DOC_NUM_REV_RE = re.compile(r"(?<![a-zа-я])(фз|фкз)\s*-\s*(\d+)(?![\d.])")
_TOKEN_RE = re.compile(r"\d+-(?:фкз|фз|рп|кз|[iv]{1,3})|\d+(?:[./]\d+)*|[a-zа-я]+|[\",.;:()\-]")

_LAT2CYR = str.maketrans("aceopxkmtbhy", "асеорхкмтвну")
_CYR_RE = re.compile(r"[а-я]")

_ENDINGS = sorted(
    """
    иями ями ами ией ием иям иях ого его ому ему ыми ими ой ей ий ый ая яя ое ее ые ие ых их ым им
    ую юю ом ем ам ям ах ях ов ев ью ия ии ию а я о е ы и у ю ь
    """.split(),
    key=len,
    reverse=True,
)


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    if len(word) <= 3 or not _CYR_RE.search(word):
        return word
    for end in _ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= (4 if end in ("ов", "ев") else 3):
            return word[: -len(end)]
    return word


def _date_sub(m: re.Match) -> str:
    year = m.group(3)
    if len(year) == 2:
        year = ("20" if int(year) < 30 else "19") + year
    return f"{int(m.group(1)):02d}.{int(m.group(2)):02d}.{year}"


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = _SPACES_RE.sub(" ", text)
    text = _QUOTES_RE.sub('"', text)
    text = _DASHES_RE.sub("-", text)
    text = _TEXT_DATE_RE.sub(lambda m: f"{int(m.group(1)):02d}.{_MONTHS[m.group(2)]}.{m.group(3)}", text)
    text = _NUM_DATE_RE.sub(_date_sub, text)
    text = _NUM_SIGN_RE.sub(" ", text)
    text = _DOC_NUM_REV_RE.sub(r"\2-\1", text)
    text = _DOC_NUM_RE.sub(r"\1-\2", text)
    return text


class Tok:
    __slots__ = ("kind", "text", "stem", "quoted")

    def __init__(self, kind: str, text: str, quoted: bool):
        self.kind = kind
        self.text = text
        self.stem = stem(text) if kind == "w" else text
        self.quoted = quoted


def tokenize(text: str) -> List[Tok]:
    toks: List[Tok] = []
    prev_quote = False
    for raw in _TOKEN_RE.findall(normalize(text)):
        c = raw[0]
        if c.isdigit():
            toks.append(Tok("n", raw, prev_quote))
        elif c.isalpha():
            if _CYR_RE.search(raw):
                raw = raw.translate(_LAT2CYR)
            toks.append(Tok("w", raw, prev_quote))
        else:
            toks.append(Tok("p", raw, prev_quote))
        prev_quote = raw == '"'
    return toks


def _deletes(word: str) -> List[str]:
    return [word[:i] + word[i + 1:] for i in range(len(word))]


_EXTRA_ALIASES = {
    4: ["ГрК РФ", "ГрК"],
    8: ["СК РФ", "СК России", "СК"],
    9: ["ТамК РФ", "ТмК РФ"],
    17: ["КоАП"],
    18: ["КАС РФ", "КАС"],
    19: ["КВВТ РФ", "КВВТ"],
    20: ["КТМ РФ", "КТМ"],
}

_TYPE_HINTS = {
    "федеральн": "fz", "фз": "fz", "указ": "ukaz", "распоряжен": "rasp", "рп": "rasp",
    "закон": "zakon", "фсбу": "fsbu", "пбу": "pbu", "положен": "pbu", "стандарт": "fsbu",
    "основ": "osnovy", "кодекс": "code",
}

_ALIAS_PARTS_RE = re.compile(
    r"^(?P<pre>[^№«]*?)\s*№\s*(?P<num>\S+)\s+от\s+(?P<date>\d\d\.\d\d\.\d{4})\s*(?P<title>«.*)?$"
)

_FUZZY_MIN = 5
_END = "$"
_END_Q = "$q"


class LawIndex:
    def __init__(self, aliases: Dict[str, List[str]]):
        self.trie: dict = {}
        self.vocab: set = set()
        self.keys: Dict[int, set] = {}
        self.types: Dict[int, set] = {}
        for sid, names in aliases.items():
            law_id = int(sid)
            keys: set = set()
            types: set = set()
            names = list(names) + _EXTRA_ALIASES.get(law_id, [])
            extra = []
            is_fz = any(n.startswith("Федеральный закон") for n in names)
            for name in names:
                if is_fz and name.startswith("«"):
                    extra.append(f"Закон {name}")
                m = _ALIAS_PARTS_RE.match(name)
                if m:
                    pre, num, date = m.group("pre"), m.group("num"), m.group("date")
                    title = m.group("title") or ""
                    extra.append(f"{pre} №{num} от {date}")
                    extra.append(f"{pre} от {date} №{num}")
                    if title:
                        extra.append(f"{pre} от {date} №{num} {title}")
            for name in names + extra:
                toks = [t for t in tokenize(name) if t.kind != "p"]
                if not toks:
                    continue
                title_only = name.lstrip()[:1] in "«\"“„"
                self._add([t.stem for t in toks], law_id, title_only)
                for t in toks:
                    if t.kind == "n":
                        keys.add(t.text)
                    elif t.stem in _TYPE_HINTS:
                        types.add(_TYPE_HINTS[t.stem])
                for m in re.finditer(r"№\s*(\d+-(?:ФЗ|рп))", name, re.I):
                    self._add([m.group(1).lower()], law_id, False)
            self.keys[law_id] = keys
            self.types[law_id] = types

        self.del_map: Dict[str, set] = {}
        for w in self.vocab:
            if len(w) >= 4:
                for d in _deletes(w):
                    self.del_map.setdefault(d, set()).add(w)
        self._fuzzy_cache: Dict[Tuple[str, str], Tuple[str, ...]] = {}

    def _add(self, stems: List[str], law_id: int, title_only: bool) -> None:
        node = self.trie
        for s in stems:
            node = node.setdefault(s, {})
            if not s[0].isdigit():
                self.vocab.add(s)
        node.setdefault(_END_Q if title_only else _END, set()).add(law_id)

    def _near(self, key: str, out: set) -> None:
        if key in self.vocab:
            out.add(key)
        out.update(self.del_map.get(key, ()))
        for d in _deletes(key):
            if d in self.vocab:
                out.add(d)
            out.update(self.del_map.get(d, ()))

    def fuzzy(self, raw: str, s: str) -> Tuple[str, ...]:
        if len(raw) < _FUZZY_MIN or not raw[0].isalpha():
            return ()
        key = (raw, s)
        hit = self._fuzzy_cache.get(key)
        if hit is not None:
            return hit
        cands: set = set()
        if len(s) >= _FUZZY_MIN:
            self._near(s, cands)
        for cut in range(max(4, len(raw) - 3), len(raw)):
            self._near(raw[:cut], cands)
        res = tuple(sorted(c for c in cands if c[0] == raw[0] and len(c) >= 4 and c != s))
        self._fuzzy_cache[key] = res
        return res

    def match_at(self, content: List[Tok], p: int) -> Optional[Tuple[int, set]]:
        best: Optional[Tuple[int, int, set]] = None
        quoted = content[p].quoted
        stack = [(self.trie, p, 0)]
        n = len(content)
        while stack:
            node, q, fz = stack.pop()
            if q > p and (fz == 0 or q - p >= 2) and (fz < 2 or q - p >= 6):
                ids = set(node.get(_END, ()))
                if quoted:
                    ids |= node.get(_END_Q, set())
                if ids and (best is None or (q, -fz) > (best[0], best[1])):
                    best = (q, -fz, ids)
            if q >= n:
                continue
            tok = content[q]
            s = tok.stem
            child = node.get(s)
            if child is not None:
                stack.append((child, q + 1, fz))
            if fz < 2 and tok.kind == "w":
                for alt in self.fuzzy(tok.text, s):
                    child = node.get(alt)
                    if child is not None:
                        stack.append((child, q + 1, fz + 1))
            if fz == 0 and q - p >= 3 and tok.kind == "w" and len(s) >= 5 and len(node) <= 6:
                for key, child in node.items():
                    if key != s and key[0] != "$" and not key[0].isdigit() and len(key) >= 4:
                        stack.append((child, q + 1, 2))
        if best is None:
            return None
        return best[0], best[2]

    def resolve(self, ids: set, context: List[Tok]) -> int:
        if len(ids) == 1:
            return next(iter(ids))
        words = {t.text for t in context if t.kind == "n"}
        types = {_TYPE_HINTS[t.stem] for t in context if t.stem in _TYPE_HINTS}
        return max(
            ids,
            key=lambda i: (len(self.keys[i] & words), len(self.types[i] & types), -i),
        )


ART, PT, SUB, ABZ = "art", "pt", "sub", "abz"
_LEVEL_RANK = {SUB: 0, PT: 1, ART: 2}


def _lev(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 1:
        return 2
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


_CASE_ENDS = ("", "а", "у", "ом", "е", "ы", "ов", "ам", "ами", "ах")
_MARKER_FORMS = (
    [(SUB, "pp", "подпункт" + e) for e in _CASE_ENDS]
    + [(ART, "st", f) for f in ("статья", "статьи", "статье", "статью", "статьей", "статей", "статьям", "статьями", "статьях")]
    + [(PT, "p", "пункт" + e) for e in _CASE_ENDS]
    + [(PT, "ch", f) for f in ("часть", "части", "частью", "частей", "частям", "частями", "частях")]
    + [(ABZ, "abz", "абзац" + e) for e in _CASE_ENDS]
)


@lru_cache(maxsize=50_000)
def marker(word: str) -> Optional[Tuple[str, str]]:
    w = word
    if w in ("ст", "стст", "статья", "стат"):
        return ART, "st"
    if w in ("пп", "ппп", "подп", "пдп", "подпп", "ппп"):
        return SUB, "pp"
    if w in ("п", "пункт", "пт"):
        return PT, "p"
    if w in ("ч", "чч"):
        return PT, "ch"
    if w in ("абз", "абзац"):
        return ABZ, "abz"
    if len(w) < 4:
        return None
    if w.startswith("подп"):
        return SUB, "pp"
    if w.startswith("стат"):
        return ART, "st"
    if w.startswith("пункт") or w.startswith("пунк") or w.startswith("пунт"):
        return PT, "p"
    if w.startswith("част"):
        return PT, "ch"
    if w.startswith("абзац"):
        return ABZ, "abz"
    for lvl, kind, form in _MARKER_FORMS:
        if (w[0] == form[0] or len(w) >= 7) and _lev(w, form) <= 1:
            return lvl, kind
    return None


_GAP_STEMS = {
    "федеральн", "закон", "фз", "указ", "президент", "распоряжен", "рп", "рф", "росс",
    "российск", "федерац", "от", "г", "год", "гг", "положен", "по", "бухгалтерск", "учет",
    "стандарт", "фсбу", "пбу", "ред", "редакц", "действующ", "в", "изм", "i", "ii",
}
_GAP_PUNCT = {",", ".", '"', "(", ")", "-", ":"}
_CONJ = {"и", "или"}
_CHAIN_SEP = {",", "в", "и", "или", ";", "а", "также", "к", "из", "по", "(", ")"}
_LETTER_RE = re.compile(r"^[а-я]$")
_LAT_LETTERS = set("aceopxbkmhty")


def _is_date(t: Tok) -> bool:
    return t.kind == "n" and t.text.count(".") == 2 and len(t.text.rsplit(".", 1)[-1]) == 4


def _value_kind(t: Tok) -> Optional[str]:
    if t.kind == "n":
        return "num" if t.text[-1].isdigit() and not _is_date(t) else None
    if t.kind == "w":
        if _LETTER_RE.match(t.text):
            return "let"
        if len(t.text) == 1 and t.text in _LAT_LETTERS:
            return "let"
    return None


def _letter(t: Tok) -> str:
    return t.text.translate(_LAT2CYR)


class Detector:
    def __init__(self, aliases: Dict[str, List[str]]):
        self.index = LawIndex(aliases)

    def _law_spans(self, toks: List[Tok]):
        content_idx = [i for i, t in enumerate(toks) if t.kind != "p"]
        content = [toks[i] for i in content_idx]
        starts: Dict[int, Tuple[int, int]] = {}
        ends: Dict[int, Tuple[int, int]] = {}
        p = 0
        n = len(content)
        while p < n:
            m = self.index.match_at(content, p)
            if m is None:
                p += 1
                continue
            q, ids = m
            ctx = content[max(0, p - 12): min(n, q + 6)]
            law_id = self.index.resolve(ids, ctx)
            s_full, e_full = content_idx[p], content_idx[q - 1] + 1
            if e_full < len(toks) and toks[e_full].text == '"' and toks[s_full].quoted:
                e_full += 1
            starts[s_full] = (e_full, law_id)
            ends[e_full] = (s_full, law_id)
            p = q
        return starts, ends

    def _values(self, toks: List[Tok], j: int) -> Tuple[List[str], int]:
        n = len(toks)
        vals: List[str] = []
        kind: Optional[str] = None
        while j < n:
            k = j
            while k < n and toks[k].text in ('"', "("):
                k += 1
            if k >= n:
                break
            vk = _value_kind(toks[k])
            if vk is None or (kind is not None and vk != kind):
                break
            if vk == "let":
                v = _letter(toks[k])
                k += 1
            else:
                v = toks[k].text
                k += 1
                if k + 1 < n and toks[k].text == "-" and toks[k + 1].kind == "n" and not _is_date(toks[k + 1]):
                    v = f"{v}-{toks[k + 1].text}"
                    k += 2
            while k < n and toks[k].text in ('"', ")"):
                k += 1
            vals.append(v)
            kind = vk
            j = k
            s = j
            while s < n and toks[s].text == ",":
                s += 1
            if s < n and toks[s].text in _CONJ:
                s += 1
            elif s < n and toks[s].text == "а" and s + 1 < n and toks[s + 1].text == "также":
                s += 2
            if s == j:
                break
            nxt = s
            while nxt < n and toks[nxt].text in ('"', "("):
                nxt += 1
            if nxt < n and _value_kind(toks[nxt]) == kind and (
                marker(toks[nxt].text) is None or self._letter_not_marker(toks, nxt)
            ):
                j = s
                continue
            break
        return vals, j

    @staticmethod
    def _letter_not_marker(toks: List[Tok], k: int) -> bool:
        if len(toks[k].text) != 1:
            return False
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if nxt is not None and nxt.text == '"':
            return k > 0 and toks[k - 1].text == '"'
        return nxt is None or (nxt.text != "." and nxt.kind != "n")

    def _chain_list(self, toks: List[Tok], i: int, in_law) -> Tuple[List[dict], int]:
        n = len(toks)
        chains: List[dict] = []
        cur: dict = {}
        kinds: dict = {}
        j = i
        last = i
        new_after_conj = False
        while j < n:
            mk = marker(toks[j].text) if toks[j].kind == "w" else None
            if mk is None or in_law[j]:
                break
            lvl, kind = mk
            k = j + 1
            while k < n:
                if toks[k].text == ".":
                    k += 1
                elif toks[k].kind == "w" and marker(toks[k].text) == mk:
                    k += 1
                else:
                    break
            vals, k2 = self._values(toks, k)
            if not vals:
                break
            if new_after_conj and cur:
                chains.append(cur)
                cur, kinds = {}, {}
            new_after_conj = False
            if lvl == ABZ:
                pass
            elif (
                lvl == PT and PT in cur and SUB not in cur
                and _LETTER_RE.match(cur[PT][0]) and not _LETTER_RE.match(vals[0])
            ):
                cur[SUB] = cur[PT]
                cur[PT] = vals
                kinds[PT] = kind
            elif lvl == PT and PT in cur and kinds.get(PT) != kind and SUB not in cur:
                if kind == "ch":
                    cur[SUB] = cur[PT]
                    cur[PT] = vals
                    kinds[PT] = kind
                else:
                    cur[SUB] = vals
            elif lvl in cur:
                chains.append(cur)
                cur, kinds = {lvl: vals}, {lvl: kind}
            else:
                cur[lvl] = vals
                kinds[lvl] = kind
            last = j = k2
            s = j
            saw_conj = False
            while s < n and toks[s].text in _CHAIN_SEP and not in_law[s]:
                if toks[s].text in _CONJ:
                    saw_conj = True
                s += 1
            if s < n and toks[s].kind == "w" and not in_law[s] and marker(toks[s].text) is not None:
                new_after_conj = saw_conj
                j = s
                continue
            break
        if cur:
            chains.append(cur)
        return chains, last

    @staticmethod
    def _inherit(chains: List[dict]) -> None:
        def top(c: dict) -> int:
            return max(_LEVEL_RANK[l] for l in c)

        for direction in (range(len(chains) - 2, -1, -1), range(1, len(chains))):
            for idx in direction:
                c = chains[idx]
                other = chains[idx + 1] if direction.step == -1 else chains[idx - 1]
                t = top(c)
                own_top = next(l for l, r in _LEVEL_RANK.items() if r == t)
                if own_top not in other:
                    continue
                for lvl, r in _LEVEL_RANK.items():
                    if r > t and lvl not in c and lvl in other:
                        c[lvl] = other[lvl]

    def _law_after(self, toks, j, starts) -> Optional[Tuple[int, int]]:
        n = len(toks)
        gap = 0
        while j < n and gap <= 25:
            if j in starts:
                return starts[j]
            t = toks[j]
            if t.kind == "p":
                if t.text not in _GAP_PUNCT:
                    return None
            elif t.kind == "n":
                pass
            elif t.stem not in _GAP_STEMS and t.text not in _GAP_STEMS:
                return None
            j += 1
            gap += 1
        return None

    def _law_before(self, toks, i, ends) -> Optional[int]:
        k = i
        for _ in range(3):
            if k in ends:
                return ends[k][1]
            if k - 1 >= 0 and toks[k - 1].text in {",", ":", "-", "в", "("}:
                k -= 1
            else:
                break
        if k in ends:
            return ends[k][1]
        return None

    def detect(self, text: str) -> List[LawLink]:
        toks = tokenize(text)
        starts, ends = self._law_spans(toks)
        n = len(toks)
        in_law = [False] * n
        for s, (e, _) in starts.items():
            for k in range(s, e):
                in_law[k] = True

        links: List[LawLink] = []
        i = 0
        while i < n:
            t = toks[i]
            if t.kind != "w" or in_law[i] or marker(t.text) is None:
                i += 1
                continue
            chains, j = self._chain_list(toks, i, in_law)
            if not chains:
                i += 1
                continue
            law = self._law_after(toks, j, starts)
            if law is not None:
                law_id, nxt = law[1], law[0]
            else:
                law_id, nxt = self._law_before(toks, i, ends), j
            if law_id is not None:
                self._inherit(chains)
                for c in chains:
                    for art, pt, sub in product(
                        c.get(ART, [None]), c.get(PT, [None]), c.get(SUB, [None])
                    ):
                        links.append(
                            LawLink(law_id=law_id, article=art, point_article=pt, subpoint_article=sub)
                        )
            i = max(nxt, i + 1)
        return links


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open("law_aliases.json", "r", encoding="utf-8") as file:
        codex_aliases = json.load(file)
    app.state.codex_aliases = codex_aliases
    app.state.detector = Detector(codex_aliases)
    print("🚀 Сервис запускается...")
    yield
    print("🛑 Сервис завершается...")


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


app = FastAPI(
    title="Law Links Service",
    description="Cервис для выделения юридических ссылок из текста",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/detect")
def get_law_links(data: TextRequest, detector: Detector = Depends(get_detector)) -> LinksResponse:
    """
    Принимает текст и возвращает список юридических ссылок
    """
    return LinksResponse(links=detector.detect(data.text))


@app.get("/health")
async def health_check():
    """
    Проверка состояния сервиса
    """
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8978)
