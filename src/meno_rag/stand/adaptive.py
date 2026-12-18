"""Frozen CPU selector and score fusion for the adaptive_v1 RAGU profile."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MODEL_SHA256 = "e2d219aa4c44f22be316abf623585697c3260583b955ae53c19fcfaed1739133"
WORDS = re.compile(r"[а-яёa-z0-9]+")
STOP = frozenset(
    ["ли", "при", "чем", "как", "или", "для", "где", "какой", "какая", "какие", "что", "есть", "можно", "мне", "если", "будет", "кто", "когда", "какую", "это", "нгу", "какой", "быть", "эта", "нужно", "чтобы", "меня", "сейчас", "сколько", "надо", "каких", "очень", "этом", "могу", "хочу", "возле", "университет", "университета", "какие"]
)
SHORTLIST = 36


@dataclass(frozen=True)
class Chunk:
    page: str | None
    quality: float
    text: str


@lru_cache(maxsize=1)
def models():
    data = Path(__file__).with_name("adaptive_v1.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Unexpected adaptive_v1 weights")
    return json.loads(data)


def _tokens(text):
    return [
        word if len(word) < 6 or word.isnumeric() else word[:5]
        for word in WORDS.findall(text.lower().replace("ё", "е"))
        if (len(word) > 2 or word.isnumeric() or (len(word) == 2 and not word.isascii())) and word not in STOP
    ]


def _parts(text):
    section = "==========\nDOCUMENT 1\n==========\n\n" + text.strip() + "\n\n"
    header, _, body = section.partition("**Один самый релеватный фрагмент документа:**")
    words = _tokens(body)
    return (
        set(_tokens(header.split("\n\n")[1])),
        set(_tokens(header)),
        set(words),
        set(itertools.pairwise(words)),
        len(words),
        len(body),
        len(header),
        int("Дата документа:**" in header),
        len(re.findall("[0-9]+", body)),
    )


def _lexical(question, chunks):
    words = _tokens(question)
    terms = set(words)
    numbers = {word for word in terms if word.isnumeric()}
    pairs = set(itertools.pairwise(words))
    docs = {key: _parts(chunk.text) for key, chunk in chunks.items()}
    counts = Counter(w for doc in docs.values() for w in doc[2] if w in terms)
    idf = {w: math.log((2.0 + len(docs)) / (1 + counts[w])) for w in terms}
    denom = max(1e-7, sum(idf[w] for w in sorted(terms)))
    size = max(1, len(terms))
    result = {}
    for key, (title, head, body, bigrams, nw, lc, lh, dated, nums) in docs.items():
        common = terms & body
        result[key] = [
            len(title & terms) / size,
            len(head & terms) / size,
            len(common) / size,
            len(common),
            len(numbers & body),
            len(numbers - body),
            len(pairs & bigrams) / max(1, len(pairs)),
            sum(idf[w] for w in sorted(common)) / denom,
            sum(idf[w] for w in sorted((body | head) & terms)) / denom,
            nw,
            lc,
            lh,
            dated,
            nums,
        ]
    return len(terms), result


def _features(question, chunks, batches):
    hits = defaultdict(list)
    for index, batch in enumerate(batches):
        items = [(k, v) for k, v in batch if k in chunks]
        best = max([0.0, *(v for k, v in items)])
        for pos, (key, value) in enumerate(items, 1):
            hits[key].append((value, pos, index, best - value))
    n = len(batches)
    length, lexical = _lexical(question, chunks)
    rows = {}
    pages = defaultdict(list)
    for key, chunk in chunks.items():
        pages[chunk.page].append(key)
        matches = hits[key]
        scores = sorted((hit[0] for hit in matches), reverse=True)
        ranks = [hit[1] for hit in matches]
        reciprocal = sum(1 / (r + 3) for r in ranks)
        q, best = chunk.quality, scores[0]
        first, rank, index, _ = matches[0]
        rows[key] = [
            q,
            best,
            best * q,
            best * q**0.35,
            min(ranks),
            len(scores),
            len(scores) / n,
            sum(scores) / n,
            reciprocal,
            reciprocal / n,
            scores[1] if len(scores) > 1 else 0,
            min(hit[3] for hit in matches),
            first if index == 0 else 0,
            rank if index == 0 else 41,
            n,
            len(chunks),
            length,
            *lexical[key],
        ]
    for col in (1, 3, 7, 8, 19, 24):
        for rank, key in enumerate(sorted(rows, key=lambda k, c=col: -rows[k][c])):
            rows[key].append(rank)
    for key, chunk in chunks.items():
        page = pages[chunk.page]
        rows[key].extend(
            [
                len(page),
                max(rows[p][1] for p in page),
                sum(rows[p][1] > rows[key][1] for p in page),
                max(rows[p][8] for p in page),
                max(lexical[p][7] for p in page),
            ]
        )
    return rows


def _leaf(tree, row):
    index = 0
    while True:
        col, cut, left, right = tree[index]
        if col < 0:
            return cut
        index = left if row[col] <= cut else right


def _prob(model, row):
    intercept, trees = model
    logit = intercept + sum(_leaf(tree, row) for tree in trees)
    return 1 / (1 + math.exp(-logit))


def priorities(question: str, chunks: dict[str, Chunk], batches: list[list[tuple[str, float]]]) -> dict[str, float]:
    weights = models()
    result = {}
    for key, row in _features(question, chunks, batches).items():
        a, b, c = (math.log(_prob(model, row) + 1e-5) for model in weights)
        result[key] = (a + b + 0.25 * c) / 2.25 + 2 * math.log(chunks[key].quality) + max(0.0, row[1])
    return result


def shortlist(raw: dict[str, float]) -> set[str] | None:
    """None keeps the full mixed pool when ranks 16 and 36 are close."""
    keys = sorted(raw, key=raw.__getitem__, reverse=True)
    if len(keys) >= SHORTLIST and raw[keys[15]] - raw[keys[SHORTLIST - 1]] < 1.25:
        return None
    return set(keys[:SHORTLIST])


def rank(raw, scores, chunks, *, cap, per_page, floor):
    by_page = defaultdict(list)
    for key, prior in raw.items():
        score = scores.get(key, 0.0)
        if score >= floor:
            by_page[chunks[key].page].append((-(prior + 7 * score), key))
    ordered = []
    for items in by_page.values():
        for rank, (cost, key) in enumerate(sorted(items)[: per_page or None]):
            ordered.append((cost + (0.6 * (rank > 0) + 0.5 * math.log(1 + rank)), key))
    return [key for _, key in sorted(ordered)[:cap]]
