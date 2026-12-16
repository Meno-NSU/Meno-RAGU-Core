"""Build the RAGU reranking dictionary index offline from the current corpus."""

from __future__ import annotations

import argparse
import multiprocessing
import struct
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from nltk.stem.snowball import SnowballStemmer

from meno_rag.config import Settings
from meno_rag.stand.abbreviation_index import AbbreviationIndex, document_key, write_index
from meno_rag.stand.context import document_to_text
from meno_rag.stand.resources import _load_chunk_mapping, _load_documents, load_abbreviations
from meno_rag.stand.tokenization import tokenize_and_normalize_text

_documents: list[dict] = []
_ids: dict[str, int] = {}
_stem = lru_cache(maxsize=131072)(SnowballStemmer("russian").stem)


def encode(document: str, ids: dict[str, int]) -> tuple[bytes, bytes, int, int]:
    raw = set(tokenize_and_normalize_text(document).split())
    stems = {s for t in raw if (s := _stem(t).strip())}
    matched = sorted(ids[t] for t in (raw | stems).intersection(ids))
    return document_key(document), struct.pack(f"<{len(matched)}H", *matched), len(raw), len(stems)


def one(address: tuple[int, int]) -> tuple[bytes, bytes, int, int]:
    doc, chunk = address
    return encode(document_to_text(doc, [chunk], _documents), _ids)


def build(output: Path, workers: int) -> None:
    global _documents, _ids
    started = time.monotonic()
    settings = Settings()
    _documents = _load_documents(settings.corpus_path)[0]
    mapping = _load_chunk_mapping(settings.chunk_mapping_path)
    keys = tuple(sorted(load_abbreviations(settings.abbreviations_path)))
    if len(keys) > 65536:
        raise ValueError("too many abbreviation keys for uint16")
    _ids = {key: idx for idx, key in enumerate(keys)}
    print(f"chunks={len(mapping)} keys={len(keys)} workers={workers}", flush=True)
    addresses = ((v["doc_index"], v["local_chunk_index"]) for v in mapping.values())
    records = []
    tokens = stems = matches = 0
    # Read-only corpus shared by forked workers. Run outside the API process.
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for digest, terms, nr, ns in pool.imap_unordered(one, addresses, chunksize=256):
            records.append((digest, terms))
            tokens += nr
            stems += ns
            matches += len(terms) // 2
            if len(records) % 50000 == 0:
                print(f"{len(records)} chunks in {time.monotonic() - started:.1f}s", flush=True)
    if len(records) != len(mapping) or not records:
        raise ValueError("incomplete corpus")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "index"
        count = write_index(path, keys, records)
        check = AbbreviationIndex(path, keys)
        if check.count != count:
            raise ValueError("incorrect record count")
        path.replace(output)
    print(
        f"written={count} bytes={output.stat().st_size} raw={tokens} stems={stems} matches={matches} "
        f"elapsed={time.monotonic() - started:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    build(args.output, args.workers)
