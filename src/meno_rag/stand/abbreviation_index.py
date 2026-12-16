"""Read-only lookup of normalized terms needed by the abbreviation dictionary."""

from __future__ import annotations

import hashlib
import json
import mmap
import struct
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

_MAGIC = b"RAGUAB01"
_HEADER = struct.Struct("<8sI32s32s")
_OFFSET = struct.Struct("<I")
_TERM = struct.Struct("<H")
_STRIDE = 32 + _OFFSET.size


def fingerprint(keys: tuple[str, ...]) -> bytes:
    # Indexes require the same vocabulary and tokenizer semantics. The
    # descriptions themselves are always read from the live dictionary.
    payload = [keys, version("razdel"), version("nltk"), "snowball-russian"]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode())
    digest.update(Path(__file__).with_name("tokenization.py").read_bytes())
    return digest.digest()


def document_key(document: str) -> bytes:
    return hashlib.sha256(document.encode()).digest()


def write_index(path: Path, keys: tuple[str, ...], records: Iterable[tuple[bytes, bytes]]) -> int:
    """Sorted SHA-256 keys and byte offsets followed by packed uint16 vocabulary IDs."""
    ordered = sorted(records)
    body = bytearray()
    data = bytearray()
    previous = None
    for digest, terms in ordered:
        if previous == digest:
            continue
        previous = digest
        body.extend(digest)
        body.extend(_OFFSET.pack(len(data)))
        data.extend(terms)
    count = len(body) // _STRIDE
    body.extend(bytes(32))
    body.extend(_OFFSET.pack(len(data)))
    body.extend(data)
    with path.open("wb") as out:
        out.write(_HEADER.pack(_MAGIC, count, fingerprint(keys), hashlib.sha256(body).digest()))
        out.write(body)
    return count


class AbbreviationIndex:
    def __init__(self, path: Path, keys: tuple[str, ...]) -> None:
        self.keys = keys
        with path.open("rb") as source:
            self._buf = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if len(self._buf) < _HEADER.size:
                raise ValueError("truncated abbreviation index")
            magic, self.count, vocab, checksum = _HEADER.unpack_from(self._buf)
            self._start = _HEADER.size + _STRIDE * (self.count + 1)
            if (
                magic != _MAGIC
                or vocab != fingerprint(keys)
                or self._start > len(self._buf)
                or checksum != hashlib.sha256(memoryview(self._buf)[_HEADER.size :]).digest()
            ):
                raise ValueError("abbreviation index incompatible with vocabulary or damaged")
        except BaseException:
            self._buf.close()
            raise

    def lookup(self, document: str) -> frozenset[str] | None:
        key = document_key(document)
        lo, hi = 0, self.count
        while lo < hi:
            pos = (lo + hi) // 2
            start = _HEADER.size + pos * _STRIDE
            found = self._buf[start : start + 32]
            if found == key:
                begin = self._start + _OFFSET.unpack_from(self._buf, start + 32)[0]
                end = self._start + _OFFSET.unpack_from(self._buf, start + 32 + _STRIDE)[0]
                return frozenset(self.keys[idx] for (idx,) in _TERM.iter_unpack(self._buf[begin:end]))
            if found < key:
                lo = pos + 1
            else:
                hi = pos
        return None
