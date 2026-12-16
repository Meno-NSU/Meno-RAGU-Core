from itertools import product
from pathlib import Path

import pytest
from nltk.stem.snowball import SnowballStemmer

from meno_rag.stand.abbreviation_cache import AbbreviationTokenCache
from meno_rag.stand.abbreviation_index import write_index
from meno_rag.stand.rerank import build_prompt
from meno_rag.stand.rewriting import find_candidates_to_abbreviations
from scripts.build_abbreviation_index import encode


def vocabulary():
    return {
        k: {"abbreviation": k.upper(), "explanation": ["значение"]}
        for k in ("нгу", "сом", "код", "учеб", "ивт", "ёлк", "ран", "а", "и", "1", "10", "5", "10.", "3.2")
    }


def indexed(tmp_path, docs):
    vocab = vocabulary()
    ids = {key: i for i, key in enumerate(sorted(vocab))}
    path = tmp_path / "abbr.bin"
    n = write_index(path, tuple(ids), (encode(doc, ids)[:2] for doc in docs))
    assert n == len(set(docs))
    cache = AbbreviationTokenCache(SnowballStemmer("russian"))
    cache.load_index(path, vocab)
    return cache, vocab, path


def test_boundaries(tmp_path: Path):
    docs = ["10.", "10. ", "1/", "1,", "5-", "текст.", "1", "3.2", "а-", "и_", "а_и", "ИВТ НГУ", "код ёлки", "без"]
    cache, vocab, _ = indexed(tmp_path, docs + docs[:2])
    for doc, hist, q in product(
        [*docs, "не в индексе"], ["", "РАН", "1 "], ["1", "НГУ", "и", "1.", "1/", "-1", "_а", " .2", ""]
    ):
        assert cache.find(doc, hist, q, vocab) == find_candidates_to_abbreviations(
            doc + "\n\n" + hist + "\n\n" + q, vocab, cache.stemmer
        )
    assert cache.index.lookup("без") == frozenset()
    assert cache.index.lookup("не в индексе") is None


def test_changed_dictionary_and_corruption(tmp_path: Path):
    cache, vocab, path = indexed(tmp_path, ["НГУ кафедра"])
    assert "значение" in cache.find("НГУ кафедра", "", "что", vocab)
    vocab["нгу"]["explanation"] = ["другое"]
    assert "другое" in cache.find("НГУ кафедра", "", "что", vocab)
    vocab["кафедра"] = {"abbreviation": "к", "explanation": ["новая"]}
    assert "новая" in cache.find("НГУ кафедра", "", "что", vocab)
    with pytest.raises(ValueError):
        cache.load_index(path, vocab)
    broken = tmp_path / "truncated"
    broken.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        cache.load_index(broken, vocabulary())


@pytest.mark.parametrize("is_json,order", product([False, True], ["legacy", "question_first"]))
def test_indexed_prompt_is_identical(tmp_path, is_json, order):
    docs = ["НГУ ИВТ", "учеба РАН", "ёж", "10."]
    cache, vocab, _ = indexed(tmp_path, docs)
    for doc in docs:
        args = ("1", "Что такое ИВТ?", doc, vocab, cache.stemmer)
        base = build_prompt(*args, is_json=is_json, order=order)
        assert base == build_prompt(*args, is_json=is_json, order=order, abbreviation_cache=cache)
    assert cache.stats()["hits"] >= 2
