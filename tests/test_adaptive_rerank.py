import asyncio

import pytest

from meno_rag.stand import adaptive
from meno_rag.stand.pipeline import ModelRuntime
from meno_rag.stand.ragu_pipeline import Candidate
from tests.ragu_fakes import pipeline

RUNTIME = ModelRuntime("meno", "http://fake/v1")


def test_boundary_uses_16th_and_36th_text_only():
    scores = {str(i): 1.25 if i < 16 else 0.0 for i in range(48)}
    assert adaptive.shortlist(scores) == {str(i) for i in range(36)}
    scores["15"] = 1.24
    assert adaptive.shortlist(scores) is None
    assert adaptive.shortlist(dict.fromkeys(range(35), 0.0)) == set(range(35))


def test_page_penalty_and_floor_with_unscored_text():
    texts = {key: adaptive.Chunk(key[0], 1.0, "") for key in ("a1", "a2", "b", "c")}
    raw = {"a1": 1.0, "a2": 1.0, "b": 0.5, "c": -8.0}
    scores = {"a1": 1.0, "a2": 1.0, "b": 1.0}
    assert adaptive.rank(raw, scores, texts, cap=3, per_page=6, floor=0.0) == ["a1", "b", "a2"]
    assert adaptive.rank(raw, scores, texts, cap=4, per_page=1, floor=0.0) == ["a1", "b", "c"]
    assert adaptive.rank(raw, scores, texts, cap=4, per_page=1, floor=0.01) == ["a1", "b"]


def test_trees_use_query_and_positions_across_searches():
    a = adaptive.Chunk("x", 0.9, "**Название**\n\n**Один самый релеватный фрагмент документа:**\n\nОбщежитие 2026")
    b = adaptive.Chunk("y", 0.6, "Нет совпадений")
    scores = adaptive.priorities(
        "Общежитие 2026", {"a": a, "b": b}, [[("entity:z", 0.99), ("a", 0.95), ("b", 0.1)], [("a", 0.8)]]
    )
    assert scores["a"] > scores["b"]
    assert all(len(trees) == 85 for _, trees in adaptive.models())


@pytest.mark.parametrize("diffuse", [True, False])
async def test_adaptive_mixed_pool(monkeypatch, diffuse):
    p = pipeline(rerank_selection="adaptive_v1", rerank_prompt_order="question_first", max_context_chunks=20)
    p.resources.abbreviations["фит"] = {"abbreviation": "ФИТ", "explanation": ["Факультет"]}
    p.resources.documents[:] = [dict(p.resources.documents[0], url=[f"https://example.org/{i}"]) for i in range(40)]
    p.resources.chunk_mapping.update({str(i): {"doc_index": i, "local_chunk_index": 0} for i in range(40)})
    batch = [Candidate(f"chunk:{i}", 0.9, chunk_id=i) for i in range(40)]
    graph = (await p.resources.graph.search("ФИТ"))["entities"][0]
    elements = [
        Candidate("entity:x", 0.5, element=dict(graph, sources=[39])),
        Candidate("entity:y", 0.8, element=dict(graph, sources=[201])),
    ]
    monkeypatch.setattr(
        adaptive,
        "priorities",
        lambda q, texts, batches: {key: 0.0 if diffuse else -int(key.split(":")[1]) * 0.1 for key in texts},
    )
    prompts = []

    async def score(**kw):
        prompts.append(kw["messages"][1]["content"])
        await asyncio.sleep(0)
        assert len(prompts) > 1
        return {
            "choices": [
                {
                    "message": {"content": "2"},
                    "logprobs": {"content": [{"top_logprobs": [{"token": "2", "logprob": 0.0}]}]},
                }
            ]
        }

    p.llm_router.chat_completion = score
    out = await p._rerank(
        [{"query": "ФИТ", "pool": batch}, {"query": "ФИТ", "pool": elements + batch[:2]}], "ФИТ", "История", RUNTIME
    )
    expected = 42 if diffuse else 37
    assert len(prompts) == out.scored_candidates == out.llm_calls["llm_calls"] == expected
    assert len(out) == 20
    assert len(out.elements) == 1 and out.elements[0]["sources"] == [39]
    assert len(out.candidate_scores) == (40 if diffuse else 36)
    assert sum(item["rerank_score"] is None for item in out.graph_trace["rerank"]) == 42 - expected
    prompt = prompts[0]
    headings = ("DIALOGUE HISTORY", "CURRENT QUESTION", "INSTRUCTION", "ABBREVIATION DICTIONARY", "DOCUMENT 1")
    indices = [prompt.index(f"==========\n{h}\n==========") for h in headings]
    assert indices == sorted(indices)
    assert "Факт о ФИТ" in p._assemble_context(out)[0]


async def test_graph_only_and_empty_pools():
    p = pipeline(rerank_selection="adaptive_v1")
    g = await p.resources.graph.search("ФИТ")
    g["chunks"] = []
    for groups in ([], p._fuse([{"query": "ФИТ", "graph": g}])):
        out = await p._rerank(groups, "ФИТ", "", RUNTIME)
        assert not out and not out.elements and not out.scored_candidates


async def test_disabled_llm_skips_cpu_stage(monkeypatch):
    p = pipeline(rerank_selection="adaptive_v1", llm_rerank=False)
    monkeypatch.setattr(adaptive, "models", lambda: pytest.fail("no CPU inference expected"))
    out = await p._rerank([{"query": "ФИТ", "pool": [Candidate("chunk:0", 0.8, chunk_id=0)]}], "ФИТ", "", RUNTIME)
    assert len(out) == 1 and out.llm_calls["llm_calls"] == 0
