from __future__ import annotations

import asyncio
import contextlib
import functools
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, cast

import httpx
import structlog

from meno_rag.api.events import StageEvent, StageName, StageStatus
from meno_rag.config import Settings
from meno_rag.llm.client import completion_text
from meno_rag.llm.think_detector import has_thinking
from meno_rag.logging_config import preview_field
from meno_rag.schemas import ChatMessage, PipelineOutcome
from meno_rag.stand.attribution import (
    EvidenceUnit,
    Scorer,
    StreamingAttribution,
    attribute,
    document_units,
    norm_url,
    page_titles,
    to_sources,
)
from meno_rag.stand.clock import prompt_now
from meno_rag.stand.context import (
    flatten_sources,
    global_chunk_index_to_text,
    normalize_urls,
    prepare_context,
    prepare_relevant_documents,
)
from meno_rag.stand.dialogue_history import prepare_dialogue_history
from meno_rag.stand.dialogue_memory import SummaryStore, build_memory, render_history
from meno_rag.stand.evidence_policy import with_evidence_policy
from meno_rag.stand.qa import prepare_prompt_for_question_answering, system_prompt_with_datetime
from meno_rag.stand.rerank import (
    build_prompt,
    rerank_merge_score,
    response_format_schema,
    score_from_json_response,
    score_from_logprobs,
)
from meno_rag.stand.resources import StandResources
from meno_rag.stand.rewriting import (
    find_candidates_to_abbreviations,
    parse_rewritten_queries,
    prepare_prompt_for_rewriting,
)
from meno_rag.stand.routing import (
    FALLBACK_ROUTE,
    NO_SEARCH_ROUTES,
    ROUTE_SCHEMA,
    parse_route,
    route_messages,
    with_route_rules,
)
from meno_rag.stand.sampling import QaSampling, RerankSampling, RewriteSampling
from meno_rag.stand.search import combine_relevant_chunks
from meno_rag.stand.trace import build_pipeline_trace, model_runtime_trace
from meno_rag.stand.turn_analysis import TurnAnalysis, analyze

logger = structlog.get_logger(__name__)

# Tokens the chat template adds around the messages, an upper bound (role markers, BOS, turn ends).
PROMPT_TEMPLATE_MARGIN_TOKENS = 256

StageSink = Callable[[StageEvent], Awaitable[None]]


@dataclass(frozen=True)
class ModelRuntime:
    model_id: str
    base_url: str
    provider: str = "vllm"  # "vllm" | "openrouter"


@dataclass(frozen=True)
class PipelineRuntime:
    core: ModelRuntime
    generation: ModelRuntime

    @staticmethod
    def uniform(runtime: ModelRuntime) -> PipelineRuntime:
        return PipelineRuntime(core=runtime, generation=runtime)

    @property
    def uses_openrouter(self) -> bool:
        return self.generation.provider == "openrouter"


class StandRagPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        resources: StandResources,
        llm_router,  # LLMRouter, duck-typed to avoid circular import
        rewrite_semaphore: asyncio.Semaphore,
        rerank_semaphore: asyncio.Semaphore,
        generation_semaphore: asyncio.Semaphore,
        embed_semaphore: asyncio.Semaphore,
        bm25_semaphore: asyncio.Semaphore | None = None,
        retrieval_executor: ThreadPoolExecutor | None = None,
        source_scorer: Scorer | None = None,
    ) -> None:
        self.settings = settings
        self.resources = resources
        self.llm_router = llm_router
        self.rewrite_semaphore = rewrite_semaphore
        self.rerank_semaphore = rerank_semaphore
        self.generation_semaphore = generation_semaphore
        self.embed_semaphore = embed_semaphore
        # Optional: when provided, BM25 retrieval is concurrency-bounded and all
        # retrieval runs on a dedicated executor instead of the shared default
        # thread pool. Defaults (None) preserve the legacy asyncio.to_thread path.
        self.bm25_semaphore = bm25_semaphore
        self.retrieval_executor = retrieval_executor
        # With a scorer the sources are attributed after the answer (finalize_sources); without one they stay the
        # context documents, shown before the answer.
        self.source_scorer = source_scorer
        # summaries of the older turns of the dialogues (dialogue_memory), shared by the requests of this process
        self.summary_store = SummaryStore()

    @property
    def late_sources(self) -> bool:
        return self.source_scorer is not None

    @functools.cached_property
    def page_titles(self) -> dict[str, str]:
        return page_titles(self.resources.documents)

    async def prepare(
        self,
        *,
        messages: list[ChatMessage],
        runtime: PipelineRuntime,
        stage_sink: StageSink | None = None,
        capture_trace: bool = False,
        generation_max_tokens: int | None = None,
    ) -> PipelineOutcome:
        question, history = extract_question_and_history(messages)
        question_time = prompt_now(self.settings.prompt_timezone)
        memory = None
        # sub-stage timings of the turn (recorded only): the memory, the analysis, the rewrite
        turn_timings: dict[str, float] = {}
        if self.settings.dialogue_memory:
            # Menon 1.1's memory: the recent turns whole, older ones summarized; every user turn counts
            memory_started = time.perf_counter()
            memory = await build_memory(history, question, self.llm_router, runtime.core, self.summary_store,
                                        self.settings)
            turn_timings["memory_ms"] = _elapsed_ms(memory_started)
            prepared_dialogue_history = render_history(memory.recent, memory.summary, memory.recalled)
        else:
            prepared_dialogue_history = prepare_dialogue_history(
                source_dialogue=_answered_turns(history),
                max_words=self.settings.max_history_answer_words,
            )

        stage_durations: dict[str, float] = {}
        stage_details: dict[str, dict[str, Any]] = {}

        async def emit(
            stage: str,
            status: str,
            duration_ms: float | None = None,
            detail: dict[str, Any] | None = None,
            model_id: str | None = None,
        ) -> None:
            if stage_sink is not None:
                await stage_sink(
                    StageEvent(stage=stage, status=status, duration_ms=duration_ms, detail=detail, model_id=model_id)
                )

        selected_abbreviations = await self._timed_stage(
            StageName.ABBREVIATION_EXPANSION,
            emit,
            lambda: self._abbreviation_detail(question, prepared_dialogue_history),
            stage_durations,
            stage_details,
        )

        search_question = question  # what the search and the relevance check work from
        early_turn: list[Any] = []  # EARLY_FIRST_QUERY: the first query's search and scores, started during the rewrite
        route: str | None  # None: turn routing is off
        if memory is not None and self.settings.turn_routing:
            # One analysis call (Menon 1.1): the route and a question that stands without the history; the rewrite
            # then works from that question, and the sub-queries of comparisons and lists join the search. Both run
            # in the rewrite stage, so the site shows it in progress from the start of the analysis (Menon 1.1 too).
            async def analyze_and_rewrite() -> tuple[TurnAnalysis, list[str] | None]:
                analysis_started = time.perf_counter()
                analysis = await analyze(self.llm_router, runtime.core, question=question, recent=memory.recent,
                                         summary=memory.summary, today=question_time.date(),
                                         timeout_s=self.settings.rewrite_timeout_seconds)
                turn_timings["analysis_ms"] = _elapsed_ms(analysis_started)
                if analysis.route in NO_SEARCH_ROUTES:
                    return analysis, None
                if self.settings.early_first_query:
                    early_question, early_history = self._rerank_inputs(
                        question, analysis.standalone_question, prepared_dialogue_history, has_memory=True)
                    early = self._start_early_query(analysis.standalone_question, early_history, runtime.core,
                                                    rerank_question=early_question)
                    if early is not None:
                        early_turn.append(early)
                rewrite_started = time.perf_counter()
                rewritten = await self._rewrite_question(analysis.standalone_question, prepared_dialogue_history,
                                                         runtime.core)
                turn_timings["rewrite_ms"] = _elapsed_ms(rewrite_started)
                return analysis, rewritten

            def analysis_detail(result: tuple[TurnAnalysis, list[str] | None]) -> dict[str, Any]:
                analysis, rewritten = result
                detail = {} if rewritten is None else self._stage_detail(StageName.QUERY_REWRITE, rewritten)
                return {**detail, "route": analysis.route, "standalone_question": analysis.standalone_question,
                        "subqueries": analysis.subqueries, "analysis_fallback": analysis.fallback,
                        "focus": analysis.focus, "timings": dict(turn_timings)}

            try:
                analysis, rewritten = await self._timed_stage(
                    StageName.QUERY_REWRITE,
                    emit,
                    analyze_and_rewrite,
                    stage_durations,
                    stage_details,
                    model_id=runtime.core.model_id,
                    detail_of=analysis_detail,
                )
            except BaseException:
                for early in early_turn:
                    await early.close()
                raise
            route, search_question = analysis.route, analysis.standalone_question
            searching = rewritten is not None
            search_queries = list(dict.fromkeys([*rewritten, *analysis.subqueries])) if rewritten is not None else []
        else:
            # The kind of the turn (routing.py) is asked next to the rewrite, so it costs no extra latency.
            async def timed_route() -> str:
                route_started = time.perf_counter()
                try:
                    return await self._route_turn(question, prepared_dialogue_history, runtime.core)
                finally:
                    turn_timings["route_ms"] = _elapsed_ms(route_started)

            async def timed_rewrite() -> list[str]:
                rewrite_started = time.perf_counter()
                try:
                    return await self._rewrite_question(question, prepared_dialogue_history, runtime.core)
                finally:
                    turn_timings["rewrite_ms"] = _elapsed_ms(rewrite_started)

            route_task = asyncio.create_task(timed_route()) if self.settings.turn_routing else None
            try:
                search_queries = await self._timed_stage(
                    StageName.QUERY_REWRITE,
                    emit,
                    timed_rewrite,
                    stage_durations,
                    stage_details,
                    model_id=runtime.core.model_id,
                )
            except BaseException:
                if route_task is not None:
                    route_task.cancel()
                raise
            route = await route_task if route_task is not None else None
            if route is not None:
                stage_details.setdefault(StageName.QUERY_REWRITE, {})["route"] = route
            stage_details.setdefault(StageName.QUERY_REWRITE, {})["timings"] = dict(turn_timings)
            searching = route not in NO_SEARCH_ROUTES

        rerank_question, rerank_history = self._rerank_inputs(
            question, search_question, prepared_dialogue_history, has_memory=memory is not None)
        try:
            # Few-shot selection is fail-safe and surfaced as its own stage so the
            # UI can show "found a similar case". Only run (and emit) when enabled
            # to keep the processing chain clean when the feature is off.
            selected_fewshots: list[tuple[Any, float]] = []
            if self.resources.fewshots_enabled:
                selected_fewshots = await self._timed_stage(
                    StageName.FEWSHOT_SELECTION,
                    emit,
                    lambda: self._select_fewshots(question, search_queries),
                    stage_durations,
                    stage_details,
                )

            if searching:
                retrieval_batches = await self._timed_stage(
                    StageName.RETRIEVAL,
                    emit,
                    lambda: self._retrieve(search_queries, **({"early": early_turn[0]} if early_turn else {})),
                    stage_durations,
                    stage_details,
                )

                fused_batches = await self._timed_stage(
                    StageName.FUSION,
                    emit,
                    lambda: self._fuse(retrieval_batches),
                    stage_durations,
                    stage_details,
                )

                reranked_global_chunks = await self._timed_stage(
                    StageName.RERANK,
                    emit,
                    lambda: self._rerank(fused_batches, rerank_question, rerank_history, runtime.core,
                                         **({"early": early_turn[0]} if early_turn else {})),
                    stage_durations,
                    stage_details,
                    model_id=runtime.core.model_id,
                )
            else:  # small talk, an injection or a turn about the dialogue: no search, no documents
                search_queries, retrieval_batches, fused_batches = [], [], []
                reranked_global_chunks = _RerankOutput([])
                reranked_global_chunks.final_evidence = []
        finally:
            for early in early_turn:  # unused or failed early work is cancelled, used work is done already
                await early.close()
        if capture_trace or self.late_sources:
            if not isinstance(reranked_global_chunks, _RerankOutput):
                reranked_global_chunks = _RerankOutput(reranked_global_chunks)
            reranked_global_chunks.capture_evidence = True

        # Reserve the few-shot character allowance out of the QA prompt budget
        # so context + few-shots together stay within `max_qa_prompt_chars`.
        fewshots_chars = self._fewshots_char_cost(selected_fewshots)
        context_budget = max(self.settings.max_qa_prompt_chars - fewshots_chars, 0)

        if searching:
            context, sources = await self._timed_stage(
                StageName.CONTEXT_ASSEMBLY,
                emit,
                lambda: self._assemble_context(reranked_global_chunks, budget_override=context_budget),
                stage_durations,
                stage_details,
            )
        else:
            context, sources = "", []

        fewshots_for_prompt = [example for example, _score in selected_fewshots]
        system_prompt = system_prompt_with_datetime(question_time)

        def qa_prompt(context):
            user_prompt = prepare_prompt_for_question_answering(
                user_question=question, dialogue_history=prepared_dialogue_history, context=context,
                abbr_dict=self.resources.abbreviations, stemmer=self.resources.stemmer,
                fewshots=fewshots_for_prompt or None, route=route,
            )
            system = (with_route_rules(system_prompt, route, bool(context), authority=self.settings.source_authority)
                      if route is not None else system_prompt)
            system = with_evidence_policy(system, self.settings.qa_evidence_policy, route, bool(context))
            return [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]

        qa_messages = qa_prompt(context)
        completion_tokens = generation_max_tokens or self.settings.max_output_tokens
        while not await self._prompt_fits(qa_messages, runtime.generation, completion_tokens):
            if context_budget == 0:
                raise ValueError("Вопрос, история и инструкции не помещаются в контекст выбранной модели.")
            context_budget //= 2
            context, sources = self._assemble_context(reranked_global_chunks, budget_override=context_budget)
            qa_messages = qa_prompt(context)
            logger.warning("qa_context_budget_reduced", model_id=runtime.generation.model_id,
                           budget_chars=context_budget, reserved_output_tokens=completion_tokens)

        if StageName.ABBREVIATION_EXPANSION in stage_details:
            stage_details[StageName.ABBREVIATION_EXPANSION]["original"] = question
            stage_details[StageName.ABBREVIATION_EXPANSION]["selected_abbreviations"] = selected_abbreviations

        retrieved_records = build_retrieved_records(
            reranked_global_chunks, self.resources.chunk_mapping, self.resources.documents
        )
        fewshot_records = [
            {"question": example.question, "score": float(score), "ordinal": idx}
            for idx, (example, score) in enumerate(selected_fewshots)
        ]

        trace = None
        if capture_trace:
            trace = build_pipeline_trace(
                question=question,
                search_queries=search_queries,
                retrieval_batches=retrieval_batches,
                fused_batches=fused_batches,
                candidate_scores=getattr(reranked_global_chunks, "candidate_scores", None) or {},
                reranked_chunks=list(reranked_global_chunks),
                qa_messages=qa_messages,
                documents=self.resources.documents,
                chunk_mapping=self.resources.chunk_mapping,
                final_context=context,
                final_evidence=reranked_global_chunks.final_evidence,
                sources=sources,
                graph_trace=getattr(reranked_global_chunks, "graph_trace", None),
                prepared_dialogue_history=prepared_dialogue_history,
                stage_details=stage_details,
                runtime={
                    "core": model_runtime_trace(runtime.core),
                    "generation": model_runtime_trace(runtime.generation),
                    "rewrite_sampling": asdict(RewriteSampling()),
                    "rerank_sampling": asdict(RerankSampling()),
                    "generation_sampling_defaults": asdict(QaSampling()),
                    "generation_max_tokens": completion_tokens,
                    "rerank_question": rerank_question,
                    "rerank_dialogue_history": rerank_history,
                    "final_context_budget_chars": context_budget,
                    "settings": {name: getattr(self.settings, name) for name in (
                        "max_rewrite_queries", "rerank_candidates_per_query", "rerank_top_k", "rerank_weight",
                        "max_context_chunks", "max_qa_prompt_chars", "graph_source_documents", "graph_max_elements",
                        "source_urls_per_document", "min_document_quality", "rerank_candidates_per_page",
                        "source_attribution", "source_attribution_threshold", "max_sources", "turn_routing",
                        "source_prior_weight", "source_authority", "prompt_timezone", "rerank_question_source",
                        "qa_evidence_policy",
                    )},
                },
            )

        return PipelineOutcome(
            question=question,
            prepared_dialogue_history=prepared_dialogue_history,
            search_queries=search_queries,
            context=context,
            sources=sources,
            qa_messages=qa_messages,
            stage_durations_ms=stage_durations,
            stage_details=stage_details,
            retrieved=retrieved_records,
            fewshots=fewshot_records,
            trace=trace,
            evidence=self._evidence_units(reranked_global_chunks) if self.late_sources else [],
        )

    def _evidence_units(self, chunks: Any) -> list[dict[str, Any]]:
        """The chunks of the final context (the documents' and those the graph elements name), as units the answer
        can be attributed to; a document compiled from several pages is split into lines with their own links."""
        by_document: dict[int, list[int]] = {}
        for piece in getattr(chunks, "final_evidence", None) or []:
            for chunk_id in piece.get("chunk_ids") or []:
                mapping = self.resources.chunk_mapping.get(str(chunk_id))
                if mapping is not None and chunk_id not in by_document.setdefault(mapping["doc_index"], []):
                    by_document[mapping["doc_index"]].append(chunk_id)
        units: list[dict[str, Any]] = []
        for document_index, chunk_ids in by_document.items():
            ordered = sorted(chunk_ids, key=lambda cid: self.resources.chunk_mapping[str(cid)]["local_chunk_index"])
            texts = [global_chunk_index_to_text(cid, self.resources.documents, self.resources.chunk_mapping)
                     for cid in ordered]
            document = self.resources.documents[document_index]
            # a page split into several documents is shown under the page's title, not the title of one part; the
            # sections of a document of several pages carry their own titles
            whole_page = len(normalize_urls(document.get("url"))) == 1 and not document.get("sections")
            units.extend({"text": unit.text, "url": unit.url, "prior": unit.prior,
                          "title": self.page_titles.get(norm_url(unit.url), unit.title) if whole_page else unit.title}
                         for unit in document_units(document, texts))
        if self.resources.chunk_addresses:
            # the same text under another address is evidence of that page too; each unit keeps the prior of its
            # own document, so the choice between the addresses stays with the attribution
            elsewhere: dict[int, list[int]] = {}
            for chunk_ids in by_document.values():
                for chunk_id in chunk_ids:
                    for address in self.resources.chunk_addresses.get(str(chunk_id), ()):
                        if address["doc_index"] not in by_document and chunk_id not in elsewhere.setdefault(
                                address["doc_index"], []):
                            elsewhere[address["doc_index"]].append(chunk_id)
            for document_index, chunk_ids in elsewhere.items():
                document = self.resources.documents[document_index]
                texts = [global_chunk_index_to_text(cid, self.resources.documents, self.resources.chunk_mapping)
                         for cid in chunk_ids]
                whole_page = len(normalize_urls(document.get("url"))) == 1 and not document.get("sections")
                units.extend({"text": unit.text, "url": unit.url, "prior": unit.prior,
                              "title": self.page_titles.get(norm_url(unit.url), unit.title) if whole_page else unit.title}
                             for unit in document_units(document, texts))
        return units

    def start_source_attribution(self, outcome: PipelineOutcome) -> StreamingAttribution | None:
        """Source attribution that scores the answer's sentences while it streams (feed it the text so far, pass it
        to finalize_sources): the same sources as attributing the whole answer at the end. Enabled explicitly with
        STREAM_SOURCE_ATTRIBUTION, and needs a scorer."""
        if not self.settings.stream_source_attribution or self.source_scorer is None:
            return None
        try:
            units = [EvidenceUnit(**unit) for unit in outcome.evidence]
        except Exception as exc:  # finalize_sources reports it as before
            logger.warning("source_attribution_units_failed", error=repr(exc))
            return None
        return StreamingAttribution(units, self.source_scorer, self.settings.source_attribution_threshold,
                                    prior_weight=self.settings.source_prior_weight)

    async def finalize_sources(self, outcome: PipelineOutcome, answer: str,
                               streaming: StreamingAttribution | None = None) -> list[dict[str, str]]:
        """Replace the context documents by the pages the answer rests on (no-op without a scorer). ``streaming``:
        the attribution fed while the answer streamed (start_source_attribution); the result is the same."""
        if self.source_scorer is None:
            return outcome.sources
        started = time.perf_counter()
        counts: dict[str, Any] = {}
        try:
            if streaming is not None:
                scored = await streaming.finish(answer, stats=counts)
            else:
                units = [EvidenceUnit(**unit) for unit in outcome.evidence]
                scored = await attribute(answer, units, self.source_scorer,
                                         self.settings.source_attribution_threshold,
                                         prior_weight=self.settings.source_prior_weight, stats=counts)
            outcome.sources = to_sources(scored, self.settings.max_sources)
            if outcome.trace is not None:
                outcome.trace["source_attribution"] = [
                    {"title": unit.title, "url": unit.url, "score": round(score, 4), "prior": unit.prior}
                    for unit, score in scored]
        except Exception as exc:  # an answer without sources beats a failed turn
            logger.warning("source_attribution_failed", error=repr(exc))
            outcome.sources = []
            counts["failed"] = True
        finally:
            if streaming is not None:
                await streaming.aclose()
        _record_attribution_timings(outcome, {"attribution_ms": _elapsed_ms(started), **counts})
        return outcome.sources

    async def generate_text(
        self,
        *,
        outcome: PipelineOutcome,
        runtime: PipelineRuntime,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        sampling = QaSampling()
        _log_qa_prompt_size(outcome.qa_messages, runtime.generation.model_id, stream=False)
        generation_sampling = {
            "max_tokens": max_tokens or self.settings.max_output_tokens,
            "temperature": sampling.temperature if temperature is None else temperature,
            "seed": sampling.seed,
        }
        async with self.generation_semaphore:
            call = dict(
                runtime=runtime.generation,
                messages=outcome.qa_messages,
                stage=StageName.GENERATION,
                **generation_sampling,
                timeout=self.settings.generation_timeout_seconds,
            )
            if outcome.trace is None:
                answer = await self.llm_router.chat_completion_text(**call)
            else:
                response = await self.llm_router.chat_completion(**call)
                choice = response["choices"][0]
                outcome.trace["generation"] = {
                    "finish_reason": choice.get("finish_reason"),
                    "usage": deepcopy(response.get("usage")),
                    "upstream_model": response.get("model"),
                    "upstream_response_id": response.get("id"),
                    "message": deepcopy(choice["message"]),
                    "sampling": generation_sampling,
                }
                answer = completion_text(response)
        logger.info(
            "generation_completed",
            model_id=runtime.generation.model_id,
            answer_chars=len(answer),
            **preview_field("answer_preview", answer, 200),
        )
        return answer

    async def stream_text(
        self,
        *,
        outcome: PipelineOutcome,
        runtime: PipelineRuntime,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_answer_model: Callable[[str], None] | None = None,
    ):
        sampling = QaSampling()
        _log_qa_prompt_size(outcome.qa_messages, runtime.generation.model_id, stream=True)
        total_chars = 0
        async with self.generation_semaphore:
            identity = {"on_answer_model": on_answer_model} if on_answer_model is not None else {}
            async for token in self.llm_router.stream_chat_completion(
                runtime=runtime.generation,
                messages=outcome.qa_messages,
                stage=StageName.GENERATION,
                max_tokens=max_tokens or self.settings.max_output_tokens,
                temperature=sampling.temperature if temperature is None else temperature,
                seed=sampling.seed,
                timeout=self.settings.generation_timeout_seconds,
                **identity,
            ):
                total_chars += len(token)
                yield token
        logger.info(
            "generation_stream_completed",
            model_id=runtime.generation.model_id,
            answer_chars=total_chars,
        )

    async def _timed_stage(
        self,
        stage_name: str,
        emit: Callable[[str, str, float | None, dict[str, Any] | None, str | None], Awaitable[None]],
        fn: Callable[[], Awaitable[Any] | Any],
        durations: dict[str, float],
        details: dict[str, dict[str, Any]],
        model_id: str | None = None,
        detail_of: Callable[[Any], dict[str, Any]] | None = None,
    ) -> Any:
        """`detail_of` builds the stage detail from the result instead of `_stage_detail`."""
        await emit(stage_name, StageStatus.STARTED, None, None, model_id)
        started = time.perf_counter()
        try:
            result = fn()
            if hasattr(result, "__await__"):
                result = await result
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            detail = detail_of(result) if detail_of is not None else self._stage_detail(stage_name, result)
            durations[stage_name] = duration_ms
            details[stage_name] = detail
            await emit(stage_name, StageStatus.COMPLETED, duration_ms, detail, model_id)
            return result
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            durations[stage_name] = duration_ms
            await emit(stage_name, StageStatus.FAILED, duration_ms, None, model_id)
            raise

    def _abbreviation_detail(self, question: str, dialogue_history: str) -> str:
        return find_candidates_to_abbreviations(
            question + "\n" + dialogue_history,
            self.resources.abbreviations,
            self.resources.stemmer,
        )

    async def _route_turn(self, question: str, dialogue_history: str, runtime: ModelRuntime) -> str:
        """The kind of the turn (routing.py); the stand's previous behaviour ("nsu") when the call fails."""
        try:
            reply = await self.llm_router.chat_completion_text(
                runtime=runtime,
                messages=route_messages(question, dialogue_history),
                stage="turn_routing",
                max_tokens=20,
                temperature=0.0,
                response_format=ROUTE_SCHEMA,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                timeout=self.settings.rewrite_timeout_seconds,
            )
            return parse_route(reply, question)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("turn_routing_failed", model_id=runtime.model_id, error=repr(exc)[:200])
            return FALLBACK_ROUTE

    async def _rewrite_question(self, question: str, dialogue_history: str, runtime: ModelRuntime) -> list[str]:
        input_messages = prepare_prompt_for_rewriting(
            question,
            dialogue_history,
            self.resources.abbreviations,
            self.resources.stemmer,
        )
        if not input_messages:
            return []
        sampling = RewriteSampling()
        if not await self._prompt_fits(input_messages, runtime, sampling.max_tokens):
            raise ValueError("Вопрос, история и инструкции переписывания не помещаются в контекст модели.")
        async with self.rewrite_semaphore:
            rewritten = await self.llm_router.chat_completion_text(
                runtime=runtime,
                messages=input_messages,
                stage=StageName.QUERY_REWRITE,
                max_tokens=sampling.max_tokens,
                temperature=sampling.temperature,
                seed=sampling.seed,
                timeout=self.settings.rewrite_timeout_seconds,
            )
        # `parse_rewritten_queries` strips <think>...</think> blocks and
        # filters bare tags before splitting on newlines — necessary because
        # thinking models (Qwen3 etc.) otherwise leak `<think>`, fragments
        # of their reasoning, and `</think>` straight into the retrieval
        # queries.
        parsed = parse_rewritten_queries(rewritten)
        # Always include the raw user question as the first search query.
        # Rationale: rewrite sometimes decomposes a multi-entity question
        # into sub-questions that lose one of the entities (e.g. "Who is A?
        # What connects them with B?" → "Who is A" + "What connects A with B"
        # — both queries embed/match poorly against docs that only mention B
        # in isolation, and the reranker then drops B-only chunks as
        # irrelevant for any of those queries). The raw question is the only
        # string guaranteed to contain every entity the user wrote, so it
        # boosts both retrieval (BM25 picks up every named token) and rerank
        # (chunks about either entity score well against the literal user
        # question). Dedupe collapses overlap with rewrites.
        combined = [question, *parsed]
        # Defence: the rewrite system prompt asks the model to "decompose
        # multi-aspect questions into several search queries". Without a
        # cap, a sufficiently broad question can yield 30+ queries — each
        # then triggers FAISS + BM25 retrieval and a rerank LLM call per
        # candidate chunk. Dedupe (case-insensitive) and clip.
        capped = _dedupe_and_cap_queries(combined, self.settings.max_rewrite_queries)
        logger.info(
            "rewrite_parsed",
            model_id=runtime.model_id,
            **preview_field("raw_preview", rewritten, 300),
            raw_chars=len(rewritten),
            had_thinking=has_thinking(rewritten),
            parsed_count=len(parsed),
            unique_count=len(capped),
            was_capped=len(combined) > len(capped),
            includes_original=question in capped,
        )
        return capped

    async def _retrieve(self, search_queries: list[str], early: Any = None) -> list[dict[str, Any]]:
        raise NotImplementedError("Use RaguRagPipeline for graph retrieval.")

    def _rerank_inputs(
        self, question: str, resolved: str, dialogue_history: str, *, has_memory: bool
    ) -> tuple[str, str]:
        if self.settings.rerank_question_source == "resolved":
            return resolved, "" if has_memory else dialogue_history
        if question == resolved:
            return question, dialogue_history
        combined = (
            "Исходная реплика пользователя (сохраните все её просьбы и ограничения):\n"
            + question
            + "\n\nСамостоятельная формулировка для разрешения ссылок по истории "
            "(уточняет исходную реплику, но не заменяет её):\n"
            + resolved
        )
        return combined, dialogue_history

    def _start_early_query(
        self, question: str, dialogue_history: str, runtime: ModelRuntime, *, rerank_question: str | None = None
    ) -> Any:
        """EARLY_FIRST_QUERY hook: the graph pipeline starts retrieval and optional scores; here nothing."""
        return None

    async def _run_retrieval(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run a blocking retrieval call on the dedicated executor when present,
        else fall back to the default asyncio thread pool."""
        if self.retrieval_executor is not None:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self.retrieval_executor, functools.partial(fn, *args))
        return await asyncio.to_thread(fn, *args)

    def _fuse(self, retrieval_batches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        fused = []
        for batch in retrieval_batches:
            candidates = combine_relevant_chunks(batch["dense"], batch["lexical"])
            fused.append({"query": batch["query"], "candidates": candidates})
        return fused

    async def _rerank(
        self,
        fused_batches: list[dict[str, Any]],
        user_question: str,
        dialogue_history: str,
        runtime: ModelRuntime,
        early: Any = None,
    ) -> list[tuple[int, float]]:
        # Per-query coverage (meno_stand research model): each rewrite query keeps
        # its OWN top-`rerank_top_k` after reranking, and the per-query winners are
        # unioned across queries — so a document that ranks well for ANY rewrite
        # query survives, instead of being dropped by a single global candidate cap
        # (the regression introduced when this was collapsed to one global list).
        # `rerank_candidates_per_query` is the load guard, applied per query as its
        # name says. The rerank score judges usefulness against the USER QUESTION
        # (query-independent), so each UNIQUE chunk is scored only once and reused.
        capped_batches: list[list[tuple[int, float]]] = [
            _cap_rerank_candidates(batch["candidates"], self.settings.rerank_candidates_per_query)
            for batch in fused_batches
        ]
        unique_ids: list[int] = []
        seen: set[int] = set()
        for cands in capped_batches:
            for chunk_id, _ in cands:
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    unique_ids.append(chunk_id)
        calls = new_rerank_calls()
        if not unique_ids:
            output = _RerankOutput([])
            output.scored_candidates = 0
            output.candidate_scores = {}
            output.llm_calls = calls
            return output
        with counting_rerank_calls(calls):
            warm_up = self._rerank_warm_up(len(unique_ids))
            first = ([await self._score_chunk_with_llm(user_question, dialogue_history, unique_ids[0], runtime)]
                     if warm_up else [])
            scores = first + list(await asyncio.gather(
                *[self._score_chunk_with_llm(user_question, dialogue_history, chunk_id, runtime)
                  for chunk_id in unique_ids[len(first):]]
            ))
        score_by_id = dict(zip(unique_ids, scores, strict=False))
        global_chunks: list[tuple[int, float]] = []
        for cands in capped_batches:
            if not cands:
                continue
            merged = [
                (chunk_id, rerank_merge_score(retrieval_score, score_by_id[chunk_id], self.settings.rerank_weight))
                for chunk_id, retrieval_score in cands
            ]
            ordered = sorted(filter(lambda it: it[1] > 0.0, merged), key=lambda it: (-it[1], it[0]))
            if len(ordered) > self.settings.rerank_top_k:
                ordered = ordered[: self.settings.rerank_top_k]
            global_chunks = combine_relevant_chunks(global_chunks, ordered)
        # Global ceiling across all rewrite queries: without it a multi-aspect
        # rewrite (e.g. 8 queries × rerank_top_k) could flood the QA context.
        if len(global_chunks) > self.settings.max_context_chunks:
            global_chunks = global_chunks[: self.settings.max_context_chunks]
        # Carry the unique-scored count ON the result (concurrent requests can't
        # clobber shared state); it backs the "Отобрано топ-N из X" UI count.
        output = _RerankOutput(global_chunks)
        output.scored_candidates = len(unique_ids)
        output.candidate_scores = score_by_id
        output.llm_calls = calls
        return output

    async def _score_chunk_with_llm(
        self, user_question: str, dialogue_history: str, chunk_id: int, runtime: ModelRuntime
    ) -> float:
        cur_doc = prepare_context(
            indices_of_relevant_chunks=[chunk_id],
            scores_of_relevant_chunks=[1.0],
            documents=self.resources.documents,
            chunk_mapping=self.resources.chunk_mapping,
            min_document_quality=0.0,
        )[0][0]
        return await self._score_document_with_llm(user_question, dialogue_history, cur_doc, runtime, chunk_id)

    async def _score_document_with_llm(
        self, user_question: str, dialogue_history: str, cur_doc: str, runtime: ModelRuntime, chunk_id: Any
    ) -> float:
        order = self.settings.rerank_prompt_order
        prompt = build_prompt(
            user_question, dialogue_history, cur_doc, self.resources.abbreviations, self.resources.stemmer,
            order=order, abbreviation_cache=getattr(self.resources, "abbreviation_tokens", None),
        )
        if not await self._prompt_fits(prompt, runtime, 20, chat_template_kwargs={"enable_thinking": False}):
            overhead = build_prompt(
                user_question, dialogue_history, " ", self.resources.abbreviations, self.resources.stemmer,
                order=order, abbreviation_cache=getattr(self.resources, "abbreviation_tokens", None),
            )
            if not await self._prompt_fits(overhead, runtime, 20, chat_template_kwargs={"enable_thinking": False}):
                raise ValueError("Вопрос, история и инструкции реранкера не помещаются в контекст модели.")
            if len(cur_doc) <= 1:
                raise ValueError("Вопрос, история и инструкции реранкера не помещаются в контекст модели.")
            middle = len(cur_doc) // 2
            boundary = cur_doc.rfind(" ", len(cur_doc) // 4, middle + 1)
            if boundary >= 0:
                middle = boundary + 1
            middle = min(len(cur_doc) - 1, max(1, middle))
            logger.warning("rerank_document_split", model_id=runtime.model_id, chunk_id=chunk_id,
                           document_chars=len(cur_doc))
            first = await self._score_document_with_llm(
                user_question, dialogue_history, cur_doc[:middle], runtime, chunk_id,
            )
            second = await self._score_document_with_llm(
                user_question, dialogue_history, cur_doc[middle:], runtime, chunk_id,
            )
            return max(first, second)
        sampling = RerankSampling()
        # `chat_template_kwargs.enable_thinking=False` is the Qwen3 convention
        # for skipping the `<think>...</think>` preamble in the chat template.
        # vLLM forwards `chat_template_kwargs` into the jinja renderer. Critical
        # for rerank: with `max_tokens=1` a Qwen3 model otherwise spends its
        # only token on `<think>` and never emits a classifier digit, leaving
        # the response with no "0"/"1"/"2" in top_logprobs. The parser rejects
        # that response and triggers the JSON fallback below.
        #
        # Harmless for models without thinking — unknown chat_template_kwargs
        # are ignored by their templates. For non-Qwen3 thinking models that
        # don't recognise the flag (e.g. DeepSeek-R1), this won't help and the
        # JSON fallback below catches the failure to keep rerank working.
        guidance: dict[str, Any] = {"guided_choice": ["0", "1", "2"]}
        if runtime.provider == "vllm" and self.settings.rerank_guidance == "structured":
            guidance = {"structured_outputs": {"choice": ["0", "1", "2"]}}
        rerank_extra_body: dict[str, Any] = {
            **guidance,
            "chat_template_kwargs": {"enable_thinking": False},
            **self._rerank_priority(runtime),
        }
        async with self.rerank_semaphore:
            try:
                _count_rerank_request()
                response = await self.llm_router.chat_completion(
                    runtime=runtime,
                    messages=prompt,
                    stage=StageName.RERANK,
                    max_tokens=sampling.max_tokens,
                    temperature=sampling.temperature,
                    logprobs=sampling.logprobs,
                    top_logprobs=sampling.top_logprobs,
                    extra_body=rerank_extra_body,
                    timeout=self.settings.rerank_timeout_seconds,
                )
                _count_rerank_usage(response)
                _log_rerank_choice(response, chunk_id=chunk_id, model_id=runtime.model_id)
                return score_from_logprobs(response["choices"][0])
            except Exception as exc:
                if isinstance(exc, httpx.RequestError):
                    raise
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500:
                    raise
                logger.warning("rerank_guided_choice_failed", chunk_id=chunk_id, error=str(exc))
                # JSON fallback needs a multi-token budget for the {"label": "X"} envelope.
                # Matches meno_stand rerank_utils.py:106-129.
                _count_rerank_request(fallback=True)
                response = await self.llm_router.chat_completion(
                    runtime=runtime,
                    messages=build_prompt(
                        user_question,
                        dialogue_history,
                        cur_doc,
                        self.resources.abbreviations,
                        self.resources.stemmer,
                        is_json=True,
                        order=order,
                        abbreviation_cache=getattr(self.resources, "abbreviation_tokens", None),
                    ),
                    stage=StageName.RERANK,
                    max_tokens=20,
                    temperature=0.0,
                    response_format=response_format_schema(),
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}, **self._rerank_priority(runtime)},
                    timeout=self.settings.rerank_timeout_seconds,
                )
                _count_rerank_usage(response)
                return score_from_json_response(str(response["choices"][0]["message"]["content"]))

    def _rerank_warm_up(self, candidates: int) -> bool:
        """With the question-first prompt order the turn's first candidate is scored alone: vLLM caches a prefix only
        once it is computed, so the calls admitted with the first would each compute the shared part again."""
        return self.settings.llm_rerank and self.settings.rerank_prompt_order == "question_first" and candidates > 1

    def _rerank_priority(self, runtime: ModelRuntime) -> dict[str, int]:
        """vLLM's ``priority`` of a rerank call, only when RERANK_PRIORITY is set: vLLM rejects a non-zero priority
        without --scheduling-policy priority, and 0 (the default) must leave the request as it was."""
        priority = self.settings.rerank_priority
        return {"priority": priority} if priority and runtime.provider == "vllm" else {}

    async def _prompt_fits(self, messages, runtime, completion_tokens, *, chat_template_kwargs=None):
        tokenizer = getattr(self.llm_router, "tokenize_messages", None)
        if tokenizer is None:
            return True
        # Byte-fallback tokens can split a single Unicode character. UTF-8 bytes,
        # with the template margin, bound byte-based tokenizers conservatively;
        # counting characters would wrongly skip tokenization for rare scripts.
        known = getattr(self, "_context_lengths", {}).get((runtime.base_url, runtime.model_id))
        byte_count = sum(len(str(message.get("content") or "").encode("utf-8")) for message in messages)
        if known is not None and byte_count + completion_tokens + 32 + PROMPT_TEMPLATE_MARGIN_TOKENS <= known:
            return True
        budget = await tokenizer(runtime=runtime, messages=messages, chat_template_kwargs=chat_template_kwargs)
        if budget is None:
            return True
        count, context = budget
        if not hasattr(self, "_context_lengths"):
            self._context_lengths = {}
        self._context_lengths[(runtime.base_url, runtime.model_id)] = context
        fits = count + completion_tokens + 32 <= context
        if not fits:
            logger.warning("llm_prompt_over_budget", model_id=runtime.model_id, prompt_tokens=count,
                           context_length=context, reserved_output_tokens=completion_tokens)
        return fits

    def _assemble_context(
        self, chunks: list[tuple[int, float]], budget_override: int | None = None
    ) -> tuple[str, list[dict[str, str]]]:
        capture_evidence = getattr(chunks, "capture_evidence", False)
        if capture_evidence:
            cast(_RerankOutput, chunks).final_evidence = []
        if not chunks:
            return "", []
        prepared_context, prepared_sources = prepare_context(
            indices_of_relevant_chunks=[item[0] for item in chunks],
            scores_of_relevant_chunks=[item[1] for item in chunks],
            documents=self.resources.documents,
            chunk_mapping=self.resources.chunk_mapping,
            min_document_quality=self.settings.min_document_quality,
            numbered=self.settings.context_style == "legacy",
            chunk_addresses=self.resources.chunk_addresses or None,
        )
        # Char-budget selection (below): `sources` and `context` stay in sync.
        # `budget_override` lets the caller reserve room for few-shots so the
        # combined QA prompt stays within `max_qa_prompt_chars`.
        budget = self.settings.max_qa_prompt_chars if budget_override is None else budget_override
        kept_context: list[str] = []
        kept_sources: list[dict[str, Any]] = []
        total = 0
        sep_chars = len("\n\n")
        ordered_documents: list[int] = []
        if capture_evidence:
            relevant_documents = prepare_relevant_documents(
                [item[0] for item in chunks], [item[1] for item in chunks], self.resources.documents,
                self.resources.chunk_mapping, self.settings.min_document_quality,
            )
            ordered_documents = sorted(relevant_documents, key=lambda index: relevant_documents[index]["relevance"])
        # The documents are shown weakest first (the strongest next to the question), but a binding budget keeps the
        # strongest: they are chosen from the end of the display order, one that does not fit is skipped, and the kept
        # ones are shown in the display order. The loop used to stop at the first document of the display order that
        # did not fit, so one long weak document emptied the context (audit of 18.11, tests/test_context_budget.py).
        legacy = self.settings.context_style == "legacy"

        def header(number: int) -> str:
            return f"==========\nDOCUMENT {number}\n==========" if legacy else "==========\nИСТОЧНИК\n=========="

        bodies = [doc_text.strip() for doc_text in prepared_context]
        widest = len(header(len(bodies)))  # the kept documents are numbered 1..n, no header is longer than this
        keep: set[int] = set()
        for idx in range(len(bodies) - 1, -1, -1):
            extra = widest + 2 + len(bodies[idx]) + (sep_chars if keep else 0)
            if total + extra <= budget:
                keep.add(idx)
                total += extra
        if len(keep) < len(bodies):
            logger.warning(
                "qa_context_truncated",
                budget_chars=budget,
                docs_kept=len(keep),
                docs_dropped=len(bodies) - len(keep),
                dropped_chars=sum(len(bodies[idx]) for idx in range(len(bodies)) if idx not in keep),
            )
        total = 0
        for idx in sorted(keep):
            source = prepared_sources[idx]
            piece = f"{header(len(kept_context) + 1)}\n\n{bodies[idx]}"
            extra = len(piece) + (sep_chars if kept_context else 0)
            kept_context.append(piece)
            kept_sources.append(source)
            total += extra
            if capture_evidence:
                document_index = ordered_documents[idx]
                evidence = cast(_RerankOutput, chunks).final_evidence
                assert evidence is not None
                evidence.append({
                    "kind": "document",
                    "text": piece,
                    "context_start": total - len(piece),
                    "context_end": total,
                    "document_index": document_index,
                    "chunk_ids": [int(cid) for cid, _score in chunks
                                  if self.resources.chunk_mapping[str(cid)]["doc_index"] == document_index],
                    "sources": flatten_sources([source]),
                })
        context = "\n\n".join(kept_context)
        sources = flatten_sources(kept_sources, self.settings.source_urls_per_document)
        return context, sources

    def _stage_detail(self, stage_name: str, result: Any) -> dict[str, Any]:
        if stage_name == StageName.ABBREVIATION_EXPANSION:
            return {"expanded": result, "original": ""}
        if stage_name == StageName.QUERY_REWRITE:
            return {"resolved_coreferences": result[0] if result else "", "search_queries": result}
        if stage_name == StageName.FEWSHOT_SELECTION:
            # Surfaced in the (collapsible) processing chain so the user can
            # see which similar curated cases the system attached as examples.
            examples = result or []
            return {
                "count": len(examples),
                "examples": [
                    {
                        "question": example.question,
                        "answer_preview": example.answer[:300],
                        "score": round(float(score), 4),
                    }
                    for example, score in examples
                ],
            }
        if stage_name == StageName.RETRIEVAL:
            dense = sum(len(batch["dense"]) for batch in result)
            lexical = sum(len(batch["lexical"]) for batch in result)
            return {"chunks_found": dense + lexical, "multilingual": dense, "bm25": lexical}
        if stage_name == StageName.FUSION:
            return {"candidates": sum(len(batch["candidates"]) for batch in result)}
        if stage_name == StageName.RERANK:
            # `from`: how many candidates the reranker scored (input). `kept`:
            # how many survived the > 0 score filter and global cap (output).
            # UI uses both to render "Отобрано топ-{kept} из {from}". The input
            # count rides on the result object (see _RerankOutput); a plain list
            # (e.g. rerank never ran) falls back to its own length.
            scored = getattr(result, "scored_candidates", len(result))
            detail: dict[str, Any] = {"kept": len(result), "from": scored}
            calls = getattr(result, "llm_calls", None)
            if calls is not None:
                detail["timings"] = rerank_timings(calls)
            return detail
        if stage_name == StageName.CONTEXT_ASSEMBLY:
            context, sources = result
            return {"sources": len(sources), "context_tokens": max(1, len(context.split())) if context else 0}
        return {}

    def _select_fewshots(self, question: str, search_queries: list[str]) -> list[tuple[Any, float]]:
        """Pick few-shot examples for the QA prompt as (example, score) pairs.

        Fully fail-safe: ANY error (disabled flag, retriever fault, bad data)
        degrades to an empty list so the answer is always produced. Retrieval
        uses the rewritten (coreference-resolved) queries together with the raw
        question so follow-up turns ("а чем он занимается?") still match. The
        result is bounded by `max_fewshots_chars` so few-shots can never blow
        the QA prompt budget.
        """
        try:
            if not self.resources.fewshots_enabled:
                return []
            query_text = " ".join([question, *(search_queries or [])]).strip()
            if not query_text:
                return []
            scored = self.resources.fewshot_retriever.retrieve(query_text, k=self.settings.n_few_shots)
            budget = self.settings.max_fewshots_chars
            kept: list[tuple[Any, float]] = []
            used = 0
            for example, score in scored:
                cost = len(example.question) + len(example.answer) + _FEWSHOT_RENDER_OVERHEAD
                if kept and used + cost > budget:
                    break
                kept.append((example, score))
                used += cost
            logger.info("fewshots_selected", count=len(kept), chars=used)
            return kept
        except Exception as exc:
            logger.warning("fewshots_selection_failed", error=repr(exc))
            return []

    @staticmethod
    def _fewshots_char_cost(fewshots: list[tuple[Any, float]]) -> int:
        return sum(len(ex.question) + len(ex.answer) + _FEWSHOT_RENDER_OVERHEAD for ex, _score in fewshots)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


# The LLM-rerank calls of one turn, counted for its stage timings (recorded only). The scoring tasks of a turn start
# inside counting_rerank_calls and inherit its context, so concurrent turns count apart.
_RERANK_CALLS: ContextVar[dict[str, int] | None] = ContextVar("rerank_llm_calls", default=None)


def new_rerank_calls() -> dict[str, int]:
    return {"llm_calls": 0, "json_fallback_calls": 0, "usage_reported": 0, "prompt_tokens": 0,
            "cached_reported": 0, "cached_tokens": 0}


@contextlib.contextmanager
def counting_rerank_calls(calls: dict[str, int]):
    token = _RERANK_CALLS.set(calls)
    try:
        yield calls
    finally:
        _RERANK_CALLS.reset(token)


def _count_rerank_request(*, fallback: bool = False) -> None:
    calls = _RERANK_CALLS.get()
    if calls is None:
        return
    calls["llm_calls"] += 1
    if fallback:
        calls["json_fallback_calls"] += 1


def _count_rerank_usage(response: Any) -> None:
    """Prompt tokens and, when the server reports them (vLLM --enable-prompt-tokens-details), cached tokens."""
    calls = _RERANK_CALLS.get()
    if calls is None or not isinstance(response, dict):
        return
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return
    prompt_tokens = usage.get("prompt_tokens")
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        calls["usage_reported"] += 1
        calls["prompt_tokens"] += prompt_tokens
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if isinstance(cached, int) and not isinstance(cached, bool):
        calls["cached_reported"] += 1
        calls["cached_tokens"] += cached


def rerank_timings(calls: dict[str, int]) -> dict[str, Any]:
    """The rerank stage's timings: LLM calls; prompt and cached tokens only when some response reported them."""
    return {
        "llm_calls": calls["llm_calls"],
        "json_fallback_calls": calls["json_fallback_calls"],
        "prompt_tokens": calls["prompt_tokens"] if calls["usage_reported"] else None,
        "cached_tokens": calls["cached_tokens"] if calls["cached_reported"] else None,
        "usage_reported": calls["usage_reported"],
        "cached_reported": calls["cached_reported"],
    }


def _record_attribution_timings(outcome: PipelineOutcome, timings: dict[str, Any]) -> None:
    """The source attribution after the answer, next to the stage details (not a stage: it has no duration of its
    own in stage_durations_ms, so nothing changes in the stage list or its sum)."""
    outcome.stage_details["source_attribution"] = {"timings": timings}
    if outcome.trace is not None:
        outcome.trace.setdefault("stage_details", {})["source_attribution"] = {"timings": dict(timings)}


_LARGE_QA_PROMPT_CHARS_WARN = 30000
# Approximate per-example chars added by the few-shot prompt template
# ("--- ПРИМЕР n ---", "Вопрос: ", "Ответ: ", blank lines) on top of the raw
# question+answer text. Used for budget accounting only — a rough upper bound.
_FEWSHOT_RENDER_OVERHEAD = 40


class _RerankOutput(list):
    """The reranked ``(chunk_id, score)`` list, plus how many candidates were
    actually scored. Subclassing ``list`` keeps every downstream consumer
    working while letting the rerank stage detail read its input count off the
    result instead of shared pipeline state."""

    scored_candidates: int = 0
    # Raw per-candidate rerank LLM score for EVERY unique scored chunk id
    # (including those later dropped by top_k/max_context_chunks). Kept for
    # trace capture; None when not populated. Set on the result object so
    # concurrent requests never share state.
    candidate_scores: dict[int, float] | None = None
    capture_evidence: bool = False
    final_evidence: list[dict[str, Any]] | None = None
    # LLM calls and prompt tokens of the scoring (new_rerank_calls), for the stage's timings; recorded only
    llm_calls: dict[str, int] | None = None


@contextlib.asynccontextmanager
async def _maybe_semaphore(semaphore: asyncio.Semaphore | None) -> AsyncIterator[None]:
    """Acquire `semaphore` if provided, else a no-op — lets the bm25 bound be
    optional without sprinkling None-checks at the call site."""
    if semaphore is None:
        yield
    else:
        async with semaphore:
            yield


def build_retrieved_records(
    reranked_chunks: list[tuple[int, float]],
    chunk_mapping: dict[str, dict[str, int]],
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Structured record of the rerank-selected chunks: id, rank, merged score, source.

    Title/URL are resolved via the same chunk->document mapping the context
    assembler uses. Unknown chunk ids degrade to empty source strings rather
    than raising, so capture can never break a successful response.
    """
    records: list[dict[str, Any]] = []
    for ordinal, (chunk_id, merged) in enumerate(reranked_chunks):
        title, url = "", ""
        mapping = chunk_mapping.get(str(chunk_id))
        if mapping is not None:
            doc_index = mapping.get("doc_index")
            if doc_index is not None and 0 <= doc_index < len(documents):
                doc = documents[doc_index]
                title = doc.get("doc_title", "") or ""
                urls = normalize_urls(doc.get("url"))
                url = urls[0] if urls else ""
        records.append(
            {
                "chunk_id": int(chunk_id),
                "ordinal": ordinal,
                "merged_score": float(merged),
                "title": title,
                "url": url,
            }
        )
    return records


def _cap_rerank_candidates(candidates: list[tuple[int, float]], cap: int) -> list[tuple[int, float]]:
    """Keep only the top-`cap` fused candidates before LLM reranking.

    Candidates arrive pre-sorted by retrieval score (combine_relevant_chunks),
    so this drops the least-promising tail. `cap <= 0` disables the cut. Named
    and tested because it is a load-bearing bound on per-request vLLM rerank
    calls, mirroring `_dedupe_and_cap_queries`.
    """
    if cap > 0 and len(candidates) > cap:
        return candidates[:cap]
    return candidates


def _dedupe_and_cap_queries(queries: list[str], max_queries: int) -> list[str]:
    """Case-insensitive dedupe preserving order, then clip to max_queries.

    Trivial helper but kept named/testable because the cap is a load-bearing
    defence against runaway retrievals and reranks downstream.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        norm = " ".join(q.lower().split())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(q)
    if max_queries > 0 and len(unique) > max_queries:
        return unique[:max_queries]
    return unique


def _log_qa_prompt_size(messages: list[dict[str, str]], model_id: str, *, stream: bool) -> None:
    try:
        total = sum(len(m.get("content", "")) for m in messages)
        log = logger.bind(model_id=model_id, stream=stream, stage=StageName.GENERATION)
        if total > _LARGE_QA_PROMPT_CHARS_WARN:
            log.warning(
                "qa_prompt_oversized",
                qa_prompt_chars=total,
                qa_prompt_messages=len(messages),
                threshold_chars=_LARGE_QA_PROMPT_CHARS_WARN,
            )
        else:
            log.info("qa_prompt_size", qa_prompt_chars=total, qa_prompt_messages=len(messages))
    except Exception:  # pragma: no cover
        logger.debug("qa_prompt_size_log_failed", exc_info=True)


def _log_rerank_choice(response: dict[str, Any], *, chunk_id: int, model_id: str) -> None:
    try:
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason")
        logprobs = choice.get("logprobs") or {}
        content_logprobs = logprobs.get("content") or []
        first = content_logprobs[0] if content_logprobs else {}
        top = first.get("top_logprobs") or []
        logger.info(
            "rerank_choice",
            chunk_id=chunk_id,
            model_id=model_id,
            first_token=first.get("token"),
            first_logprob=first.get("logprob"),
            top_tokens=[(t.get("token"), t.get("logprob")) for t in top],
            finish_reason=finish_reason,
            **preview_field("content_preview", content, 50),
        )
    except Exception:  # pragma: no cover
        logger.debug("rerank_choice_log_failed", chunk_id=chunk_id, exc_info=True)


def extract_question_and_history(messages: list[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
    """The last user message is the question; the messages before it are the history, in order. A user turn that got
    no answer stays (a dialogue dump without the assistant's replies, a request that failed); an answer before any
    question does not."""
    if not messages:
        raise ValueError("messages must not be empty")
    user_indices = [idx for idx, msg in enumerate(messages) if msg.role == "user"]
    if not user_indices:
        raise ValueError("messages must contain at least one user message")
    last_user_idx = user_indices[-1]
    question = " ".join(messages[last_user_idx].content.strip().split()).strip()
    if not question:
        raise ValueError("The current user question is empty.")
    history: list[dict[str, str]] = []
    for msg in messages[:last_user_idx]:
        if msg.role not in ("user", "assistant") or not msg.content.strip():
            continue
        if msg.role == "assistant" and not history:
            continue
        history.append({"role": msg.role, "content": msg.content})
    return question, history


def _answered_turns(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """The strictly alternating history of the nine-word history format (DIALOGUE_MEMORY=false): several messages of
    one side in a row join, and a question left without an answer stays out."""
    turns: list[list[str | None]] = []
    for msg in history:
        if msg["role"] == "user":
            if turns and turns[-1][1] is None:
                turns[-1][0] = f"{turns[-1][0]}\n{msg['content']}"
            else:
                turns.append([msg["content"], None])
        elif turns:
            turns[-1][1] = msg["content"] if turns[-1][1] is None else f"{turns[-1][1]}\n{msg['content']}"
    out: list[dict[str, str]] = []
    for user_content, assistant_content in turns:
        if user_content is not None and assistant_content is not None:
            out += [{"role": "user", "content": user_content}, {"role": "assistant", "content": assistant_content}]
    return out
