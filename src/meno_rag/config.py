import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_host: str = Field(default="0.0.0.0", validation_alias="APP_HOST")
    app_port: int = Field(default=9006, validation_alias="APP_PORT")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    # Whether the application log may carry short excerpts of message content (up to 200
    # chars of an answer, 300 of the rewritten search queries). They make a bad answer
    # diagnosable from the log alone. They are also personal data, so the log then needs an
    # approved retention period and restricted access, and the Policy has to say so — set
    # this to false wherever that does not hold.
    log_content_previews: bool = Field(default=True, validation_alias="LOG_CONTENT_PREVIEWS")
    app_env: str = Field(default="development", validation_alias=AliasChoices("APP_ENV", "ENVIRONMENT"))
    prompt_timezone: str = Field(default="Asia/Novosibirsk", validation_alias="PROMPT_TIMEZONE")

    @field_validator("prompt_timezone")
    @classmethod
    def _check_prompt_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError("PROMPT_TIMEZONE must name an available IANA timezone.") from exc
        return value

    database_url: str = Field(
        default="sqlite+aiosqlite:///./var/meno_rag.sqlite3",
        validation_alias="DATABASE_URL",
    )

    openai_api_key: str = Field(default="EMPTY", validation_alias=AliasChoices("OPENAI_API_KEY", "VLLM_API_KEY"))
    vllm_endpoint_api_keys: dict[str, str] = Field(default_factory=dict, validation_alias="VLLM_ENDPOINT_API_KEYS")
    vllm_endpoints: str = Field(default="http://127.0.0.1:9020", validation_alias="VLLM_ENDPOINTS")
    vllm_fallback_endpoints: str = Field(default="", validation_alias="VLLM_FALLBACK_ENDPOINTS")
    abbreviation_index_path: Path | None = Field(default=None, validation_alias="ABBREVIATION_INDEX_PATH")
    chat_reserve_model: str | None = Field(default=None, validation_alias="CHAT_RESERVE_MODEL")
    default_model: str | None = Field(default=None, validation_alias=AliasChoices("DEFAULT_MODEL", "LLM_MODEL_NAME"))

    # Identity advertised to the Meno gateway (GET /meno/v1/manifest, protocol meno-backend/1).
    meno_backend_name: str = Field(default="RAGU", validation_alias="MENO_BACKEND_NAME")
    meno_backend_version: str = Field(default="nsu-ragu-2026-11", validation_alias="MENO_BACKEND_VERSION")
    meno_backend_build: str = Field(default="", validation_alias="MENO_BACKEND_BUILD")
    # "id=display name;id=display name" - how model ids are shown in the gateway's arena.
    llm_display_names: str = Field(default="gemma-4-12B-it=Gemma 4 12B", validation_alias="LLM_DISPLAY_NAMES")

    @field_validator("meno_backend_version")
    @classmethod
    def _check_meno_backend_version(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._+-]{1,64}", value):
            raise ValueError("MENO_BACKEND_VERSION must match [A-Za-z0-9._+-]{1,64}")
        return value

    @property
    def llm_display_name_map(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for pair in self.llm_display_names.split(";"):
            model_id, sep, name = pair.partition("=")
            if sep and model_id.strip() and name.strip():
                result[model_id.strip()] = name.strip()
        return result

    stand_resources_dir: Path = Field(default=Path("data"), validation_alias="STAND_RESOURCES_DIR")
    frida_embedder_name: str = Field(default="ai-forever/FRIDA", validation_alias="FRIDA_EMBEDDER_NAME")

    # `top_k`: how many candidates each retriever (FAISS, BM25) returns per
    # rewrite query before fusion. Set to 50 (down from the reference 60) —
    # `rerank_top_k=12` cuts to 12 per query anyway, so 50 saves rerank LLM
    # calls without measurable recall loss on the NSU corpus.
    top_k: int = Field(default=50, validation_alias="TOP_K")
    rerank_top_k: int = Field(default=12, validation_alias="RERANK_TOP_K")
    # Hard cap on candidates sent to the LLM reranker PER rewrite query. The
    # fused dense+lexical list can reach ~2*top_k (~100) per query, and rerank
    # issues one LLM call per candidate — by far the dominant vLLM cost under
    # load. Candidates arrive pre-sorted by retrieval score, and rerank is
    # pointwise (independent per chunk), so cutting the low-ranked tail before
    # rerank does NOT change the scores of survivors — it only forgoes rescuing
    # a chunk both retrievers under-ranked past this cap. Default 40 is
    # conservative (>3x the `rerank_top_k`=12 that survive per query); lower it
    # for more vLLM savings, raise it (or 0 = disable) if a recall eval regresses.
    rerank_candidates_per_query: int = Field(default=40, validation_alias="RERANK_CANDIDATES_PER_QUERY")
    rerank_weight: float = Field(default=0.8, validation_alias="RERANK_WEIGHT")
    min_document_quality: float = Field(default=0.0, validation_alias="MIN_DOCUMENT_QUALITY")
    max_history_answer_words: int = Field(default=9, validation_alias="MAX_HISTORY_ANSWER_WORDS")
    # Bumped from the 1024 used in the meno_stand reference: with a thinking
    # generation model (Qwen3, DeepSeek-R1, ...) ~500-900 tokens are consumed
    # by `<think>...</think>` before the visible answer starts, and 1024 total
    # routinely truncated answers mid-sentence (finish_reason="length"). 8192
    # leaves comfortable headroom even for long reasoning + long answers; the
    # `generation_truncated` WARNING surfaces any case that still overflows.
    max_output_tokens: int = Field(default=8192, validation_alias="MAX_OUTPUT_TOKENS")
    # Floor for max_tokens we send to providers. Even if MAX_OUTPUT_TOKENS is
    # set low in deployment env (or a frontend caller passes a tiny number),
    # we guarantee at least this many output tokens are budgeted — otherwise
    # users hit truncation mid-answer on responses that easily fit at 4k.
    min_output_tokens: int = Field(default=4096, validation_alias="MIN_OUTPUT_TOKENS")
    generation_temperature: float = Field(default=0.1, validation_alias="GENERATION_TEMPERATURE")

    # Defence in depth against an LLM that decomposes a question into 30+
    # search queries (each costing 2 retrievals + N rerank LLM calls + N
    # chunks merged into context). The reference research code has no such
    # caps, but a production service must stay bounded.
    max_rewrite_queries: int = Field(default=8, validation_alias="MAX_REWRITE_QUERIES")
    # Cap on the number of chunks that survive into the QA context after the
    # cumulative rerank merge across queries. Previously the per-query cap
    # `rerank_top_k` was the only limit, so a 30-query rewrite could push
    # 30*12=360 chunks into the prompt.
    # 16 since 19.11.2026: the LLM labels of the stand saturate at 1.0, so the cut at 12 dropped fragments the rerank
    # had rated relevant (35 of 92 missed evidence fragments were rerank candidates, 1 was kept). Unified-v1, 1454
    # tasks, stand-v6k3b, two judges: vital recall +0.014 [0.002; 0.026] (qwen) and +0.010 [-0.000; 0.020] (gpt-oss)
    # over 12, fewer contradictions (4.9% vs 5.4%, 3.4% vs 3.6%); context text +27% (median 24.2k vs 19.0k chars).
    max_context_chunks: int = Field(default=16, validation_alias="MAX_CONTEXT_CHUNKS")
    # Last-resort character budget for the QA prompt. ~60k chars ≈ 15k tokens
    # — fits the context window of most free-tier OpenRouter models.
    max_qa_prompt_chars: int = Field(default=60000, validation_alias="MAX_QA_PROMPT_CHARS")

    stand_compat_context_order: bool = Field(default=True, validation_alias="STAND_COMPAT_CONTEXT_ORDER")
    qa_fewshots_enabled: bool = Field(default=False, validation_alias="QA_FEWSHOTS_ENABLED")
    n_few_shots: int = Field(default=3, validation_alias="N_FEW_SHOTS")
    # Hard cap on the total characters of few-shot examples injected into the
    # QA prompt. Reserved out of `max_qa_prompt_chars` so few-shots can never
    # blow the QA prompt past its budget regardless of how verbose the matched
    # examples are.
    max_fewshots_chars: int = Field(default=8000, validation_alias="MAX_FEWSHOTS_CHARS")
    # Optional override for the few-shot corpus location. When unset, the file
    # shipped inside the package (`meno_rag/stand/fewshots_qa.json`) is used,
    # which is resolved relative to the source tree — NOT the process CWD — so
    # it works identically under uvicorn, systemd, Docker, and wheel installs.
    fewshots_path_override: Path | None = Field(default=None, validation_alias="FEWSHOTS_PATH")

    model_cache_ttl_seconds: float = Field(default=300.0, validation_alias="MODEL_CACHE_TTL_SECONDS")
    model_discovery_timeout_seconds: float = Field(default=5.0, validation_alias="MODEL_DISCOVERY_TIMEOUT_SECONDS")
    rewrite_timeout_seconds: float = Field(default=60.0, validation_alias="REWRITE_TIMEOUT_SECONDS")
    rerank_timeout_seconds: float = Field(default=120.0, validation_alias="RERANK_TIMEOUT_SECONDS")
    generation_timeout_seconds: float = Field(default=240.0, validation_alias="GENERATION_TIMEOUT_SECONDS")

    # Admission control: max chat requests allowed in flight before the API
    # fast-fails with 503 + Retry-After instead of queueing unboundedly. Sized
    # above the ~50-100 target (arena doubles it to ~200 concurrent streams) so
    # legitimate load is never rejected, while a runaway flood is capped. 0
    # disables the limit (legacy unbounded behavior).
    max_concurrent_chats: int = Field(default=256, validation_alias="MAX_CONCURRENT_CHATS")
    # Retention window in days for the retention CLI; <= 0 disables it (no data deleted).
    retention_days: int = Field(default=0, validation_alias="RETENTION_DAYS")
    # Allowed browser origins for CORS (comma-separated); empty → permissive "*". Prod sets
    # this to the real origin(s) to lock the API down.
    cors_allow_origins: str = Field(default="", validation_alias="CORS_ALLOW_ORIGINS")

    rewrite_concurrency: int = Field(default=32, validation_alias="REWRITE_CONCURRENCY")
    rerank_concurrency: int = Field(default=64, validation_alias="RERANK_CONCURRENCY")
    # vLLM's request priority of the LLM-rerank calls (a lower value is scheduled earlier). vLLM rejects a non-zero
    # priority unless it runs with --scheduling-policy priority, so 0 sends no field at all, as before. A positive
    # value (with that policy) lets the turn analysis, the rewrite and the answers of RAGU and Menon go before the
    # ~85 rerank prompts of a turn (speed audit of 19.11, П3); it changes the order of work, not its results.
    rerank_priority: int = Field(default=0, validation_alias="RERANK_PRIORITY")
    # The standalone question is the first search query: start its retrieval during the rewrite and reuse it
    # in the normal retrieval stage. EARLY_RERANK also lets its LLM scores overlap the rewrite. Both only change
    # scheduling; the question, prompts, candidate pools and score reuse remain the same.
    early_first_query: bool = Field(default=False, validation_alias="EARLY_FIRST_QUERY")
    # Only effective with EARLY_FIRST_QUERY. False overlaps graph retrieval alone; LLM scoring starts in the
    # normal rerank stage, so early LLM scoring does not compete with the rewrite for model capacity.
    early_rerank: bool = Field(default=True, validation_alias="EARLY_RERANK")
    generation_concurrency: int = Field(default=32, validation_alias="GENERATION_CONCURRENCY")
    embed_concurrency: int = Field(default=8, validation_alias="EMBED_CONCURRENCY")
    # BM25 (lexical) retrieval runs in threads. Bound it so a burst of concurrent
    # requests can't flood the thread pool and starve the FAISS/embed work that
    # shares it. CPU-bound; tune to core count.
    bm25_concurrency: int = Field(default=8, validation_alias="BM25_CONCURRENCY")
    # Dedicated thread pool for retrieval (FAISS + BM25), isolated from the
    # default asyncio executor so retrieval can't contend with unrelated
    # to-thread work. 0 = auto (embed_concurrency + bm25_concurrency).
    retrieval_executor_max_workers: int = Field(default=0, validation_alias="RETRIEVAL_EXECUTOR_MAX_WORKERS")

    frida_device: str = Field(default="auto", validation_alias="FRIDA_DEVICE")

    db_pool_size: int = Field(default=20, validation_alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, validation_alias="DB_MAX_OVERFLOW")

    # --- Durability (S0) ---
    sqlite_busy_timeout_ms: int = Field(default=5000, validation_alias="SQLITE_BUSY_TIMEOUT_MS")
    sqlite_synchronous: str = Field(default="NORMAL", validation_alias="SQLITE_SYNCHRONOUS")
    backup_enabled: bool = Field(default=True, validation_alias="BACKUP_ENABLED")
    backup_interval_hours: float = Field(default=6.0, validation_alias="BACKUP_INTERVAL_HOURS")
    backup_keep_interval: int = Field(default=24, validation_alias="BACKUP_KEEP_INTERVAL")
    backup_keep_daily: int = Field(default=7, validation_alias="BACKUP_KEEP_DAILY")
    backup_dir: Path = Field(default=Path("var/backups"), validation_alias="BACKUP_DIR")

    # --- Pipeline trace capture ---
    # Master toggle. Off by default → no second engine, no background writer,
    # no trace DB required. Flip on (per env) to collect debug/benchmark traces.
    capture_pipeline_trace: bool = Field(default=False, validation_alias="CAPTURE_PIPELINE_TRACE")
    # Fraction of requests traced WHEN capture is enabled. 1.0 = every request;
    # lower it under peak load to cut volume at the source.
    pipeline_trace_sample_rate: float = Field(default=1.0, validation_alias="PIPELINE_TRACE_SAMPLE_RATE")
    # Separate store so the main DB never grows. Dev: a sibling sqlite file.
    # Prod: a dedicated PostgreSQL database (e.g. postgresql+asyncpg://.../meno_rag_trace).
    trace_database_url: str = Field(
        default="sqlite+aiosqlite:///./var/meno_rag_trace.sqlite3",
        validation_alias="TRACE_DATABASE_URL",
    )
    # Bound on the background writer's buffer. Beyond it, traces are dropped
    # (counted, never blocking) so a write spike never stalls the serving path.
    pipeline_trace_queue_max: int = Field(default=1000, validation_alias="PIPELINE_TRACE_QUEUE_MAX")

    # --- Benchmark endpoint (developers only, token-gated at the nginx edge) ---
    # Empty = feature off, and it can only be turned on deliberately. A request
    # carrying this token in `Authorization: Bearer` gets the full pipeline trace
    # inline and writes nothing to production tables.
    bench_api_token: str = Field(default="", validation_alias="BENCH_API_TOKEN")
    # Separate concurrency budget. Real users are protected by the budgets being
    # SEPARATE — bench can never take a production slot — not by this number
    # being small, so it only needs to bound GPU contention. The old default of
    # 4 was chosen on the wrong reasoning ("benchmarks are throughput-insensitive")
    # and rejected a normal harness: firing 15 requests with asyncio.gather is
    # how benchmarks are run, and everything past the fourth got a 503.
    bench_max_concurrent: int = Field(default=16, validation_alias="BENCH_MAX_CONCURRENT")

    @field_validator("bench_api_token")
    @classmethod
    def _strip_bench_api_token(cls, value: str) -> str:
        # bench.py strips the client-supplied credential before comparing; a
        # trailing/leading space left in the configured value would otherwise
        # fail closed in a way that is very confusing to debug (the operator
        # sees a correct-looking token that silently never matches).
        return value.strip()

    auth_jwt_secret: str = Field(default="", validation_alias="AUTH_JWT_SECRET")
    auth_token_ttl_hours: int = Field(default=720, validation_alias="AUTH_TOKEN_TTL_HOURS")
    guest_session_ttl_days: int = Field(default=365, validation_alias="GUEST_SESSION_TTL_DAYS")
    legal_effective_at: str = Field(default="", validation_alias="LEGAL_EFFECTIVE_AT")

    httpx_max_connections: int = Field(default=200, validation_alias="HTTPX_MAX_CONNECTIONS")
    httpx_max_keepalive: int = Field(default=100, validation_alias="HTTPX_MAX_KEEPALIVE")

    redis_url: str | None = Field(default=None, validation_alias="REDIS_URL")

    openrouter_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias="OPENROUTER_BASE_URL",
    )
    openrouter_http_referer: str = Field(default="", validation_alias="OPENROUTER_HTTP_REFERER")
    openrouter_x_title: str = Field(default="Meno-Web", validation_alias="OPENROUTER_X_TITLE")
    openrouter_featured_models: str = Field(default="", validation_alias="OPENROUTER_FEATURED_MODELS")
    openrouter_discover_all_free: bool = Field(default=True, validation_alias="OPENROUTER_DISCOVER_ALL_FREE")
    openrouter_discovery_timeout_seconds: float = Field(
        default=10.0, validation_alias="OPENROUTER_DISCOVERY_TIMEOUT_SECONDS"
    )
    openrouter_generation_timeout_seconds: float = Field(
        default=120.0, validation_alias="OPENROUTER_GENERATION_TIMEOUT_SECONDS"
    )
    openrouter_generation_concurrency: int = Field(default=8, validation_alias="OPENROUTER_GENERATION_CONCURRENCY")
    openrouter_unreachable_backoff_seconds: int = Field(
        default=60, validation_alias="OPENROUTER_UNREACHABLE_BACKOFF_SECONDS"
    )
    openrouter_unreachable_backoff_max_seconds: int = Field(
        default=3600, validation_alias="OPENROUTER_UNREACHABLE_BACKOFF_MAX_SECONDS"
    )
    rag_rewrite_rerank_model: str | None = Field(default=None, validation_alias="RAG_REWRITE_RERANK_MODEL")

    graph_dir_override: Path | None = Field(default=None, validation_alias="RAGU_GRAPH_DIR")
    qdrant_url: str = Field(default="http://127.0.0.1:6333", validation_alias="QDRANT_URL")
    embedder_model: str = Field(default="BAAI/bge-m3", validation_alias="EMBEDDER_MODEL")
    embedder_url: str = Field(default="http://127.0.0.1:8001/v1", validation_alias="EMBEDDER_URL")
    embedder_api_key: str = Field(default="EMPTY", validation_alias="EMBEDDER_API_KEY")
    engine_reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3", validation_alias="ENGINE_RERANKER_MODEL")
    engine_reranker_url: str = Field(default="http://127.0.0.1:8002/v1", validation_alias="ENGINE_RERANKER_URL")
    engine_reranker_api_key: str = Field(default="EMPTY", validation_alias="ENGINE_RERANKER_API_KEY")
    # The graph channel of the search (entities, relations and the chunks they come from). False: the chunk channel
    # only, everything else unchanged, to measure what the graph adds (RAGU with and without it against Menon 1.1).
    graph_channel: bool = Field(default=True, validation_alias="GRAPH_CHANNEL")
    graph_top_k: int = Field(default=20, gt=0, validation_alias="GRAPH_TOP_K")
    engine_rerank_top_k: int = Field(default=30, gt=0, validation_alias="ENGINE_RERANK_TOP_K")
    graph_timeout_seconds: float = Field(default=120.0, gt=0, validation_alias="GRAPH_TIMEOUT_SECONDS")
    graph_related_candidates: int = Field(default=200, ge=0, validation_alias="GRAPH_RELATED_CANDIDATES")
    graph_hub_min_edges: int = Field(default=0, ge=0, validation_alias="GRAPH_HUB_MIN_EDGES")
    # The fusion of the dense and BM25 lists in every hybrid vector search (entities, relations, chunks): "rrfw" is
    # RRF with every rank tie broken in favour of the dense list (BM25 weight 1 - 1e-4); "rrf" is Qdrant's default
    # RRF, whose ties come back in arbitrary order, so a repeated query got another LLM-rerank pool for 35% of 324
    # gold questions (rrfw: 1.5%) with the same gold pages found (replay of 18.11, docs/root-fixes-2026-11-18);
    # "rrf60" RRF with k = 60, "dbsf" distribution-based score fusion (graph_utils.hybrid_query).
    hybrid_fusion: Literal["rrf", "rrfw", "rrf60", "dbsf"] = Field(default="rrfw", validation_alias="HYBRID_FUSION")
    # How the QA prompt shows its context. "sources": each document as a source (title, date, annotation,
    # fragments) and each graph element as a note with the sources it rests on, with no numbers, element kinds or
    # types to repeat; "legacy": numbered DOCUMENT sections and «ЭЛЕМЕНТЫ ГРАФА ЗНАНИЙ» with ontology types, which
    # the model echoed to users («в документе 12», «согласно графу знаний»): 10.5% of 1271 paired answers against
    # 0.9% with "sources", the judge's vital recall and contradictions unchanged (docs/root-fixes-2026-11-18).
    context_style: Literal["legacy", "sources"] = Field(default="sources", validation_alias="CONTEXT_STYLE")
    graph_source_documents: int = Field(default=5, gt=0, validation_alias="GRAPH_SOURCE_DOCUMENTS")
    # Graph elements (entities, relations) in the answer context, on top of MAX_CONTEXT_CHUNKS document
    # chunks: before, both kinds shared those slots and elements pushed documents out. 0 = no graph elements.
    graph_max_elements: int = Field(default=3, ge=0, validation_alias="GRAPH_MAX_ELEMENTS")
    # A graph element enters the context only when one of the chunks it was extracted from was retrieved for the
    # question (its source is cited next to it; the slot goes to the next element with evidence). False: the
    # earlier behaviour, where 268 of 989 graph blocks of the core set reached the prompt with no source (v6k audit).
    graph_element_evidence: bool = Field(default=True, validation_alias="GRAPH_ELEMENT_EVIDENCE")
    # Relevance floors of the context: a chunk / a graph element enters it only when the LLM reranker scores it at
    # least this (its expected label / 2: 0.5 = partly relevant, 1 = relevant). 0 = any score above zero, which let
    # 12 chunks and 3 elements of any relevance in (context precision 0.27-0.35 against Menon 1.1's 0.715).
    context_min_rerank_score: float = Field(default=0.0, ge=0, le=1, validation_alias="CONTEXT_MIN_RERANK_SCORE")
    # The LLM reranker (Menon 1.0's stand: the model labels every candidate 0/1/2). Off: the engine's cross-encoder
    # score is the relevance, as in Menon 1.1, and the floors above apply to it.
    llm_rerank: bool = Field(default=True, validation_alias="LLM_RERANK")
    # Explicit vLLM choice protocol: legacy keeps guided_choice; structured uses structured_outputs.choice.
    # Verify support on every possible endpoint before enabling structured; never infer a server version.
    # Other providers retain their existing request format. This setting changes the benchmark fingerprint.
    rerank_guidance: Literal["legacy", "structured"] = Field(default="legacy", validation_alias="RERANK_GUIDANCE")
    # The order of the LLM reranker's prompt sections (stand/rerank.py build_prompt). "legacy": the abbreviation
    # dictionary, the document, the history, the question, the instruction, as always. "question_first": the same
    # sections, the history, question and instruction first, so the part all candidates of a turn share is computed
    # once by vLLM's prefix cache (the first candidate is scored alone to fill it): 701 -> 410 new prompt tokens per
    # call on 2,040 real prompts (speed audit of 19.11, П1). It changes the model's input: compare the labels against
    # the "legacy" order twice (replays R1/R2) before turning it on.
    rerank_prompt_order: Literal["legacy", "question_first"] = Field(
        default="legacy", validation_alias="RERANK_PROMPT_ORDER"
    )
    rerank_selection: Literal["full", "adaptive_v1"] = Field(default="full", validation_alias="RERANK_SELECTION")
    rerank_question_source: Literal["resolved", "original_resolved"] = Field(
        default="resolved", validation_alias="RERANK_QUESTION_SOURCE"
    )
    graph_min_rerank_score: float = Field(default=0.0, ge=0, le=1, validation_alias="GRAPH_MIN_RERANK_SCORE")
    # Links shown per document: a summary of several pages carries up to dozens of URLs under one title.
    source_urls_per_document: int = Field(default=1, ge=1, validation_alias="SOURCE_URLS_PER_DOCUMENT")
    # Sources after the answer, as in Menon 1.1: the context pieces the answer's sentences rest on (the engine
    # reranker scores sentence x piece; a piece counts from the threshold on), one row per page, best first. Needs
    # ENGINE_RERANKER_MODEL and ENGINE_RERANKER_URL; without them the sources are the context documents.
    # Candidates one page may take in each query's rerank pool (0 = no limit): a page split into many documents (a
    # teacher's record: over a hundred parts under one link) otherwise fills the pool and no other page is reranked.
    rerank_candidates_per_page: int = Field(default=6, ge=0, validation_alias="RERANK_CANDIDATES_PER_PAGE")
    source_attribution: bool = Field(default=True, validation_alias="SOURCE_ATTRIBUTION")
    stream_source_attribution: bool = Field(default=False, validation_alias="STREAM_SOURCE_ATTRIBUTION")
    # The kind of every turn, as in Menon 1.1 (stand/routing.py): general questions may use general knowledge,
    # small talk and turns about the dialogue skip the search. Off: every turn is searched and answered from documents.
    turn_routing: bool = Field(default=True, validation_alias="TURN_ROUTING")
    # Menon 1.1's dialogue memory: the recent turns whole within HISTORY_BUDGET_TOKENS, older ones summarized in
    # SUMMARY_BUDGET_TOKENS, and one analysis call for the route and a question that stands without the history.
    # false: the earlier nine-word crop of each answer (MAX_HISTORY_ANSWER_WORDS) and the route-only call.
    dialogue_memory: bool = Field(default=True, validation_alias="DIALOGUE_MEMORY")
    history_budget_tokens: int = Field(default=5000, ge=200, validation_alias="HISTORY_BUDGET_TOKENS")
    summary_budget_tokens: int = Field(default=800, ge=100, validation_alias="SUMMARY_BUDGET_TOKENS")
    # Source authority: relevant candidates are ordered by their relevance times quality_score ** this weight (in logs,
    # RaguRagPipeline._priority; quality on the KB's scale, meno_rag.stand.quality), the sources of the answer are ordered
    # by their support times the same prior (attribution.attribute), and the answer rules say official
    # documents come before posts. Weight 0: the score alone. Until 17.11 the order took the log-odds of the score, as
    # prod Menon 1.1 does (V2_SOURCE_PRIOR_WEIGHT=2); with the stand's saturated scores that let .002 of retrieval noise
    # outweigh the source. 17.11, the 322 gold questions of the 558 on stand v5k (full chunk collection), one LLM rerank
    # replayed per variant: log-odds at 1 (live) kept the gold page for 251, with posts 19.8% and NSU news 10.0% of the
    # context chunks; this order at 1 with the KB's quality scale 253, posts 14.5%, news 4.9% (at 1.5: 253, 13.1%, 4.2%).
    source_prior_weight: float = Field(default=1.0, ge=0, validation_alias="SOURCE_PRIOR_WEIGHT")
    source_authority: bool = Field(default=True, validation_alias="SOURCE_AUTHORITY")
    qa_evidence_policy: Literal["legacy", "document_first"] = Field(
        default="legacy", validation_alias="QA_EVIDENCE_POLICY"
    )
    source_attribution_threshold: float = Field(default=0.5, ge=0, le=1, validation_alias="SOURCE_ATTRIBUTION_THRESHOLD")
    max_sources: int = Field(default=5, ge=1, validation_alias="MAX_SOURCES")

    @property
    def graph_dir(self) -> Path:
        return self.graph_dir_override or self.stand_resources_dir / "knowledge" / "ragu_graph"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=True,
        populate_by_name=True,
    )

    @property
    def corpus_path(self) -> Path:
        return self.stand_resources_dir / "chunked_texts_about_nsu_with_metadata_and_scores.jsonl"

    @property
    def chunk_mapping_path(self) -> Path:
        return self.stand_resources_dir / "chunk_mapping_to_texts.json"

    @property
    def abbreviations_path(self) -> Path:
        return self.stand_resources_dir / "knowledge" / "abbreviations.json"

    @property
    def faiss_index_path(self) -> Path:
        return self.stand_resources_dir / "knowledge" / "faiss_frida.index"

    @property
    def bm25_index_dir(self) -> Path:
        return self.stand_resources_dir / "knowledge" / "bm25"

    @property
    def fewshots_path(self) -> Path:
        if self.fewshots_path_override is not None:
            return self.fewshots_path_override
        # Packaged data file, resolved relative to this module's directory so
        # it is found regardless of the process working directory and ships in
        # the wheel alongside the code.
        return Path(__file__).resolve().parent / "stand" / "fewshots_qa.json"

    @property
    def vllm_endpoint_list(self) -> list[str]:
        return [endpoint.strip().rstrip("/") for endpoint in self.vllm_endpoints.split(",") if endpoint.strip()]

    @property
    def vllm_fallback_endpoint_list(self) -> list[str]:
        return [endpoint.strip().rstrip("/") for endpoint in self.vllm_fallback_endpoints.split(",") if endpoint.strip()]

    @property
    def openrouter_featured_models_list(self) -> list[str]:
        return [m.strip() for m in self.openrouter_featured_models.split(",") if m.strip()]

    @property
    def openrouter_enabled(self) -> bool:
        return bool(self.openrouter_api_key.strip())

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.strip().lower().startswith("sqlite")

    @property
    def sqlite_path(self) -> Path | None:
        if not self.is_sqlite:
            return None
        _, _, path = self.database_url.partition(":///")
        if not path or path == ":memory:":
            return None
        return Path(path)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.auth_jwt_secret.strip())

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"production", "prod"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def parse_cors_origins(raw: str) -> list[str]:
    """Comma-separated CORS origins → list; empty → ["*"] (permissive default). Prod sets
    CORS_ALLOW_ORIGINS to the real origin(s) to lock the API's browser callers down."""
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]
