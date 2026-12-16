from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import structlog

from meno_rag.api import metrics
from meno_rag.llm.client import endpoint_api_key

logger = structlog.get_logger(__name__)

ModelRecord = dict[str, Any]


class VLLMRegistry:
    def __init__(
        self,
        endpoints: list[str],
        *,
        http_client: httpx.AsyncClient,
        timeout: float = 5.0,
        cache_ttl: float = 300.0,
        api_key: str = "EMPTY",
        endpoint_api_keys: dict[str, str] | None = None,
        fallback_endpoints: list[str] | None = None,
        preferred_model: str | None = None,
    ) -> None:
        self._endpoints = [endpoint.rstrip("/").removesuffix("/v1") for endpoint in endpoints]
        # Standby endpoints are ordered separately: they must never join the
        # primary endpoints' existing round-robin selection.
        self._fallback_endpoints = list(dict.fromkeys(
            endpoint.rstrip("/").removesuffix("/v1") for endpoint in (fallback_endpoints or [])
            if endpoint and endpoint.rstrip("/").removesuffix("/v1") not in self._endpoints
        ))
        self._preferred_model = preferred_model
        self._retry_primary_at = 0.0
        self._api_key = api_key
        self._endpoint_api_keys = endpoint_api_keys or {}
        self._http = http_client
        self._timeout = timeout
        self._cache_ttl = cache_ttl
        self._cache: list[ModelRecord] = []
        self._fallback_cache: list[ModelRecord] = []
        # Time-based cache validity (monotonic). Using a deadline rather than
        # `bool(self._cache)` lets an endpoint that legitimately serves zero
        # models still be cached, and lets the stale-serving path below bound
        # how often dead endpoints are re-probed.
        self._cache_valid_until = 0.0
        # On discovery failure, retry sooner than the success TTL so recovery
        # is detected quickly without hammering dead endpoints every request.
        self._failure_retry = min(cache_ttl, 10.0)
        self._discovery_lock = asyncio.Lock()
        self.last_discovery_ok = False
        # Round-robin cursor per model_id, so a model served by several
        # endpoints spreads load instead of pinning every request to the first.
        self._rr_cursor: dict[str, int] = {}

    async def discover(self, *, chat_turn: bool = False) -> list[ModelRecord]:
        models: list[ModelRecord] = []
        fallback_models: list[ModelRecord] = []
        success_count = 0
        failure_count = 0
        endpoints = self._endpoints + self._fallback_endpoints
        for base_url in endpoints:
            # Don't put the reserve's discovery latency on the fast path. The
            # normal catalogue refresh still probes every endpoint.
            if (chat_turn and time.monotonic() >= self._retry_primary_at
                    and base_url in self._fallback_endpoints
                    and any(m["id"] == self._preferred_model for m in models)):
                fallback_models.extend(m for m in self._fallback_cache if m["endpoint"] == base_url)
                continue
            url = f"{base_url}/v1/models"
            try:
                key = endpoint_api_key(base_url, self._api_key, self._endpoint_api_keys)
                response = await self._http.get(
                    url, timeout=self._timeout, headers={"Authorization": f"Bearer {key}"} if key else {}
                )
                response.raise_for_status()
                body = response.json()
                discovered = []
                for model in body.get("data", []):
                    discovered.append(
                        {
                            "id": model.get("id", "unknown"),
                            "object": "model",
                            "created": model.get("created", int(time.time())),
                            "owned_by": model.get("owned_by", "vllm"),
                            "endpoint": base_url,
                            "context_length": model.get("max_model_len") or model.get("context_length"),
                        }
                    )
                if base_url in self._fallback_endpoints:
                    fallback_models.extend(discovered)
                else:
                    models.extend(discovered)
                success_count += 1
                logger.info("vllm_models_discovered", endpoint=base_url, count=len(body.get("data", [])))
            except Exception as exc:
                failure_count += 1
                if base_url in self._fallback_endpoints:
                    # A temporary discovery failure must not erase a reserve
                    # whose exact model IDs were already observed. Inference
                    # still sends the original ID and can fail normally.
                    fallback_models.extend(model for model in self._fallback_cache if model["endpoint"] == base_url)
                logger.warning("vllm_model_discovery_failed", endpoint=base_url, error=str(exc))

        # Fail-open: a total discovery failure must not blank the last good
        # model list. Without this, one transient `/v1/models` blip (a vLLM
        # restart, a 5s timeout under load) wipes the registry and every user
        # gets `core_model_unavailable` until the next successful probe.
        if success_count == 0 and endpoints:
            self.last_discovery_ok = False
            if self._cache:
                # Have a last-good list — serve it stale and bound how often
                # dead endpoints are re-probed (retry after failure_retry, not
                # on every request).
                self._cache_valid_until = time.monotonic() + self._failure_retry
                logger.warning("vllm_discovery_failed_serving_cache", cached_count=len(self._cache))
                metrics.record_discovery(registry="vllm", outcome="stale")
            else:
                # Cold start, nothing to serve: do NOT cache the empty result,
                # so the next call re-probes and we recover the instant vLLM
                # comes up.
                self._cache_valid_until = 0.0
                metrics.record_discovery(registry="vllm", outcome="failed")
            return self._cache

        self._fallback_cache = fallback_models
        # The same standby model must not appear as a duplicate public model
        # while a primary advertises it. A cold start during primary failure
        # can still list and resolve the exact model ID from the standby.
        seen_ids = {model["id"] for model in models}
        # A relay may return 200 with just the reserve while the primary is down.
        missing_preferred = self._preferred_model is not None and self._preferred_model not in seen_ids
        for model in fallback_models:
            if model["id"] not in seen_ids:
                models.append(model)
                seen_ids.add(model["id"])
        self._cache = models
        standby_only = any(model["endpoint"] in self._fallback_endpoints for model in models)
        retry = missing_preferred or (self._fallback_endpoints and (failure_count or standby_only))
        ttl = self._failure_retry if retry else self._cache_ttl
        self._cache_valid_until = time.monotonic() + ttl
        self.last_discovery_ok = True
        metrics.record_discovery(registry="vllm", outcome="ok")
        return models

    async def list_models(self) -> list[ModelRecord]:
        if time.monotonic() <= self._cache_valid_until:
            return self._cache
        # Single-flight: coalesce concurrent cache-miss refreshes so a burst of
        # requests after TTL expiry triggers one discovery, not one per request.
        async with self._discovery_lock:
            if time.monotonic() <= self._cache_valid_until:
                return self._cache
            return await self.discover()

    async def refresh(self) -> list[ModelRecord]:
        async with self._discovery_lock:
            return await self.discover()

    def mark_unavailable(self, model: str) -> None:
        """A healthy /models can mask a failed inference server. Affect future turns only."""
        if model == self._preferred_model:
            self._retry_primary_at = time.monotonic() + self._failure_retry

    async def chat_model(self, reserve: str) -> str | None:
        """Refresh once per turn, coalescing overlapping requests under the discovery lock."""
        previous = self._cache
        async with self._discovery_lock:
            if self._cache is previous:
                await self.discover(chat_turn=True)
            if not self.last_discovery_ok:
                return None
            ids = {m["id"] for m in self._cache}
            if self._preferred_model in ids and (time.monotonic() >= self._retry_primary_at or reserve not in ids):
                return self._preferred_model
            return reserve if reserve in ids else None

    async def resolve_model(
        self, requested_model: str | None, configured_default: str | None = None
    ) -> tuple[str, str | None]:
        models = await self.list_models()
        available = [model["id"] for model in models]
        normalized = requested_model.strip() if isinstance(requested_model, str) and requested_model.strip() else None
        fallback = (
            configured_default.strip() if isinstance(configured_default, str) and configured_default.strip() else None
        )

        if not available:
            model_id = normalized or fallback or "menon-1"
            return model_id, None

        if self._fallback_endpoints and normalized is None and fallback is not None and fallback not in available:
            raise ValueError(f"Configured model '{fallback}' is not available; refusing to substitute another standby model.")

        if fallback is None or fallback not in available:
            fallback = available[0]

        model_id = normalized or fallback
        if model_id not in available:
            raise ValueError(f"Model '{model_id}' is not available. Available models: {available}")
        endpoint = self.lookup_endpoint(model_id)
        return model_id, f"{endpoint}/v1" if endpoint else None

    def lookup_endpoint(self, model_id: str) -> str | None:
        endpoints = [model["endpoint"] for model in self._cache
                     if model["id"] == model_id and model.get("endpoint") in self._endpoints]
        if not endpoints:
            standby = self.fallback_endpoints_for(model_id)
            return standby[0].removesuffix("/v1") if standby else None
        if len(endpoints) == 1:
            return endpoints[0]
        # Multiple endpoints serve this model — round-robin across them. The
        # cursor is per-request granularity (resolve happens once per chat), so
        # consecutive requests for the same model land on different endpoints.
        cursor = self._rr_cursor.get(model_id, 0)
        self._rr_cursor[model_id] = cursor + 1
        return endpoints[cursor % len(endpoints)]

    def fallback_endpoints_for(self, model_id: str) -> list[str]:
        """Known standby URLs for this exact ID, in declaration order; no IO."""
        known = {model["endpoint"] for model in self._fallback_cache if model["id"] == model_id}
        return [f"{endpoint}/v1" for endpoint in self._fallback_endpoints if endpoint in known]
