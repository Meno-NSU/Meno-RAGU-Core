from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from contextvars import ContextVar
from typing import Any

import httpx
import structlog

from meno_rag.llm.think_detector import extract_thinking, has_thinking
from meno_rag.logging_config import preview_field

logger = structlog.get_logger(__name__)
exact_model_request: ContextVar[bool] = ContextVar("exact_model_request", default=False)


def completion_text(data: dict[str, Any]) -> str:
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("LLM completion was truncated (finish_reason=length).")
    content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM completion contains no non-empty text content.")
    return content.strip()


def endpoint_api_key(base_url: str, default: str, overrides: dict[str, str]) -> str:
    normalized = base_url.rstrip("/").removesuffix("/v1")
    for endpoint, key in overrides.items():
        if endpoint.rstrip("/").removesuffix("/v1") == normalized:
            return key
    return default


class VLLMClient:
    """OpenAI-compatible vLLM HTTP client. Shares a single httpx.AsyncClient
    across requests via DI to keep TCP/TLS connections warm."""

    def __init__(
        self, *, http_client: httpx.AsyncClient, api_key: str = "EMPTY", endpoint_api_keys: dict[str, str] | None = None,
        fallback_resolver: Callable[[str], list[str]] | None = None,
        on_unavailable: Callable[[str], None] | None = None,
    ) -> None:
        self._http = http_client
        self.api_key = api_key
        self.endpoint_api_keys = endpoint_api_keys or {}
        self._fallback_resolver = fallback_resolver
        self._on_unavailable = on_unavailable
        self._tokenization_unavailable: set[str] = set()

    async def chat_completion(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        stream: bool = False,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if logprobs is not None:
            payload["logprobs"] = logprobs
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        response, endpoint = await self._post_with_fallback(
            base_url=base_url, model=model, payload=payload, timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        _log_vllm_completion(
            model=model, base_url=endpoint, data=data,
            intentional_single_token=payload.get("max_tokens") == 1 and payload.get("logprobs") is True,
        )
        return data

    async def _post_json(
        self, base_url: str, url: str, payload: dict[str, Any], timeout: float | httpx.Timeout,
        *, allow_retries: bool = True,
    ) -> httpx.Response:
        attempts = 1 if payload.get("stream") or not allow_retries else 3
        for attempt in range(attempts):
            try:
                response = await self._http.post(
                    url, headers=self._headers(base_url), json=payload, timeout=timeout,
                )
            except (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError) as exc:
                if attempt == attempts - 1:
                    raise
                logger.warning(
                    "vllm_transport_retry", base_url=base_url, attempt=attempt + 1,
                    error_type=type(exc).__name__,
                )
            else:
                if response.status_code not in {502, 503, 504} or attempt == attempts - 1:
                    return response
                await response.aclose()
                logger.warning(
                    "vllm_gateway_retry", base_url=base_url, attempt=attempt + 1,
                    status_code=response.status_code,
                )
            await asyncio.sleep(0.25 * 2**attempt)
        raise AssertionError("Unreachable retry state")

    def _endpoints(self, base_url: str, model: str) -> list[str]:
        candidates = [base_url]
        if self._fallback_resolver is not None:
            candidates.extend(self._fallback_resolver(model))
        unique: dict[str, str] = {}
        for endpoint in candidates:
            normalized = endpoint.rstrip("/").removesuffix("/v1")
            unique.setdefault(normalized, endpoint)
        return list(unique.values())

    @staticmethod
    def _failover_error(error: httpx.HTTPError) -> bool:
        if isinstance(error, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ProxyError)):
            return True
        return isinstance(error, httpx.HTTPStatusError) and error.response.status_code in {500, 502, 503, 504}

    @staticmethod
    def _failover_log(model: str, endpoint: str, fallback: str, error: httpx.HTTPError) -> None:
        logger.warning(
            "vllm_fallback_attempt", model_id=model, endpoint=endpoint, fallback_endpoint=fallback,
            error_type=type(error).__name__,
            status_code=error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None,
        )

    async def _post_with_fallback(
        self, *, base_url: str, model: str, payload: dict[str, Any], timeout: float, tokenize: bool = False,
    ) -> tuple[httpx.Response, str]:
        endpoints = self._endpoints(base_url, model)
        request_timeout = httpx.Timeout(timeout, connect=min(timeout, 5.0)) if len(endpoints) > 1 else timeout
        for index, endpoint in enumerate(endpoints):
            url = (endpoint.rstrip("/").removesuffix("/v1") + "/tokenize" if tokenize
                   else self._url(endpoint, "chat/completions"))
            try:
                response = await self._post_json(
                    endpoint, url, payload, request_timeout, allow_retries=len(endpoints) == 1,
                )
                if not (tokenize and response.status_code in {404, 405}):
                    response.raise_for_status()
                return response, endpoint
            except httpx.HTTPError as error:
                if index == len(endpoints) - 1 or not self._failover_error(error):
                    if not tokenize and self._on_unavailable and self._failover_error(error):
                        self._on_unavailable(model)
                    raise
                self._failover_log(model, endpoint, endpoints[index + 1], error)
        raise AssertionError("Unreachable fallback state")

    async def tokenize_messages(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, str]],
        chat_template_kwargs: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, int] | None:
        endpoint = base_url.rstrip("/").removesuffix("/v1")
        if endpoint in self._tokenization_unavailable:
            return None
        payload: dict[str, Any] = {
            "model": model, "messages": messages, "add_generation_prompt": True,
        }
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        response, used_endpoint = await self._post_with_fallback(
            base_url=base_url, model=model, payload=payload, timeout=timeout, tokenize=True,
        )
        if response.status_code in {404, 405}:
            self._tokenization_unavailable.add(used_endpoint.rstrip("/").removesuffix("/v1"))
            logger.info("vllm_tokenization_unavailable", base_url=used_endpoint)
            return None
        response.raise_for_status()
        data = response.json()
        count, limit = data.get("count"), data.get("max_model_len")
        if type(count) is not int or count <= 0 or type(limit) is not int or limit <= 0:
            raise ValueError("Служба токенизации не вернула корректное число токенов и размер контекста.")
        return count, limit

    async def chat_completion_text(self, **kwargs: Any) -> str:
        data = await self.chat_completion(stream=False, **kwargs)
        return completion_text(data)

    async def stream_chat_completion(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        timeout: float = 240.0,
        on_answer_model: Callable[[str], None] | None = None,
    ) -> AsyncGenerator[str, None]:
        endpoints = self._endpoints(base_url, model)
        request_timeout = httpx.Timeout(timeout, connect=min(timeout, 5.0)) if len(endpoints) > 1 else timeout
        for index, endpoint in enumerate(endpoints):
            emitted = False
            try:
                generator = self._stream_chat_completion_once(
                    base_url=endpoint, model=model, messages=messages, max_tokens=max_tokens,
                    temperature=temperature, seed=seed, timeout=request_timeout, on_answer_model=on_answer_model,
                )
                async with aclosing(generator):
                    async for token in generator:
                        emitted = True
                        yield token
            except httpx.HTTPError as error:
                if emitted or index == len(endpoints) - 1 or not self._failover_error(error):
                    if self._on_unavailable and self._failover_error(error):
                        self._on_unavailable(model)
                    raise
                self._failover_log(model, endpoint, endpoints[index + 1], error)
            else:
                return

    async def _stream_chat_completion_once(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        timeout: float | httpx.Timeout = 240.0,
        on_answer_model: Callable[[str], None] | None = None,
    ) -> AsyncGenerator[str, None]:
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed

        accumulated: list[str] = []
        reported_models: set[str] = set()
        record_model = reported_models.add if on_answer_model is not None else None
        finish_reason: str | None = None
        async with self._http.stream(
            "POST",
            self._url(base_url, "chat/completions"),
            headers=self._headers(base_url),
            json=payload,
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            buffer = ""
            async for chunk in response.aiter_text():
                buffer += chunk
                while "\n\n" in buffer:
                    event_block, buffer = buffer.split("\n\n", 1)
                    for content, fr in self._parse_sse_content_with_finish(event_block, record_model=record_model):
                        if content:
                            accumulated.append(content)
                            yield content
                        if fr is not None:
                            finish_reason = fr
            if buffer.strip():
                for content, fr in self._parse_sse_content_with_finish(buffer, record_model=record_model):
                    if content:
                        accumulated.append(content)
                        yield content
                    if fr is not None:
                        finish_reason = fr
        if finish_reason is None:
            raise RuntimeError("Поток vLLM завершился без finish_reason.")
        _log_vllm_stream_completion(
            model=model, base_url=base_url, content="".join(accumulated), finish_reason=finish_reason
        )
        if finish_reason == "length":
            raise RuntimeError("Поток vLLM усечён (finish_reason=length).")
        if on_answer_model is not None and len(reported_models) == 1:
            on_answer_model(reported_models.pop())

    def _headers(self, base_url: str = "") -> dict[str, str]:
        key = endpoint_api_key(base_url, self.api_key, self.endpoint_api_keys)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if exact_model_request.get():
            headers["X-Meno-Exact-Model"] = "1"
        return headers

    @staticmethod
    def _url(base_url: str, suffix: str) -> str:
        return f"{base_url.rstrip('/')}/{suffix.lstrip('/')}"

    @staticmethod
    def _parse_sse_content(block: str) -> list[str]:
        return [content for content, _ in VLLMClient._parse_sse_content_with_finish(block)]

    @staticmethod
    def _parse_sse_content_with_finish(
        block: str, *, record_model: Callable[[str], None] | None = None,
    ) -> list[tuple[str, str | None]]:
        results: list[tuple[str, str | None]] = []
        data_lines = []
        for line in block.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            return results
        payload = "\n".join(data_lines)
        if payload == "[DONE]":
            return results
        data = json.loads(payload)
        if data.get("error", {}).get("message"):
            raise RuntimeError(data["error"]["message"])
        choice = data.get("choices", [{}])[0]
        delta = choice.get("delta", {})
        content = delta.get("content")
        reported_model = data.get("model")
        if record_model is not None and content and isinstance(reported_model, str):
            record_model(reported_model)
        finish_reason = choice.get("finish_reason")
        if (isinstance(content, str) and content) or finish_reason is not None:
            results.append((content if isinstance(content, str) else "", finish_reason))
        return results


def _log_vllm_completion(
    *, model: str, base_url: str, data: dict[str, Any], intentional_single_token: bool = False,
) -> None:
    try:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason")
        usage = data.get("usage") or {}
        log = logger.bind(model_provider="vllm", model_id=model, base_url=base_url)
        thinking_text, visible = ("", content)
        if has_thinking(content):
            thinking_text, visible = extract_thinking(content)
            log.info(
                "llm_thinking_detected",
                thinking_chars=len(thinking_text),
                visible_chars=len(visible),
            )
        if not visible.strip():
            log.warning("llm_empty_visible_response", content_chars=len(content))
        # `finish_reason="length"` means the model ran out of max_tokens budget
        # before naturally stopping — answer was cut mid-sentence. Surface as
        # a WARNING so operators see it (and so the user can correlate a UI
        # report of "truncated answer" with logs).
        if finish_reason == "length" and not intentional_single_token:
            log.warning(
                "generation_truncated",
                content_chars=len(visible),
                completion_tokens=usage.get("completion_tokens"),
                hint="raise MAX_OUTPUT_TOKENS if this happens often",
            )
        log.info(
            "vllm_response",
            **preview_field("content_preview", visible, 200),
            content_chars=len(visible),
            finish_reason=finish_reason,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    except Exception:  # pragma: no cover - logging must never raise
        logger.debug("vllm_log_failed", model_id=model, exc_info=True)


def _log_vllm_stream_completion(*, model: str, base_url: str, content: str, finish_reason: str | None) -> None:
    try:
        log = logger.bind(model_provider="vllm", model_id=model, base_url=base_url)
        thinking_text, visible = ("", content)
        if has_thinking(content):
            thinking_text, visible = extract_thinking(content)
            log.info(
                "llm_thinking_detected",
                thinking_chars=len(thinking_text),
                visible_chars=len(visible),
            )
        if not visible.strip():
            log.warning("llm_empty_visible_response", content_chars=len(content))
        if finish_reason == "length":
            log.warning(
                "generation_truncated",
                content_chars=len(visible),
                hint="raise MAX_OUTPUT_TOKENS if this happens often",
            )
        log.info(
            "vllm_stream_response",
            **preview_field("content_preview", visible, 200),
            content_chars=len(visible),
            finish_reason=finish_reason,
        )
    except Exception:  # pragma: no cover
        logger.debug("vllm_stream_log_failed", model_id=model, exc_info=True)
