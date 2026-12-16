"""Turn-level Gemma policy with an actual FastAPI request, registry and mock vLLM."""

import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from meno_rag.api.main import app
from meno_rag.llm.client import VLLMClient, exact_model_request
from meno_rag.llm.registry import VLLMRegistry
from tests.test_meno_stream_contract import _Pipeline

PRIMARY = "gemma-4-26B-A4B-it"
RESERVE = "gemma-4-12B-it"
RELAY = "http://relay"
LOCAL = "http://local"


class Stand(_Pipeline):
    primary = PRIMARY
    reserve = RESERVE
    failure = None

    def __init__(self):
        self.probes = []
        self.calls = []

    def handler(self, request):
        if request.method == "GET":
            self.probes.append(request.url.host)
            model = self.primary if request.url.host == "relay" else self.reserve
            if model is None:
                return httpx.Response(503)
            return httpx.Response(200, json={"data": [{"id": model}]})
        self.calls.append(
            (request.url.host, json.loads(request.content)["model"], request.headers.get("X-Meno-Exact-Model"))
        )
        if self.failure and request.url.host == "relay":
            return httpx.Response(self.failure)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    async def stage(self, rt):
        return await self.llm.chat_completion_text(
            model=rt.model_id, base_url=rt.base_url, messages=[{"role": "user", "content": "test"}]
        )

    async def prepare(self, **kwargs):
        rt = kwargs["runtime"]
        assert rt.core is rt.generation
        await self.stage(rt.core)
        await self.stage(rt.core)
        return await super().prepare(**kwargs)

    async def stream_text(self, *, runtime, on_answer_model=None, **kwargs):
        yield await self.stage(runtime.generation)
        if on_answer_model:
            on_answer_model(runtime.generation.model_id)

    async def generate_text(self, *, runtime, **kwargs):
        return await self.stage(runtime.generation)


@contextmanager
def client():
    stand = Stand()
    with TestClient(app) as test:
        settings = app.state.settings
        settings.default_model = PRIMARY
        settings.chat_reserve_model = RESERVE
        settings.bench_api_token = "test-benchmark"
        http = httpx.AsyncClient(transport=httpx.MockTransport(stand.handler))
        try:
            registry = VLLMRegistry([RELAY], http_client=http, fallback_endpoints=[LOCAL], preferred_model=PRIMARY)
            app.state.vllm_registry = registry
            app.state.openrouter_registry = None
            app.state.pipeline = stand
            stand.llm = VLLMClient(
                http_client=http,
                fallback_resolver=registry.fallback_endpoints_for,
                on_unavailable=registry.mark_unavailable,
            )
            yield test, stand
        finally:
            test.portal.call(http.aclose)


def send(test, model=PRIMARY, *, stream=False, headers=None, arena=False):
    return test.post(
        "/v1/chat/completions",
        headers={"X-Meno-Request-Id": "test-relay", **(headers or {})},
        json={"model": model, "arena": arena, "stream": stream, "messages": [{"role": "user", "content": "test"}]},
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("down,host", [(RESERVE, "relay"), (None, "local")])
def test_switch_only_between_turns_and_recover_immediately(stream, down, host):
    with client() as (test, stand):
        for advertised, requested, selected, target in [
            (PRIMARY, None, PRIMARY, "relay"),
            (down, PRIMARY, RESERVE, host),
            (PRIMARY, RESERVE, PRIMARY, "relay"),
        ]:
            stand.calls.clear()
            stand.primary = advertised
            response = send(test, requested, stream=stream)
            assert response.status_code == 200
            assert selected in response.text
            assert stand.calls == [(target, selected, "1")] * 3
            assert not exact_model_request.get()
        assert stand.probes == ["relay", "relay", "local", "relay"]


@pytest.mark.parametrize(
    "headers,arena",
    [
        ({"X-Meno-Answer-Model": "1"}, False),
        ({"Authorization": "Bearer test-benchmark"}, False),
        ({}, True),
    ],
)
def test_preserve_explicit_arena_and_benchmark_ids(headers, arena):
    with client() as (test, stand):
        response = send(test, RESERVE, headers=headers, stream=True, arena=arena)
        assert response.status_code == 200
        assert stand.calls == [("local", RESERVE, "1")] * 3
        if "X-Meno-Answer-Model" in headers:
            assert "event: answer_model" in response.text


@pytest.mark.parametrize("other", [None, "different"])
def test_never_substitute_an_unknown_model_or_route_from_a_completely_stale_catalogue(other):
    with client() as (test, stand):
        assert send(test).status_code == 200
        stand.calls.clear()
        stand.primary = stand.reserve = other
        assert send(test).status_code == 503
        assert not stand.calls


@pytest.mark.parametrize("status,expected", [(500, RESERVE), (400, PRIMARY)])
def test_inference_failure_with_healthy_catalogue_only_affects_next_turn(status, expected):
    with client() as (test, stand):
        stand.failure = status
        assert send(test).status_code >= 400
        assert stand.calls == [("relay", PRIMARY, "1")]
        stand.failure = None
        stand.calls.clear()
        assert send(test).status_code == 200
        assert stand.calls == [("local" if expected == RESERVE else "relay", expected, "1")] * 3
        app.state.vllm_registry._retry_primary_at = 0
        stand.calls.clear()
        assert send(test).status_code == 200
        assert stand.calls == [("relay", PRIMARY, "1")] * 3
