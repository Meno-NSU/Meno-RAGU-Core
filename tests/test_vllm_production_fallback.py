"""Primary/standby routing with the real registry, client and an in-memory HTTP transport."""

import json

import httpx
import pytest

from meno_rag.llm.client import VLLMClient, exact_model_request
from meno_rag.llm.registry import VLLMRegistry

PRIMARY = "https://primary.test/v1"
STANDBY = "https://standby.test/v1"
MODEL = "gemma-4-12B-it"
KEYS = {PRIMARY: "test-primary", STANDBY: "test-standby"}
MESSAGES = [{"role": "user", "content": "Проверка"}]


def models(*ids: str) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"id": model_id} for model_id in ids]})


@pytest.mark.asyncio
async def test_discovery_round_robins_only_among_healthy_primaries():
    second_primary = "https://other-primary.test/v1"
    discovery = []

    def handler(request: httpx.Request) -> httpx.Response:
        discovery.append(str(request.url))
        return models(MODEL)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        registry = VLLMRegistry([PRIMARY, second_primary], http_client=http, fallback_endpoints=[STANDBY])
        picks = [await registry.resolve_model(MODEL) for _ in range(4)]
        assert picks == [(MODEL, PRIMARY), (MODEL, second_primary)] * 2
        assert registry.fallback_endpoints_for(MODEL) == [STANDBY]
    assert discovery == [endpoint + "/models" for endpoint in (PRIMARY, second_primary, STANDBY)]


@pytest.mark.asyncio
async def test_cold_start_can_only_resolve_the_exact_model_on_standby():
    other = MODEL + "-assistant"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary.test":
            return httpx.Response(503)
        return models(other)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        registry = VLLMRegistry([PRIMARY], http_client=http, fallback_endpoints=[STANDBY])
        assert await registry.resolve_model(other) == (other, STANDBY)
        assert registry.fallback_endpoints_for(MODEL) == []
        with pytest.raises(ValueError, match="not available"):
            await registry.resolve_model(MODEL)
        with pytest.raises(ValueError, match="not available"):
            await registry.resolve_model(None, configured_default=MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
async def test_503_uses_the_standby_key_and_preserves_the_original_payload(stream):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return models(MODEL)
        if request.url.host == "primary.test":
            return httpx.Response(503)
        if stream:
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        registry = VLLMRegistry([PRIMARY], http_client=http, fallback_endpoints=[STANDBY], endpoint_api_keys=KEYS)
        selected, endpoint = await registry.resolve_model(MODEL)
        assert (selected, endpoint) == (MODEL, PRIMARY)
        client = VLLMClient(http_client=http, endpoint_api_keys=KEYS, fallback_resolver=registry.fallback_endpoints_for)
        kwargs = {"base_url": endpoint, "model": selected, "messages": MESSAGES, "seed": 42}
        if stream:
            assert [token async for token in client.stream_chat_completion(**kwargs)] == ["ok"]
        else:
            assert await client.chat_completion_text(**kwargs) == "ok"

    assert [(str(r.url), r.headers["Authorization"]) for r in requests] == [
        (PRIMARY + "/models", "Bearer test-primary"),
        (STANDBY + "/models", "Bearer test-standby"),
        (PRIMARY + "/chat/completions", "Bearer test-primary"),
        (STANDBY + "/chat/completions", "Bearer test-standby"),
    ]
    assert requests[2].content == requests[3].content
    assert json.loads(requests[3].content) == {"messages": MESSAGES, "model": MODEL, "stream": stream, "seed": 42}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 422, 429])
@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
async def test_client_errors_are_returned_without_contacting_the_available_standby(status, stream):
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return models(MODEL)
        posts.append(str(request.url))
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        registry = VLLMRegistry([PRIMARY], http_client=http, fallback_endpoints=[STANDBY])
        model, endpoint = await registry.resolve_model(MODEL)
        assert registry.fallback_endpoints_for(model) == [STANDBY]
        client = VLLMClient(http_client=http, fallback_resolver=registry.fallback_endpoints_for)
        kwargs = {"base_url": endpoint, "model": model, "messages": MESSAGES}
        with pytest.raises(httpx.HTTPStatusError) as error:
            if stream:
                await anext(client.stream_chat_completion(**kwargs))
            else:
                await client.chat_completion(**kwargs)

    assert posts == [PRIMARY + "/chat/completions"]
    assert error.value.response.status_code == status


@pytest.mark.asyncio
async def test_stream_failure_after_visible_token_never_replays_the_answer_on_standby():
    posts = []

    class BrokenResponse(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            raise httpx.ReadError("upstream disconnected")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return models(MODEL)
        posts.append(str(request.url))
        return httpx.Response(200, stream=BrokenResponse())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        registry = VLLMRegistry([PRIMARY], http_client=http, fallback_endpoints=[STANDBY])
        model, endpoint = await registry.resolve_model(MODEL)
        assert registry.fallback_endpoints_for(model) == [STANDBY]
        client = VLLMClient(http_client=http, fallback_resolver=registry.fallback_endpoints_for)
        tokens = client.stream_chat_completion(base_url=endpoint, model=model, messages=MESSAGES)
        assert await anext(tokens) == "first"
        with pytest.raises(httpx.ReadError, match="upstream disconnected"):
            await anext(tokens)

    assert posts == [PRIMARY + "/chat/completions"]


@pytest.mark.asyncio
async def test_arena_identity_comes_from_the_response_and_requests_exact_routing():
    requested = "gemma-4-26B-A4B-it"
    confirmed = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Meno-Exact-Model"] == "1"
        assert json.loads(request.content)["model"] == requested
        event = {"model": MODEL, "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n")

    marker = exact_model_request.set(True)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = VLLMClient(http_client=http)
            tokens = client.stream_chat_completion(
                base_url=PRIMARY, model=requested, messages=MESSAGES, on_answer_model=confirmed.append,
            )
            assert [token async for token in tokens] == ["ok"]
    finally:
        exact_model_request.reset(marker)
    assert confirmed == [MODEL]
