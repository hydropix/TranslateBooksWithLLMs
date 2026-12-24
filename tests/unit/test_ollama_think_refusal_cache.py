"""A model that refuses the "think" parameter is tested once, not once per client."""

import asyncio
import json

import httpx
import pytest

from src.core.llm.providers.ollama import OllamaProvider
from src.core.llm.thinking import cache as thinking_cache
from src.core.llm.thinking.cache import ThinkingCache


def _refusing_server(requests, thinks=False):
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "does not support thinking"})
        message = {"content": "4", "thinking": "hmm" if thinks else ""}
        return httpx.Response(200, json={"message": message, "done": True})
    return httpx.MockTransport(handler)


@pytest.mark.parametrize("thinks,expected", [(False, "standard"), (True, "uncontrollable")])
def test_refused_think_parameter_is_remembered(tmp_path, monkeypatch, thinks, expected):
    monkeypatch.setattr(thinking_cache, "_global_cache", ThinkingCache(tmp_path / "c.json"))
    requests = []

    async def new_client():
        provider = OllamaProvider(api_endpoint="http://ollama.test/api/chat",
                                  model="some-unlisted-model")
        client = httpx.AsyncClient(transport=_refusing_server(requests, thinks))

        async def get_client():
            return client
        provider._get_client = get_client
        await provider._ensure_thinking_behavior()
        await client.aclose()
        return provider

    async def scenario():
        return [await new_client() for _ in range(3)]

    providers = asyncio.run(scenario())
    assert len(requests) == 2  # the tests of the first client only
    assert [p._thinking_behavior.value for p in providers] == [expected] * 3
    # A client served by the cache must not send the refused parameter.
    assert [p._supports_think_param for p in providers] == [False] * 3
    reloaded = ThinkingCache(tmp_path / "c.json")
    assert not reloaded.supports_think_param("some-unlisted-model", "http://ollama.test/api/chat")


def test_unknown_model_is_assumed_to_accept_think(tmp_path):
    assert ThinkingCache(tmp_path / "c.json").supports_think_param("other")
