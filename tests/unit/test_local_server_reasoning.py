"""Reasoning on self-hosted OpenAI-compatible servers, and reasoning-only answers.

LM Studio ignores ``enable_thinking``: only ``reasoning_effort`` stops Gemma 4
from thinking until the context is full and answering with an empty text.
"""

import json

import httpx
import pytest

from src import config
from src.core.llm import create_llm_provider
from src.core.llm.base import LLMResponse, empty_answer_cause
from src.core.llm.policy import RetryPolicy
from src.core.request_core import ChunkStatus, request_chunk

LM_STUDIO = "http://localhost:1234/v1/chat/completions"
ANSWER = {"choices": [{"message": {"content": "Bonjour"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


@pytest.fixture(autouse=True)
def _pinned_config(monkeypatch):
    monkeypatch.setattr(config, "TEMPERATURE", 0.3)
    monkeypatch.setattr(config, "REASONING_EFFORT", None)


class Server:
    """Answers each request with ``reply(payload) -> (status, body)``."""

    def __init__(self, reply=lambda payload: (200, ANSWER)):
        self.reply = reply
        self.payloads = []

    def __call__(self, request):
        payload = json.loads(request.content)
        self.payloads.append(payload)
        status, body = self.reply(payload)
        return httpx.Response(status, json=body)

    def efforts(self):
        return [p.get("reasoning_effort") for p in self.payloads]


def _provider(server, endpoint=LM_STUDIO, model="google/gemma-4-12b-qat", max_attempts=1):
    provider = create_llm_provider(
        "openai", model=model, api_key="", api_endpoint=endpoint,
        retry_policy=RetryPolicy(max_attempts=max_attempts, base_delay=0))
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return provider


# ------------------------------------------------------------ what is sent
@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [None, "", "none"])
async def test_reasoning_is_turned_off_by_default(monkeypatch, configured):
    monkeypatch.setattr(config, "REASONING_EFFORT", configured)
    server = Server()
    assert (await _provider(server).generate("Hello")).content == "Bonjour"
    payload = server.payloads[0]
    assert payload["reasoning_effort"] == "none"
    assert payload["enable_thinking"] is False
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["temperature"] == 0.3


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["low", "medium", "high"])
async def test_a_chosen_level_turns_reasoning_on(monkeypatch, level):
    monkeypatch.setattr(config, "REASONING_EFFORT", level)
    server = Server()
    await _provider(server).generate("Hello")
    payload = server.payloads[0]
    assert payload["reasoning_effort"] == level
    assert payload["enable_thinking"] is True
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint,sent", [
    ("http://127.0.0.1:1234/v1", True),
    ("http://[::1]:1234/v1", True),
    ("http://192.168.1.50:1234/v1", True),
    ("http://host.docker.internal:1234/v1", True),
    ("http://lmstudio:1234/v1", True),
    ("http://studio.local:1234/v1", True),
    ("http://100.101.102.103:1234/v1", True),
    ("https://api.example.com/v1", False),
    ("https://localhost.example.com/v1", False),
    ("https://integrate.api.nvidia.com/v1", False),
    ("https://api.openai.com/v1", False),
])
async def test_only_self_hosted_servers_get_the_parameter(endpoint, sent):
    server = Server()
    await _provider(server, endpoint=endpoint, model="some-model").generate("Hello")
    assert ("reasoning_effort" in server.payloads[0]) is sent


# --------------------------------------------- servers that refuse it
def _refuse_effort(message, status=400):
    def reply(payload):
        if "reasoning_effort" in payload:
            return status, {"error": {"message": message}}
        return 200, ANSWER
    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize("status,message", [
    (400, "Unknown parameter: 'reasoning_effort'"),
    (422, "body.reasoning_effort: Input should be 'low', 'medium' or 'high'"),
    (500, "Unsupported reasoning_effort in chat template"),
    (400, "invalid reasoning value: 'none' (must be \"high\", \"medium\" or \"low\")"),
])
async def test_a_naming_refusal_drops_it_for_the_rest_of_the_run(status, message):
    server = Server(_refuse_effort(message, status))
    provider = _provider(server)
    assert (await provider.generate("Hello")).content == "Bonjour"
    assert (await provider.generate("Hello")).content == "Bonjour"
    # Never "minimal" or "low", which would turn reasoning on.
    assert server.efforts() == ["none", None, None]
    assert server.payloads[-1]["temperature"] == 0.3
    assert server.payloads[-1]["enable_thinking"] is False


@pytest.mark.asyncio
async def test_an_unexplained_400_is_retried_without_it_but_not_remembered():
    server = Server(_refuse_effort("Bad request"))
    provider = _provider(server)
    assert (await provider.generate("Hello")).content == "Bonjour"
    assert (await provider.generate("Hello")).content == "Bonjour"
    assert server.efforts() == ["none", None, "none", None]


@pytest.mark.asyncio
async def test_temperature_keeps_its_own_fallback():
    def reply(payload):
        for name in ("reasoning_effort", "temperature"):
            if name in payload:
                return 400, {"error": {"message": f"Unknown parameter: '{name}'"}}
        return 200, ANSWER
    server = Server(reply)
    assert (await _provider(server).generate("Hello")).content == "Bonjour"
    assert len(server.payloads) == 3


@pytest.mark.asyncio
async def test_an_unrelated_server_error_keeps_the_parameter():
    answers = iter([(500, {"error": {"message": "busy"}}), (200, ANSWER)])
    server = Server(lambda payload: next(answers))
    assert (await _provider(server, max_attempts=2).generate("Hello")).content == "Bonjour"
    assert server.efforts() == ["none", "none"]


# ----------------------------------------------------- empty answers
class _Prompt:
    system = "Translate."
    user = "Hello"


async def _empty_answer_log(message, finish_reason, usage=None):
    body = {"choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": usage or {"prompt_tokens": 800, "completion_tokens": 7300}}
    logs = []
    outcome = await request_chunk(
        _provider(Server(lambda payload: (200, body))), _Prompt(), source_text="Hello",
        allow_raw_fallback=True, log_callback=lambda event, text, **kw: logs.append(text))
    assert outcome.status is ChunkStatus.EMPTY
    return "\n".join(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("message,usage", [
    ({"content": "", "reasoning_content": "Let me think"}, None),
    ({"content": None, "reasoning": "Let me think"}, None),
    ({"content": ""}, {"prompt_tokens": 800, "completion_tokens": 7300,
                       "completion_tokens_details": {"reasoning_tokens": 7299}}),
])
async def test_reasoning_that_used_the_limit_is_named(message, usage):
    log = await _empty_answer_log(message, "length", usage)
    assert "whole output limit on reasoning (7300 tokens)" in log
    assert "refused" not in log and "filtered" not in log


@pytest.mark.asyncio
async def test_a_limit_hit_without_visible_reasoning_is_not_called_a_refusal():
    log = await _empty_answer_log({"content": ""}, "length")
    assert "hit its output limit" in log
    assert "refused" not in log


@pytest.mark.asyncio
async def test_a_reasoning_only_answer_is_not_called_a_refusal():
    log = await _empty_answer_log({"content": "", "reasoning_content": "Hmm"}, "stop")
    assert "only produced reasoning" in log
    assert "refused" not in log


@pytest.mark.asyncio
async def test_a_plain_empty_answer_still_points_to_a_refusal():
    assert "refused or filtered" in await _empty_answer_log({"content": ""}, "stop")


def test_a_content_filter_is_reported_even_after_reasoning():
    response = LLMResponse(content="", finish_reason="content_filter", has_reasoning=True)
    assert "filtered" in empty_answer_cause(response)
