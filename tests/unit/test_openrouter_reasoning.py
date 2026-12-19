"""
Unit tests for the OpenRouter provider's reasoning override.

OpenRouter takes one unified `reasoning` request parameter and describes each
model's reasoning support in /api/v1/models. Mandatory-reasoning models reject
a disable request, so the override is derived from that metadata. These tests
pin the mapping using real catalog entries; the live behaviour is covered by
tests/standalone/manual_openrouter_reasoning.py.
"""

import pytest

from src.core.llm.providers.openrouter import OpenRouterProvider


@pytest.fixture(autouse=True)
def _no_reasoning_effort(monkeypatch):
    # A REASONING_EFFORT set in a developer's .env must not leak into these tests.
    from src import config
    monkeypatch.setattr(config, "REASONING_EFFORT", None)


def _provider(model, disable_thinking=True):
    return OpenRouterProvider(
        api_key="sk-or-xxxxxxxx",
        model=model,
        disable_thinking=disable_thinking,
    )


# Real entries (trimmed to the fields used) from GET https://openrouter.ai/api/v1/models
DEEPSEEK_V41_FLASH = {
    "id": "deepseek/deepseek-v4.1-flash",
    "supported_parameters": ["include_reasoning", "reasoning", "reasoning_effort", "temperature"],
    "reasoning": {
        "mandatory": False,
        "default_enabled": True,
        "supported_efforts": ["max", "high", "low"],
        "default_effort": "high",
    },
}

QWEN_37_FLASH = {
    "id": "qwen/qwen3.7-flash",
    "supported_parameters": ["include_reasoning", "reasoning", "temperature"],
    "reasoning": {"mandatory": False, "default_enabled": True, "supports_max_tokens": True},
}

GLM_53_PRIME = {
    "id": "z-ai/glm-5.3-prime",
    "supported_parameters": ["include_reasoning", "reasoning", "reasoning_effort"],
    "reasoning": {
        "mandatory": True,
        "default_enabled": True,
        "supported_efforts": ["max", "high", "low"],
        "default_effort": "max",
    },
}

PERCEPTRON_MK15 = {
    "id": "perceptron/perceptron-mk1.5",
    "supported_parameters": ["reasoning", "reasoning_effort"],
    "reasoning": {
        "mandatory": True,
        "supported_efforts": ["high", "medium", "low", "minimal", "none"],
        "default_effort": "high",
    },
}

MANDATORY_BUDGET_ONLY = {
    "id": "example/budget-only",
    "supported_parameters": ["reasoning"],
    "reasoning": {"mandatory": True, "supports_max_tokens": True},
}

NO_REASONING = {
    "id": "meta-llama/llama-3.3-70b-instruct",
    "supported_parameters": ["temperature", "top_p", "max_tokens"],
}


@pytest.mark.parametrize("model_info, expected", [
    (DEEPSEEK_V41_FLASH, {"enabled": False}),
    (QWEN_37_FLASH, {"enabled": False}),
    (GLM_53_PRIME, {"effort": "low"}),
    (NO_REASONING, {}),
])
def test_picks_the_right_override(model_info, expected):
    provider = _provider(model_info["id"])
    assert provider._pick_reasoning_override(model_info) == expected


def test_mandatory_models_never_get_none():
    # "none" is advertised but a mandatory model rejects it: next lowest wins.
    provider = _provider(PERCEPTRON_MK15["id"])
    assert provider._pick_reasoning_override(PERCEPTRON_MK15) == {"effort": "minimal"}


def test_mandatory_without_effort_list_keeps_the_default():
    provider = _provider(MANDATORY_BUDGET_ONLY["id"])
    assert provider._pick_reasoning_override(MANDATORY_BUDGET_ONLY) == {}


@pytest.mark.parametrize("model_info", [GLM_53_PRIME, DEEPSEEK_V41_FLASH])
def test_opted_in_effort_is_sent_for_mandatory_and_optional_models(monkeypatch, model_info):
    # Opt-in via REASONING_EFFORT: the level is sent whenever the model lists it.
    from src import config
    monkeypatch.setattr(config, "REASONING_EFFORT", "high")
    provider = _provider(model_info["id"])
    assert provider._pick_reasoning_override(model_info) == {"effort": "high"}


@pytest.mark.parametrize("effort, model_info, expected", [
    ("medium", GLM_53_PRIME, {"effort": "low"}),            # not listed: lowest (mandatory)
    ("medium", DEEPSEEK_V41_FLASH, {"enabled": False}),     # not listed: reasoning off
    ("none", PERCEPTRON_MK15, {"effort": "minimal"}),       # "none" is not an opt-in
    ("none", DEEPSEEK_V41_FLASH, {"enabled": False}),
    (" NONE ", DEEPSEEK_V41_FLASH, {"enabled": False}),
])
def test_unusable_or_none_effort_keeps_the_default(monkeypatch, effort, model_info, expected):
    from src import config
    monkeypatch.setattr(config, "REASONING_EFFORT", effort)
    provider = _provider(model_info["id"])
    assert provider._pick_reasoning_override(model_info) == expected


def test_effort_is_normalised(monkeypatch):
    from src import config
    monkeypatch.setattr(config, "REASONING_EFFORT", " High ")
    provider = _provider(DEEPSEEK_V41_FLASH["id"])
    assert provider._pick_reasoning_override(DEEPSEEK_V41_FLASH) == {"effort": "high"}


def _catalog_of(*entries):
    async def catalog():
        return {e["id"]: e for e in entries}
    return catalog


@pytest.mark.asyncio
async def test_opting_out_sends_nothing_and_skips_the_catalog(monkeypatch):
    provider = _provider(DEEPSEEK_V41_FLASH["id"], disable_thinking=False)

    async def fail():
        raise AssertionError("catalog must not be fetched")

    monkeypatch.setattr(provider, "_load_model_catalog", fail)
    assert await provider._get_reasoning_override() == {}


@pytest.mark.asyncio
async def test_opted_in_effort_applies_even_with_disable_thinking_off(monkeypatch):
    from src import config
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    monkeypatch.setattr(config, "REASONING_EFFORT", "high")
    provider = _provider(DEEPSEEK_V41_FLASH["id"], disable_thinking=False)
    monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(DEEPSEEK_V41_FLASH))
    assert await provider._get_reasoning_override() == {"effort": "high"}


@pytest.mark.asyncio
async def test_unlisted_effort_without_disable_thinking_sends_nothing(monkeypatch):
    from src import config
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    monkeypatch.setattr(config, "REASONING_EFFORT", "medium")
    provider = _provider(GLM_53_PRIME["id"], disable_thinking=False)
    monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(GLM_53_PRIME))
    assert await provider._get_reasoning_override() == {}


@pytest.mark.asyncio
async def test_changing_the_setting_at_runtime_is_picked_up(monkeypatch):
    from src import config
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    provider = _provider(DEEPSEEK_V41_FLASH["id"])
    monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(DEEPSEEK_V41_FLASH))
    assert await provider._get_reasoning_override() == {"enabled": False}
    monkeypatch.setattr(config, "REASONING_EFFORT", "high")
    assert await provider._get_reasoning_override() == {"effort": "high"}
    monkeypatch.setattr(config, "REASONING_EFFORT", "")
    assert await provider._get_reasoning_override() == {"enabled": False}


@pytest.mark.asyncio
async def test_override_is_resolved_once_per_model(monkeypatch):
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    calls = []

    async def catalog():
        calls.append(1)
        return {DEEPSEEK_V41_FLASH["id"]: DEEPSEEK_V41_FLASH}

    provider = _provider(DEEPSEEK_V41_FLASH["id"])
    monkeypatch.setattr(provider, "_load_model_catalog", catalog)

    assert await provider._get_reasoning_override() == {"enabled": False}
    assert await provider._get_reasoning_override() == {"enabled": False}
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unreachable_catalog_leaves_the_model_default(monkeypatch):
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    provider = _provider(DEEPSEEK_V41_FLASH["id"])

    async def unreachable():
        return None

    monkeypatch.setattr(provider, "_load_model_catalog", unreachable)
    assert await provider._get_reasoning_override() == {}
    # Not cached: a later call may still resolve once the catalog is back.
    assert DEEPSEEK_V41_FLASH["id"] not in OpenRouterProvider._reasoning_overrides


@pytest.mark.asyncio
async def test_unknown_model_sends_nothing(monkeypatch):
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    provider = _provider("example/not-in-catalog")
    monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(DEEPSEEK_V41_FLASH))
    assert await provider._get_reasoning_override() == {}


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _RecordingClient:
    def __init__(self):
        self.payloads = []

    async def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        return _FakeResponse({
            "choices": [{"message": {"content": "<TRANSLATED>Hola</TRANSLATED>"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "cost": 0.0,
        })


@pytest.mark.asyncio
async def test_generate_sends_the_unified_parameter_only(monkeypatch):
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    provider = _provider(DEEPSEEK_V41_FLASH["id"])
    client = _RecordingClient()

    async def get_client():
        return client

    monkeypatch.setattr(provider, "_get_client", get_client)
    monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(DEEPSEEK_V41_FLASH))

    response = await provider.generate("Translate: hello")

    assert response is not None
    payload = client.payloads[0]
    assert payload["reasoning"] == {"enabled": False}
    # The old ad-hoc fields are not OpenRouter parameters and must be gone.
    assert "thinking" not in payload
    assert "enable_thinking" not in payload


@pytest.mark.asyncio
async def test_cache_does_not_leak_between_disable_thinking_settings(monkeypatch):
    # Found live: an unlisted effort resolved with disable_thinking=True was
    # reused by a provider built with disable_thinking=False.
    from src import config
    monkeypatch.setattr(config, "REASONING_EFFORT", "high")
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    on = _provider(QWEN_37_FLASH["id"], disable_thinking=True)
    off = _provider(QWEN_37_FLASH["id"], disable_thinking=False)
    for provider in (on, off):
        monkeypatch.setattr(provider, "_load_model_catalog", _catalog_of(QWEN_37_FLASH))
    assert await on._get_reasoning_override() == {"enabled": False}
    assert await off._get_reasoning_override() == {}
