"""OpenAI payload parameters: temperature, reasoning_effort (Off by default).

Goes through ``OpenAICompatibleProvider._build_payload()``. Fully offline.
The config defaults are pinned so a local ``.env`` cannot change the outcome.
"""
from typing import Any, Dict, Optional

import pytest

from src import config
from src.core.llm.base import LLMRequest
from src.core.llm.exceptions import ProviderError
from src.core.llm.providers.openai import OpenAICompatibleProvider


@pytest.fixture(autouse=True)
def _pinned_config(monkeypatch):
    monkeypatch.setattr(config, "TEMPERATURE", 0.3)
    monkeypatch.setattr(config, "REASONING_EFFORT", None)


async def _openai_payload(model: str, reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
    llm = OpenAICompatibleProvider(api_endpoint="", model=model, reasoning_effort=reasoning_effort)
    req = LLMRequest(prompt="", system_prompt=None, model=model, api_key="", timeout=0.0)
    return await llm._build_payload(req)


@pytest.mark.asyncio
async def test_openai_payload_reasoning_effort() -> None:
    payload = await _openai_payload("gpt-5.6-sol", reasoning_effort="high")
    assert "temperature" not in payload and payload["reasoning_effort"] == "high"

    payload = await _openai_payload("gpt-6-sol", reasoning_effort="medium")
    assert "temperature" not in payload and payload["reasoning_effort"] == "medium"


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [None, "", "none", " None "])
async def test_openai_payload_turns_reasoning_off_when_effort_unset(monkeypatch, configured) -> None:
    # Off (unset, empty or "none") never leaves the choice to the model's own
    # default: reasoning rarely helps translation and multiplies cost and time.
    monkeypatch.setattr(config, "REASONING_EFFORT", configured)
    payload = await _openai_payload("gpt-6.2-astra")
    assert payload["reasoning_effort"] == "none" and "temperature" not in payload


def _rejection(level: str) -> ProviderError:
    # Shape of OpenAI's answer to an unsupported level.
    return ProviderError(
        f"Unsupported value: 'reasoning_effort' does not support '{level}' with this model.",
        status_code=400,
    )


@pytest.mark.asyncio
async def test_off_steps_down_to_the_lowest_level_the_model_accepts() -> None:
    llm = OpenAICompatibleProvider(api_endpoint="", model="gpt-5.5")
    req = LLMRequest(prompt="", system_prompt=None, model="gpt-5.5", api_key="", timeout=0.0)
    assert (await llm._build_payload(req))["reasoning_effort"] == "none"

    assert await llm._retry_without_optional_params(_rejection("none"), req)
    assert (await llm._build_payload(req))["reasoning_effort"] == "minimal"
    assert await llm._retry_without_optional_params(_rejection("minimal"), req)
    assert (await llm._build_payload(req))["reasoning_effort"] == "low"

    # The accepted level is remembered for the next request to that model.
    next_req = LLMRequest(prompt="", system_prompt=None, model="gpt-5.5", api_key="", timeout=0.0)
    assert (await llm._build_payload(next_req))["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_off_drops_the_parameter_once_no_lower_level_is_left() -> None:
    llm = OpenAICompatibleProvider(api_endpoint="", model="gpt-5.5")
    req = LLMRequest(prompt="", system_prompt=None, model="gpt-5.5", api_key="", timeout=0.0)
    await llm._build_payload(req)
    req.state["optional"] = {"reasoning_effort": "low"}
    assert await llm._retry_without_optional_params(_rejection("low"), req)
    assert "reasoning_effort" not in req.state["optional"]


@pytest.mark.asyncio
async def test_an_opted_in_level_is_not_stepped_down() -> None:
    llm = OpenAICompatibleProvider(api_endpoint="", model="gpt-5.5", reasoning_effort="minimal")
    req = LLMRequest(prompt="", system_prompt=None, model="gpt-5.5", api_key="", timeout=0.0)
    assert (await llm._build_payload(req))["reasoning_effort"] == "minimal"
    # Generic fallback: the rejected parameter is dropped, not replaced.
    assert await llm._retry_without_optional_params(_rejection("minimal"), req)
    assert "reasoning_effort" not in req.state["optional"]


@pytest.mark.asyncio
async def test_openai_payload_reads_effort_from_config(monkeypatch) -> None:
    monkeypatch.setattr(config, "REASONING_EFFORT", "low")
    payload = await _openai_payload("gpt-5.5")
    assert "temperature" not in payload and payload["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_openai_payload_temperature() -> None:
    payload = await _openai_payload("gpt-5.3-codex")
    assert "reasoning_effort" not in payload and payload["temperature"] == 0.3

    payload = await _openai_payload("gpt-5.4", reasoning_effort="max")
    assert "reasoning_effort" not in payload and payload["temperature"] == 0.3
