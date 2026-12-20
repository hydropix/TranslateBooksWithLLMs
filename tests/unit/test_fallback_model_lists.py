"""Consistency checks for the static fallback model lists.

The OpenRouter and Poe fallbacks exist twice: on the server (provider
FALLBACK_MODELS, served when the provider's /models call fails) and in
provider-manager.js (shown when the app's own /api/models call fails). These
tests keep the two copies from drifting apart, which is how retired ids
lingered in one copy after being fixed in the other (#396).

They cannot tell whether an id is still live at the provider: refresh the
lists against the providers' public /models endpoints when a model retires.
"""

import re
from pathlib import Path

import pytest

from src.core.llm.providers.openrouter import OpenRouterProvider
from src.core.llm.providers.poe import PoeProvider

JS_PATH = Path(__file__).resolve().parents[2] / "src/web/static/js/providers/provider-manager.js"


def _js_source() -> str:
    assert JS_PATH.is_file(), f"Missing provider manager: {JS_PATH}"
    return JS_PATH.read_text(encoding="utf-8")


def _js_list(name: str) -> list[str]:
    match = re.search(rf"const\s+{name}\s*=\s*\[(.*?)\n\];", _js_source(), re.DOTALL)
    assert match, f"{name} is missing from provider-manager.js"
    return re.findall(r"value:\s*'([^']+)'", match.group(1))


def _js_default(provider: str) -> str:
    match = re.search(
        rf"\n    {provider}: \{{.*?defaultModel:\s*'([^']+)'", _js_source(), re.DOTALL)
    assert match, f"no fallback defaultModel for {provider}"
    return match.group(1)


@pytest.mark.parametrize("name", [
    "OPENROUTER_FALLBACK_MODELS", "POE_FALLBACK_MODELS",
    "NIM_FALLBACK_MODELS", "DEEPSEEK_FALLBACK_MODELS",
])
def test_js_fallback_lists_have_no_duplicates(name):
    ids = _js_list(name)
    assert ids
    assert len(ids) == len(set(ids))


def test_openrouter_server_and_client_lists_match():
    assert _js_list("OPENROUTER_FALLBACK_MODELS") == OpenRouterProvider.FALLBACK_MODELS


def test_poe_server_list_is_part_of_the_client_list():
    client_ids = set(_js_list("POE_FALLBACK_MODELS"))
    missing = [m for m in PoeProvider.FALLBACK_MODELS if m not in client_ids]
    assert not missing, f"Poe server fallback ids absent from the client list: {missing}"


@pytest.mark.parametrize(("provider", "name"), [
    ("openrouter", "OPENROUTER_FALLBACK_MODELS"),
    ("poe", "POE_FALLBACK_MODELS"),
    ("nim", "NIM_FALLBACK_MODELS"),
    ("deepseek", "DEEPSEEK_FALLBACK_MODELS"),
])
def test_fallback_default_is_in_its_list(provider, name):
    assert _js_default(provider) in _js_list(name)
