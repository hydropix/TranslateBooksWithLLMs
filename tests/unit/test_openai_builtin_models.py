"""Regression coverage for the built-in official OpenAI model catalog.

The catalog lives in one place, src/utils/openai_models.py. These tests pin
that the server serves it as-is, that its first entry is the default
everywhere, and that the web client keeps no OpenAI model list of its own
(a second copy is how retired ids lingered before).
"""

import re
from pathlib import Path

import pytest
from flask import Flask

from benchmark.config import OpenAICompatibleConfig
from src.api.blueprints import config_routes
from src.core.pricing.pricing_data import get_default_pricing
from src.utils.openai_models import OPENAI_DEFAULT_MODEL, OPENAI_STATIC_MODELS

CATALOG_IDS = tuple(m["id"] for m in OPENAI_STATIC_MODELS)
RETIRED_MODELS = {
    "gpt-3.5-turbo",
    "gpt-4",
    "gpt-4-turbo",
    "gpt-4o",
    "gpt-4o-mini",
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint())
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def offline(monkeypatch):
    def fail_request(*_args, **_kwargs):
        raise config_routes.requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(config_routes.requests, "get", fail_request)


def test_catalog_shape_and_default():
    assert CATALOG_IDS, "the built-in OpenAI catalog must not be empty"
    assert len(set(CATALOG_IDS)) == len(CATALOG_IDS)
    assert all(m.get("name") for m in OPENAI_STATIC_MODELS)
    assert OPENAI_DEFAULT_MODEL == CATALOG_IDS[0]
    assert RETIRED_MODELS.isdisjoint(CATALOG_IDS)


def test_offline_official_openai_serves_the_catalog(client, offline, monkeypatch):
    monkeypatch.setattr(config_routes._config, "DEFAULT_MODEL", "custom-model")

    response = client.get("/api/models", query_string={"provider": "openai"})

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "openai_static"
    assert data["models"] == [dict(m) for m in OPENAI_STATIC_MODELS]
    assert tuple(data["model_names"]) == CATALOG_IDS
    assert data["default"] == OPENAI_DEFAULT_MODEL


def test_configured_builtin_openai_model_still_wins(client, offline, monkeypatch):
    configured = CATALOG_IDS[-1]
    monkeypatch.setattr(config_routes._config, "DEFAULT_MODEL", configured)

    response = client.get("/api/models", query_string={"provider": "openai"})

    assert response.get_json()["default"] == configured


def test_custom_openai_endpoint_never_gets_cloud_catalog(client, offline):
    response = client.get("/api/models", query_string={
        "provider": "openai",
        "api_endpoint": "http://localhost:1234/v1/chat/completions",
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "openai_error"
    assert data["models"] == []
    assert data["model_names"] == []
    assert data["default"] is None


def test_web_client_keeps_no_openai_model_list():
    js_path = PROJECT_ROOT / "src/web/static/js/providers/provider-manager.js"
    assert js_path.is_file(), f"Missing provider manager: {js_path}"
    source = js_path.read_text(encoding="utf-8")

    assert not re.search(r"\bOPENAI_MODELS\b", source), (
        "provider-manager.js must not hold its own OpenAI model list; "
        "the server serves the catalog from src/utils/openai_models.py"
    )
    # OpenAI ids may only appear as "openai/..." (OpenRouter) or in the Poe
    # list; a bare quoted value would be a second official catalog.
    for model_id in CATALOG_IDS:
        assert f"value: '{model_id}'" not in source


@pytest.mark.parametrize("model", CATALOG_IDS)
def test_catalog_models_have_pricing(model):
    pricing = get_default_pricing("openai", model)
    assert pricing is not None
    assert pricing["input"] > 0 and pricing["output"] > 0


@pytest.mark.parametrize(("model", "expected"), [
    ("gpt-6-luna", {"input": 0.10, "output": 0.50}),
    ("gpt-6.1-terra", {"input": 1.00, "output": 5.00}),
])
def test_gpt_6_pricing(model, expected):
    assert get_default_pricing("openai", model) == expected


def test_benchmark_openai_default_follows_the_catalog(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert OpenAICompatibleConfig().default_model == OPENAI_DEFAULT_MODEL
