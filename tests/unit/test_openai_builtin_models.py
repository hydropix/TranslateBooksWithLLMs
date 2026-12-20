"""Regression coverage for the built-in official OpenAI model catalog."""

import re
from pathlib import Path

import pytest
from flask import Flask

from benchmark.config import OpenAICompatibleConfig
from src.api.blueprints import config_routes
from src.core.pricing.pricing_data import get_default_pricing

EXPECTED_MODELS = ("gpt-6-luna", "gpt-6.1-terra")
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


def test_offline_official_openai_catalog_uses_current_models(client, offline, monkeypatch):
    monkeypatch.setattr(config_routes._config, "DEFAULT_MODEL", "custom-model")

    response = client.get("/api/models", query_string={"provider": "openai"})

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "openai_static"
    assert tuple(data["model_names"]) == EXPECTED_MODELS
    assert data["default"] == "gpt-6-luna"
    assert RETIRED_MODELS.isdisjoint(data["model_names"])


def test_configured_builtin_openai_model_still_wins(client, offline, monkeypatch):
    monkeypatch.setattr(config_routes._config, "DEFAULT_MODEL", "gpt-6.1-terra")

    response = client.get("/api/models", query_string={"provider": "openai"})

    assert response.get_json()["default"] == "gpt-6.1-terra"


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


def test_backend_and_javascript_openai_catalogs_match(client, offline, monkeypatch):
    js_path = PROJECT_ROOT / "src/web/static/js/providers/provider-manager.js"
    assert js_path.is_file(), f"Missing provider manager: {js_path}"
    match = re.search(
        r"const\s+OPENAI_MODELS\s*=\s*\[(.*?)\];",
        js_path.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert match, "OPENAI_MODELS constant is missing from provider-manager.js"
    javascript_models = tuple(re.findall(r"value:\s*'([^']+)'", match.group(1)))

    monkeypatch.setattr(config_routes._config, "DEFAULT_MODEL", "custom-model")
    backend_models = tuple(client.get(
        "/api/models", query_string={"provider": "openai"}
    ).get_json()["model_names"])

    assert backend_models == javascript_models == EXPECTED_MODELS


@pytest.mark.parametrize(("model", "expected"), [
    ("gpt-6-luna", {"input": 0.10, "output": 0.50}),
    ("gpt-6.1-terra", {"input": 1.00, "output": 5.00}),
])
def test_gpt_6_pricing(model, expected):
    assert get_default_pricing("openai", model) == expected


def test_benchmark_openai_default_is_gpt_6_luna(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert OpenAICompatibleConfig().default_model == "gpt-6-luna"
