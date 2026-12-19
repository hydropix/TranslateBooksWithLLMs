"""REASONING_EFFORT: web UI save validation and config reload."""

import pytest
from dotenv import dotenv_values
from flask import Flask

import src.config as cfg
from src.api.blueprints import config_routes


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config_routes, "get_config_path", lambda: str(tmp_path))
    monkeypatch.setattr(config_routes, "reload_config", lambda: None)
    monkeypatch.setattr(cfg, "REASONING_EFFORT", None)

    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint(server_session_id=1))
    with app.test_client() as c:
        c.env_file = tmp_path / ".env"
        yield c


def test_config_exposes_reasoning_effort(client, monkeypatch):
    assert client.get("/api/config").get_json()["reasoning_effort"] == ""
    monkeypatch.setattr(cfg, "REASONING_EFFORT", "high")
    assert client.get("/api/config").get_json()["reasoning_effort"] == "high"


def test_save_normalises_case(client):
    resp = client.post("/api/settings", json={"REASONING_EFFORT": " HIGH "})
    assert resp.status_code == 200
    assert dotenv_values(client.env_file)["REASONING_EFFORT"] == "high"


def test_save_accepts_empty_to_turn_off(client):
    resp = client.post("/api/settings", json={"REASONING_EFFORT": ""})
    assert resp.status_code == 200
    assert "REASONING_EFFORT" in resp.get_json()["saved_keys"]


def test_save_skips_unknown_value(client):
    resp = client.post("/api/settings", json={"REASONING_EFFORT": "bogus"})
    assert resp.status_code == 400  # nothing valid left to save
    assert not client.env_file.exists() or "REASONING_EFFORT" not in dotenv_values(client.env_file)


def test_reload_turns_empty_into_none(monkeypatch):
    monkeypatch.setenv("REASONING_EFFORT", "")
    cfg.reload_config()
    assert cfg.REASONING_EFFORT is None
    monkeypatch.setenv("REASONING_EFFORT", "low")
    cfg.reload_config()
    assert cfg.REASONING_EFFORT == "low"
    monkeypatch.delenv("REASONING_EFFORT")
    cfg.reload_config()
    assert cfg.REASONING_EFFORT is None
