"""Documented .env settings must change what a job actually does."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import src.config as cfg
import translate
from src.core.job import JobConfig

REPO = Path(__file__).resolve().parents[2]


def _web_job(tmp_path, **extra):
    uploads = tmp_path / "uploads"
    uploads.mkdir(exist_ok=True)
    upload = uploads / "book.txt"
    upload.write_text("Hello.", encoding="utf-8")
    body = {
        "file_path": str(upload), "file_type": "txt", "model": "m1",
        "source_language": "English", "target_language": "French",
        "llm_provider": "ollama", "llm_api_endpoint": "http://localhost:11434/api/generate",
        "output_filename": "book (French).txt", "input_filename": "book.txt", **extra,
    }
    return JobConfig.from_web_request(body, output_dir=str(tmp_path), uploads_dir=uploads)


def _cli_args():
    return translate.build_parser().parse_args(
        ["-i", "book.txt", "-sl", "English", "-tl", "French", "-m", "m1", "--provider", "ollama"])


def test_web_job_uses_the_retry_settings_of_env(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MAX_TRANSLATION_ATTEMPTS", 5)
    monkeypatch.setattr(cfg, "RETRY_BASE_DELAY", 7.0)
    policy = _web_job(tmp_path).retry_policy()
    assert (policy.max_attempts, policy.base_delay) == (5, 7.0)
    explicit = _web_job(tmp_path, max_attempts=4, retry_delay=1).retry_policy()
    assert (explicit.max_attempts, explicit.base_delay) == (4, 1)


@pytest.mark.parametrize("enabled", [True, False])
def test_web_and_cli_honour_auto_adjust_context(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(cfg, "AUTO_ADJUST_CONTEXT", enabled)
    monkeypatch.setattr(cfg, "OLLAMA_NUM_CTX", 12345)
    assert _web_job(tmp_path).auto_adjust_context is enabled
    job = JobConfig.from_cli_args(_cli_args())
    assert job.auto_adjust_context is enabled
    assert job.context_window == (None if enabled else 12345)


def test_cli_honours_auto_pause_on_rate_limit(monkeypatch):
    monkeypatch.setattr(cfg, "AUTO_PAUSE_ON_RATE_LIMIT", True)
    stored = JobConfig.from_cli_args(_cli_args())
    monkeypatch.setattr(cfg, "AUTO_PAUSE_ON_RATE_LIMIT", False)
    assert JobConfig.from_cli_args(_cli_args()).auto_pause_on_rate_limit is False
    # Turned off after the job started: a CLI resume follows.
    assert stored.with_cli_overrides(_cli_args(), {}).auto_pause_on_rate_limit is False


def _loaded_disable_auto_pause(tmp_path, **env):
    """DISABLE_AUTO_PAUSE as a fresh process sees it, away from any .env file."""
    base = {k: v for k, v in os.environ.items()
            if k not in ("DISABLE_AUTO_PAUSE", "AUTO_PAUSE_ON_RATE_LIMIT")}
    result = subprocess.run(
        [sys.executable, "-c", "import src.config as c; print(c.DISABLE_AUTO_PAUSE)"],
        cwd=tmp_path, env={**base, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1", **env},
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return result.stdout.split()[-1]


@pytest.mark.parametrize("env, expected", [
    ({"AUTO_PAUSE_ON_RATE_LIMIT": "false"}, "true"),
    ({"AUTO_PAUSE_ON_RATE_LIMIT": "false", "DISABLE_AUTO_PAUSE": "false"}, "false"),
    ({}, "false"),
])
def test_web_checkbox_starts_from_auto_pause_setting(tmp_path, env, expected):
    assert _loaded_disable_auto_pause(tmp_path, **env) == expected


@pytest.mark.parametrize("name", [
    "MIN_CHUNK_SIZE", "MAX_CHUNK_SIZE", "EPUB_TOKEN_ALIGNMENT_METHOD"])
def test_settings_without_effect_are_gone(name):
    assert not hasattr(cfg, name)
