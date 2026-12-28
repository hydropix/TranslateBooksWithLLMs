"""The interactive .env wizard writes what it asks for."""
import pytest
from dotenv import dotenv_values

from src.utils import env_helper


@pytest.fixture
def run_wizard(tmp_path, monkeypatch):
    def run(answers):
        monkeypatch.chdir(tmp_path)
        replies = iter(answers)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))
        env_helper.interactive_env_setup()
        return dotenv_values(tmp_path / ".env")
    return run


def test_openai_endpoint_and_model_are_written(run_wizard):
    values = run_wizard(["openai", "YOUR_API_KEY_HERE",
                         "http://localhost:1234/v1/chat/completions", "local-model",
                         "", "", ""])
    assert values["OPENAI_API_ENDPOINT"] == "http://localhost:1234/v1/chat/completions"
    assert values["DEFAULT_MODEL"] == "local-model"


def test_defaults_force_no_language_and_no_dead_setting(run_wizard):
    values = run_wizard(["ollama", "", "", "", "", ""])
    assert values["DEFAULT_SOURCE_LANGUAGE"] == ""
    assert values["DEFAULT_TARGET_LANGUAGE"] == ""
    assert values["MAX_TOKENS_PER_CHUNK"] == "450"
    assert not {"MAIN_CHUNK_SIZE", "MIN_CHUNK_SIZE", "MAX_CHUNK_SIZE"} & set(values)
