"""A model the server does not have stops the job, whatever the provider.

Without it every chunk failed in turn and the source text was written under
the name of the translated file.
"""

import httpx
import pytest

from src import config
from src.core.job import JobConfig, JobStatus
from src.core.job.runner import JobRunner, JobSinks
from src.core.llm.exceptions import ModelRejectedError, RateLimitError
from src.core.llm.policy import RetryPolicy
from src.core.llm.provider_config import ProviderConfig
from src.core.llm.providers.deepseek import DeepSeekProvider
from src.core.llm.providers.gemini import GeminiProvider
from src.core.llm.providers.mistral import MistralProvider
from src.core.llm.providers.ollama import OllamaProvider
from src.core.llm.providers.openai import OpenAICompatibleProvider
from src.core.llm.thinking.behavior import ThinkingBehavior
from src.core.llm.utils.error_classification import is_model_refusal
from src.persistence.checkpoint_manager import CheckpointManager
from tests.characterization import fixtures

ENDPOINT = "http://localhost:1234/v1/chat/completions"
POLICY = RetryPolicy(max_attempts=2, base_delay=0)


def _provider(name):
    if name == "openai":
        return OpenAICompatibleProvider(ENDPOINT, "vendor/gone", retry_policy=POLICY)
    if name == "ollama":
        provider = OllamaProvider(model="vendor/gone", retry_policy=POLICY)
        provider._thinking_behavior = ThinkingBehavior.STANDARD
        return provider
    cls = {"deepseek": DeepSeekProvider, "gemini": GeminiProvider, "mistral": MistralProvider}[name]
    return cls(api_key=[], model="vendor/gone", retry_policy=POLICY)


async def _ask(provider, status, body, monkeypatch):
    """(answer or error raised, number of requests sent)."""
    monkeypatch.setattr(config, "REASONING_EFFORT", None)
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        try:
            return await provider.generate("Translate this."), len(calls)
        except RateLimitError as error:
            return error, len(calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("name,status,body", [
    ("openai", 404, {"error": {"message": "model not found"}}),
    ("openai", 404, {"error": {"message": "The model `vendor/gone` does not exist or you do "
                                          "not have access to it.", "code": "model_not_found"}}),
    ("openai", 404, {"object": "error", "message": "The model `vendor/gone` does not exist.",
                     "type": "NotFoundError", "code": 404}),
    ("openai", 400, {"error": {"message": 'Invalid model identifier "vendor/gone". Please '
                                          'specify a valid downloaded model.'}}),
    ("openai", 404, {"status": 404, "title": "Not Found",
                     "detail": "Function '0a-1b': Not found for account 'xyz'"}),
    ("openai", 410, {"status": 410, "title": "Gone", "detail": "The model 'vendor/gone' has "
                                                               "reached its end of life."}),
    ("ollama", 404, {"error": "model 'vendor/gone' not found"}),
    ("deepseek", 400, {"error": {"message": "Model Not Exist", "code": "invalid_request_error"}}),
    ("mistral", 400, {"message": "Invalid model: vendor/gone", "type": "invalid_model",
                      "code": "1500"}),
    ("gemini", 404, {"error": {"code": 404, "status": "NOT_FOUND",
                               "message": "models/vendor/gone is not found for API version v1beta, "
                                          "or is not supported for generateContent."}}),
])
async def test_refused_model_stops_at_the_first_request(monkeypatch, name, status, body):
    answer, calls = await _ask(_provider(name), status, body, monkeypatch)
    assert isinstance(answer, ModelRejectedError)
    assert "vendor/gone" in str(answer)
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["openai", "ollama"])
@pytest.mark.parametrize("status", [500, 503])
async def test_an_outage_is_retried_even_when_it_names_the_model(monkeypatch, name, status):
    answer, calls = await _ask(
        _provider(name), status, {"error": {"message": "model 'vendor/gone' not found"}}, monkeypatch)
    assert answer is None
    assert calls >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["openai", "ollama"])
async def test_a_rate_limit_is_not_a_refusal(monkeypatch, name):
    body = {"error": {"message": "model 'vendor/gone' not found", "code": "model_not_found"}}
    answer, _ = await _ask(_provider(name), 429, body, monkeypatch)
    assert isinstance(answer, RateLimitError) and not isinstance(answer, ModelRejectedError)


@pytest.mark.parametrize("message", [
    "Not Found",
    "404 page not found",
    "The model `vendor/other` does not exist",
    "Invalid model: vendor/gone-2",
    "Model vendor/gone is temporarily unavailable",
    "The model vendor/gone does not support temperature",
    "file not found while loading model vendor/gone",
    "",
])
def test_other_messages_are_not_a_refusal(message):
    assert not is_model_refusal(message, "vendor/gone", 404)


@pytest.mark.parametrize("message", [
    "litellm.NotFoundError: OpenAIException - The model `gone` does not exist",
    'litellm.NotFoundError: AnthropicException - {"type":"error","error":'
    '{"type":"not_found_error","message":"model: gone"}}',
])
def test_litellm_route_prefix_is_ignored(message):
    assert is_model_refusal(message, "vendor/gone", 404)


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt,builder", [("txt", fixtures.build_txt), ("srt", fixtures.build_srt),
                                         ("epub", fixtures.build_epub), ("docx", fixtures.build_docx)])
async def test_refused_model_leaves_no_file_under_the_final_name(tmp_path, monkeypatch, fmt, builder):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "REASONING_EFFORT", None)
    manager = CheckpointManager(db_path=str(tmp_path / "jobs.db"))
    output = tmp_path / f"out.{fmt}"
    job = JobConfig(
        file_type=fmt, input_path=str(builder(tmp_path)), output_path=str(output),
        source_language="English", target_language="French",
        provider=ProviderConfig(provider="openai", model="gone", endpoint=ENDPOINT),
        context_window=4096, auto_adjust_context=False, max_tokens_per_chunk=60,
        max_attempts=1, retry_delay=0, origin='cli',
    )

    def handle(request):
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    async def get_client(self):
        return client

    monkeypatch.setattr(OpenAICompatibleProvider, "_get_client", get_client)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await JobRunner(job, translation_id="gone", checkpoint_manager=manager,
                                 sinks=JobSinks()).run()

    assert result.status is JobStatus.FAILED
    assert "gone" in result.error
    assert not output.exists()
    assert manager.get_job("gone")["status"] == "error"
    assert "gone" in [j["translation_id"] for j in manager.get_resumable_jobs()]
