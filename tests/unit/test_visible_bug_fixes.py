"""Small bugs users ran into: files refused for a harmless phrase, a book
quoting a tokenizer control token, and Docker installs aiming at the wrong Ollama."""

import io

import pytest
from flask import Flask

from src import config
from src.api.blueprints.security_routes import create_security_blueprint
from src.core.chunking.token_chunker import TokenChunker, count_tokens
from src.core.context_optimizer import TIKTOKEN_AVAILABLE, estimate_tokens_with_margin
from src.utils.security import rate_limiter

DOCKER = 'http://host.docker.internal:11434/api/generate'
LOCAL = 'http://localhost:11434/api/generate'


# ------------------------------------------------------------------ uploads
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(rate_limiter, '_requests', {})
    app = Flask(__name__)
    app.register_blueprint(create_security_blueprint(str(tmp_path)))
    return app.test_client()


def _upload(client, name, text):
    return client.post('/api/upload', data={'file': (io.BytesIO(text.encode('utf-8')), name)},
                       content_type='multipart/form-data')


@pytest.mark.parametrize('name, text', [
    ('novel.txt', 'She read the data: nothing made sense.\n'),
    ('manual.md', '# Guide\n\nCall `system("ls")` or eval(x), then add a <script> tag.\n'),
    ('movie.srt', '1\n00:00:01,000 --> 00:00:02,000\nHere is the data: look.\n'),
])
def test_book_quoting_code_is_accepted(client, name, text):
    response = _upload(client, name, text)
    assert response.status_code == 200, response.get_json()


def test_a_whole_series_can_be_dropped_at_once(client):
    codes = [_upload(client, f'volume{i}.txt', 'Some text.\n').status_code for i in range(40)]
    assert set(codes) == {200}


# ----------------------------------------------------------- control tokens
def test_book_quoting_a_control_token_is_chunked():
    text = 'The model stops at <|endoftext|> and nothing else.'
    assert count_tokens(text) > 5
    assert TokenChunker(max_tokens=50).count_tokens(text) > 5


@pytest.mark.skipif(not TIKTOKEN_AVAILABLE, reason='tiktoken missing')
def test_control_token_keeps_the_exact_context_estimate():
    estimate = estimate_tokens_with_margin('Ends with <|endoftext|>.', 'English')
    reference = estimate_tokens_with_margin('Ends with a full stop.', 'English')
    assert estimate.estimation_method == reference.estimation_method


# --------------------------------------------------------- Ollama endpoint
@pytest.fixture
def endpoints(monkeypatch):
    saved = dict(vars(config))

    def resolve(**env):
        for name in ('API_ENDPOINT', 'OLLAMA_API_ENDPOINT'):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        config._apply_reloadable_env_settings()
        return config.OLLAMA_API_ENDPOINT, config.API_ENDPOINT

    yield resolve
    vars(config).update(saved)


def test_api_endpoint_alone_sets_the_ollama_server(endpoints):
    assert endpoints(API_ENDPOINT=DOCKER) == (DOCKER, DOCKER)
    assert endpoints(API_ENDPOINT=DOCKER, OLLAMA_API_ENDPOINT='') == (DOCKER, DOCKER)


def test_the_other_endpoint_setups_are_unchanged(endpoints):
    assert endpoints() == (LOCAL, LOCAL)
    assert endpoints(OLLAMA_API_ENDPOINT=DOCKER) == (DOCKER, DOCKER)
    assert endpoints(OLLAMA_API_ENDPOINT=DOCKER, API_ENDPOINT=LOCAL) == (DOCKER, LOCAL)
    openai = 'https://api.openai.com/v1/chat/completions'
    assert endpoints(API_ENDPOINT=openai) == (LOCAL, openai)
