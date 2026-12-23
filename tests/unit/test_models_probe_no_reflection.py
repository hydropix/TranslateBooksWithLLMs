"""
/api/models probes a request-chosen endpoint, and the endpoint allowlist
deliberately admits loopback and private hosts (LM Studio, Ollama on the LAN).
That probe must not turn into a read primitive against internal services:

- the body of a non-2xx upstream response is logged, never returned;
- a query string or fragment cannot swallow the fixed /models suffix;
- the Ollama branch only returns well-formed model names from /api/tags.

The tests run a real HTTP server on 127.0.0.1 to reproduce the scenario
end to end. No LLM is called.
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.blueprints import config_routes

SECRET = "INTERNAL-ONLY-SECRET-VALUE"


class _InternalService(BaseHTTPRequestHandler):
    """Stands in for a loopback-only service the caller cannot reach."""

    def do_GET(self):
        self.server.paths.append(self.path)
        if self.path.startswith('/api/tags'):
            body = json.dumps({"models": [
                {"name": "qwen3:14b"},
                {"name": "hf.co/user/model-GGUF:Q4_K_M"},
                {"name": f"{SECRET} with spaces and prose"},
                {"name": "<script>alert(1)</script>"},
                {"name": 42},
                "not-a-dict",
            ]}).encode()
            self.send_response(200)
        elif self.path.startswith('/plaintext'):
            body = f"{SECRET}=sk-xxxxxxxx".encode()
            self.send_response(200)
        else:
            body = f"access denied. {SECRET}=sk-xxxxxxxx".encode()
            self.send_response(500)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def internal():
    server = HTTPServer(('127.0.0.1', 0), _InternalService)
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint())
    with app.test_client() as c:
        yield c


def _base(server):
    return f"http://127.0.0.1:{server.server_port}"


def test_openai_error_body_is_not_reflected(client, internal):
    response = client.post('/api/models', json={
        'provider': 'openai',
        'api_endpoint': f"{_base(internal)}/v1/chat/completions",
    })

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['status'] == 'openai_error'
    assert 'HTTP 500' in payload['error']
    assert SECRET not in json.dumps(payload)
    assert internal.paths == ['/v1/models']


def test_openai_error_body_goes_to_server_log(client, internal, caplog):
    with caplog.at_level('WARNING', logger='config_routes'):
        client.post('/api/models', json={
            'provider': 'openai',
            'api_endpoint': f"{_base(internal)}/v1/chat/completions",
        })

    assert SECRET in caplog.text


def test_openai_non_json_200_is_not_reflected(client, internal):
    response = client.get(
        '/api/models',
        query_string={'provider': 'openai', 'api_endpoint': f"{_base(internal)}/plaintext"},
    )

    assert SECRET not in response.get_data(as_text=True)


@pytest.mark.parametrize('suffix', ['?x=', '#frag', '?a=b#c'])
def test_query_or_fragment_cannot_swallow_models_suffix(client, internal, suffix):
    response = client.post('/api/models', json={
        'provider': 'openai',
        'api_endpoint': f"{_base(internal)}/v1{suffix}",
    })

    assert response.status_code == 200
    assert internal.paths == ['/v1/models']
    assert response.get_json()['endpoint'] == f"{_base(internal)}/v1"


def test_ollama_returns_only_well_formed_model_names(client, internal):
    response = client.get(
        '/api/models',
        query_string={'provider': 'ollama', 'api_endpoint': _base(internal)},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['models'] == ['qwen3:14b', 'hf.co/user/model-GGUF:Q4_K_M']
    assert SECRET not in json.dumps(payload)
    assert '<script>' not in json.dumps(payload)


@pytest.mark.parametrize('name, expected', [
    ('llama3.1:8b', True),
    ('meta-llama/llama-3.1-8b-instruct:free', True),
    ('lmstudio-community/Meta-Llama-3-8B-Instruct-GGUF', True),
    ('', False),
    ('has space', False),
    ('-leading-dash', False),
    ('x' * 201, False),
    (None, False),
    (7, False),
])
def test_is_model_name(name, expected):
    assert config_routes._is_model_name(name) is expected


@pytest.mark.parametrize('url, expected', [
    ('http://h:1/v1', 'http://h:1/v1'),
    ('http://h:1/v1?x=', 'http://h:1/v1'),
    ('http://h:1/v1#f', 'http://h:1/v1'),
    ('http://h:1/v1?a=b#c', 'http://h:1/v1'),
])
def test_strip_query_and_fragment(url, expected):
    assert config_routes._strip_query_and_fragment(url) == expected


# --- names with unusual characters ---------------------------------------------

UNUSUAL_NAMES = ['GPT 4o (Azure)', 'Mistral Small 24B', '通义千问 [v2]', '~local']


@pytest.fixture
def list_models(client, monkeypatch):
    class _Answer:
        status_code = 200
        text = ''

        @staticmethod
        def json():
            return {'data': [{'id': name} for name in [*UNUSUAL_NAMES, 'plain', 'a\nb', ' ']]}

    monkeypatch.setattr(config_routes.requests, 'get', lambda *a, **k: _Answer())
    monkeypatch.setattr(config_routes._config, 'LLM_ENDPOINT_ALLOWLIST', ())
    monkeypatch.setattr(config_routes._config, 'ALLOWED_HOSTS', '')

    def ask(host):
        monkeypatch.setattr(config_routes._config, 'HOST', host)
        return set(client.post('/api/models', json={
            'provider': 'openai', 'api_endpoint': 'http://192.168.1.9:1234/v1',
        }).get_json()['model_names'])
    return ask


def test_unusual_model_names_are_listed_on_a_local_install(list_models):
    assert list_models('127.0.0.1') == {*UNUSUAL_NAMES, 'plain'}


def test_unusual_model_names_need_a_trusted_server_when_others_can_ask(
        list_models, monkeypatch, caplog):
    assert list_models('0.0.0.0') == {'plain'}
    assert 'LLM_ENDPOINT_ALLOWLIST' in caplog.text and 'Mistral' not in caplog.text
    monkeypatch.setattr(config_routes._config, 'LLM_ENDPOINT_ALLOWLIST', ('192.168.1.9',))
    assert list_models('0.0.0.0') == {*UNUSUAL_NAMES, 'plain'}
