"""
A request may point the application at a private address. On an instance other
machines can reach, what that address answers must not come back to the caller,
whether through the model list, an error message or the job log.

A real HTTP server on 127.0.0.1 plays the internal service. No LLM is called.
"""
import asyncio
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from flask import Flask

import src.config as config
from src.api.blueprints import config_routes, custom_instruction_routes, glossary_routes
from src.core.glossary.store import GlossaryStore
from src.core.llm import upstream_detail
from src.core.llm.exceptions import ContextOverflowError, RateLimitError
from src.core.llm.factory import create_llm_provider
from src.core.llm.policy import RetryPolicy

SECRET = "INTERNAL-ONLY-VALUE"
FAST = RetryPolicy(max_attempts=1, base_delay=0)


class _Internal(BaseHTTPRequestHandler):
    def _answer(self):
        length = int(self.headers.get('Content-Length', 0))
        if length:
            self.rfile.read(length)
        status, body = self.server.answer
        data = body.encode()
        self.send_response(status)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


@pytest.fixture
def internal():
    server = HTTPServer(('127.0.0.1', 0), _Internal)
    server.answer = (500, SECRET)
    server.url = f'http://127.0.0.1:{server.server_port}'
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def banner_port():
    """A non-HTTP service greeting with its own banner."""
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(5)

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.recv(4096)
            conn.sendall(f'{SECRET} 1.0\r\n\r\n'.encode())
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


@pytest.fixture
def exposed(monkeypatch):
    monkeypatch.setattr(config, 'HOST', '0.0.0.0')
    monkeypatch.setattr(config, 'ALLOWED_HOSTS', '')
    monkeypatch.setattr(config, 'LLM_ENDPOINT_ALLOWLIST', ())
    monkeypatch.setattr(config, 'OPENAI_API_KEY', '')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setenv('DEFAULT_MODEL', 'm')


def _run(provider_type, url):
    """One request; returns everything the caller could see."""
    seen = []
    path = '/api/chat' if provider_type == 'ollama' else '/v1/chat/completions'
    provider = create_llm_provider(
        provider_type, model='llama3', api_endpoint=url + path, api_key='',
        retry_policy=FAST, log_callback=lambda event, message: seen.append(message))

    async def go():
        try:
            return await provider.generate('hello')
        finally:
            await provider.close()

    try:
        asyncio.run(go())
    except (RateLimitError, ContextOverflowError) as e:
        seen.append(str(e))
    return '\n'.join(seen)


ANSWERS = [
    (500, SECRET),
    (404, json.dumps({'error': SECRET})),
    (400, json.dumps({'error': {'message': f'context length {SECRET}'}})),
    (429, json.dumps({'message': SECRET})),
    (200, json.dumps({'secret': SECRET})),
    (200, json.dumps({'error': {'message': SECRET}})),
]


@pytest.mark.parametrize('answer', ANSWERS)
@pytest.mark.parametrize('provider_type', ['openai', 'ollama'])
def test_job_messages_do_not_quote_the_server(exposed, internal, provider_type, answer):
    internal.answer = answer
    assert SECRET not in _run(provider_type, internal.url)


@pytest.mark.parametrize('provider_type', ['openai', 'ollama'])
def test_non_http_banner_is_not_quoted(exposed, banner_port, provider_type):
    assert SECRET not in _run(provider_type, f'http://127.0.0.1:{banner_port}')


def test_full_text_goes_to_the_server_log(exposed, internal, caplog):
    seen = _run('openai', internal.url)
    assert 'HTTP 500' in seen and 'application log' in seen
    assert SECRET in caplog.text


def test_common_causes_keep_a_clear_message(exposed, internal):
    internal.answer = (500, json.dumps(
        {'error': f'model requires more system memory (9 GiB) {SECRET}'}))
    seen = _run('openai', internal.url)
    assert 'not enough memory to load the model' in seen
    assert SECRET not in seen


def test_local_instance_keeps_full_messages(internal, monkeypatch):
    monkeypatch.setattr(config, 'HOST', '127.0.0.1')
    monkeypatch.setattr(config, 'ALLOWED_HOSTS', '')
    assert SECRET in _run('openai', internal.url)


def test_operator_choice_keeps_full_messages(exposed, internal, monkeypatch):
    monkeypatch.setenv('API_ENDPOINT', internal.url + '/api/generate')
    assert SECRET in _run('ollama', internal.url)
    monkeypatch.delenv('API_ENDPOINT')
    assert SECRET not in _run('ollama', internal.url)
    monkeypatch.setattr(config, 'LLM_ENDPOINT_ALLOWLIST', ('127.0.0.1',))
    assert SECRET in _run('ollama', internal.url)


def test_endpoint_saved_from_the_web_ui_is_not_an_operator_choice(exposed, monkeypatch):
    monkeypatch.delenv('API_ENDPOINT', raising=False)
    monkeypatch.setattr(config, 'OPENAI_API_ENDPOINT', 'http://10.0.0.9/v1/chat/completions')
    monkeypatch.setenv('OPENAI_API_ENDPOINT', 'http://10.0.0.9/v1/chat/completions')
    assert not upstream_detail.may_show_upstream_text('http://10.0.0.9/v1/chat/completions')


def test_public_providers_keep_full_messages(exposed):
    assert upstream_detail.may_show_upstream_text('https://api.openai.com/v1/chat/completions')
    assert not upstream_detail.may_show_upstream_text('https://api.openai.com.evil.example/v1')
    assert not upstream_detail.may_show_upstream_text('https://api.openai.com\\@10.0.0.9/v1')


@pytest.mark.parametrize('host, allowed, expected', [
    ('127.0.0.1', '', False), ('localhost', '', False), ('::1', '', False),
    ('0.0.0.0', '', True), ('192.168.1.2', '', True),
    ('127.0.0.1', 'translate.example.com', True),  # behind a reverse proxy
])
def test_reachable_from_other_machines(monkeypatch, host, allowed, expected):
    monkeypatch.setattr(config, 'HOST', host)
    monkeypatch.setattr(config, 'ALLOWED_HOSTS', allowed)
    assert upstream_detail.reachable_from_other_machines() is expected


# --- routes -------------------------------------------------------------------

@pytest.fixture
def client(exposed, tmp_path):
    store = GlossaryStore(str(tmp_path / 'g.db'))
    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint())
    app.register_blueprint(glossary_routes.create_glossary_blueprint(store))
    app.register_blueprint(custom_instruction_routes.create_custom_instruction_blueprint())
    return app.test_client()


def _models(client, url):
    return client.post('/api/models', json={'provider': 'openai', 'api_endpoint': url + '/v1'})


def test_model_list_returns_only_model_names(client, internal):
    internal.answer = (200, json.dumps({'data': [
        {'id': 'qwen3:14b', 'owned_by': 'library'},
        {'id': f'{SECRET} as free text', 'owned_by': 'x'},
        {'id': 'ok-model', 'owned_by': f'{SECRET} in the owner'},
        {'id': '/models/My Model (Q4).gguf', 'owned_by': 'llamacpp'},
        {'id': {'nested': SECRET}}, {'id': None}, SECRET,
    ]}))
    payload = _models(client, internal.url).get_json()
    assert payload['status'] == 'openai_connected'
    assert set(payload['model_names']) == {'qwen3:14b', 'ok-model', '/models/My Model (Q4).gguf'}
    assert SECRET not in json.dumps(payload)


@pytest.mark.parametrize('body', [json.dumps([SECRET]), json.dumps({'data': SECRET}),
                                  json.dumps({'data': {SECRET: 1}})])
def test_model_list_of_another_shape_is_an_error(client, internal, body):
    internal.answer = (200, body)
    response = _models(client, internal.url)
    assert response.get_json()['status'] == 'openai_error'
    assert SECRET not in response.get_data(as_text=True)


def test_model_list_does_not_quote_a_banner(client, banner_port):
    response = _models(client, f'http://127.0.0.1:{banner_port}')
    assert response.get_json()['status'] == 'openai_error'
    assert SECRET not in response.get_data(as_text=True)


@pytest.mark.parametrize('status', [429, 400, 500])
def test_glossary_suggestion_error(client, internal, monkeypatch, status):
    monkeypatch.setattr('src.config.MAX_TRANSLATION_ATTEMPTS', 1)
    monkeypatch.setattr('src.config.RETRY_BASE_DELAY', 0)
    internal.answer = (status, json.dumps({'error': {'message': f'context length {SECRET}'}}))
    gid = client.post('/api/glossaries', json={'name': 'g'}).get_json()
    gid = gid.get('id') or gid['glossary']['id']
    response = client.post(f'/api/glossaries/{gid}/suggest-terms', json={
        'text': 'Alice met Bob.', 'provider': 'ollama', 'model': 'llama3',
        'api_endpoint': internal.url + '/api/chat'})
    assert response.status_code in (200, 429, 500)
    assert SECRET not in response.get_data(as_text=True)


@pytest.mark.parametrize('stream', ['', '1'])
def test_style_extraction_error(client, internal, stream):
    internal.answer = (429, json.dumps({'error': SECRET}))
    response = client.post('/api/custom-instructions/extract-style', data={
        'files': (io.BytesIO(b'Some prose. ' * 200), 'a.txt'),
        'mode': 'source', 'provider': 'ollama', 'model': 'llama3', 'stream': stream,
        'api_endpoint': internal.url + '/api/chat'}, content_type='multipart/form-data')
    text = response.get_data(as_text=True)
    assert 'rate' in text.lower() or 'HTTP 429' in text
    assert SECRET not in text
