"""
POST /api/settings must not be a way to read what the server stores.

The settings go into .env, which python-dotenv re-reads, and several of them
come back through GET /api/settings or are sent to the webhook. These tests run
the real save + reload cycle on a temporary .env. Every key here is fake.
"""
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from dotenv import dotenv_values
from flask import Flask

import src.config as config
from src.api.blueprints import config_routes
from src.utils import env_values
from src.utils.webhook_secrets import same_origin

FAKE_KEY = "FAKE-openai-key-0123456789"
FAKE_TOKEN = "FAKE-webhook-token"


@pytest.fixture
def server(tmp_path, monkeypatch):
    """(client, env_file) on a scratch .env, with os.environ and config restored after."""
    env_file = tmp_path / '.env'
    saved_env = dict(os.environ)
    saved_config = {attr: getattr(config, attr) for attr, _, _ in config._RELOADABLE_ENV_SETTINGS}
    saved_config['API_ENDPOINT'] = config.API_ENDPOINT
    for _attr, name, _default in config._RELOADABLE_ENV_SETTINGS:
        os.environ.pop(name, None)
    monkeypatch.setattr(config, '_env_file', env_file)
    monkeypatch.setattr(config_routes, 'get_config_path', lambda: str(tmp_path))
    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint())
    try:
        yield app.test_client(), env_file
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        for attr, value in saved_config.items():
            setattr(config, attr, value)


@pytest.fixture
def webhook():
    """A local webhook receiver; `calls` holds (path, headers, body)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode()
            self.server.calls.append((self.path, dict(self.headers), body))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = HTTPServer(('127.0.0.1', 0), Handler)
    httpd.calls = []
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def _write(env_file, text):
    env_file.write_text(text, encoding='utf-8')
    config.reload_config()


def _everything_readable(client):
    return client.get('/api/settings').get_data(as_text=True) + \
        client.get('/api/config').get_data(as_text=True)


# --- ${NAME} ----------------------------------------------------------------

@pytest.mark.parametrize('field', [
    'DEFAULT_MODEL', 'OPENAI_API_ENDPOINT', 'OUTPUT_FILENAME_PATTERN', 'GEMINI_MODEL',
    'NOTIFY_WEBHOOK_URL', 'NOTIFY_WEBHOOK_HEADERS', 'NOTIFY_WEBHOOK_PAYLOAD', 'POE_API_KEY',
])
@pytest.mark.parametrize('reference', ['${OPENAI_API_KEY}', '${NOPE:-x}'])
def test_env_reference_is_refused(server, field, reference):
    client, env_file = server
    _write(env_file, f"OPENAI_API_KEY={FAKE_KEY}\n")
    before = env_file.read_text(encoding='utf-8')
    value = f"http://localhost:1/{reference}" if 'ENDPOINT' in field or 'URL' in field else reference

    response = client.post('/api/settings', json={field: value})

    assert response.status_code == 400
    assert response.get_json()['error_code'] == 'env_reference_rejected'
    assert env_file.read_text(encoding='utf-8') == before
    assert FAKE_KEY not in _everything_readable(client)


def test_model_setting_cannot_return_a_stored_key(server):
    client, env_file = server
    _write(env_file, f"OPENAI_API_KEY={FAKE_KEY}\n")
    client.post('/api/settings', json={'DEFAULT_MODEL': '${OPENAI_API_KEY}'})
    assert FAKE_KEY not in _everything_readable(client)


def test_webhook_cannot_receive_a_stored_key(server, webhook):
    client, env_file = server
    _write(env_file, f"OPENAI_API_KEY={FAKE_KEY}\n")
    client.post('/api/settings', json={
        'NOTIFY_WEBHOOK_URL': f'http://127.0.0.1:{webhook.server_port}/${{OPENAI_API_KEY}}'})
    client.post('/api/notifications/test', json={})
    assert FAKE_KEY not in repr(webhook.calls)


def test_reference_already_in_env_is_not_served(server, webhook, caplog):
    """Upgrading must also neutralise a value stored by an older version."""
    client, env_file = server
    _write(env_file, (
        f"OPENAI_API_KEY={FAKE_KEY}\n"
        "GEMINI_MODEL=${OPENAI_API_KEY}\n"
        "DEFAULT_MODEL=x-${GEMINI_MODEL}\n"
        f"NOTIFY_WEBHOOK_URL='http://127.0.0.1:{webhook.server_port}/${{OPENAI_API_KEY}}'\n"
    ))
    client.post('/api/notifications/test', json={})

    assert webhook.calls == []
    assert FAKE_KEY not in _everything_readable(client)
    assert config.OPENAI_API_KEY == FAKE_KEY
    assert 'DEFAULT_MODEL' in caplog.text and FAKE_KEY not in caplog.text


def test_operator_references_keep_working(server, monkeypatch):
    """A hand-written .env may still build values from the environment."""
    client, env_file = server
    monkeypatch.setenv('MY_FAKE_KEY', FAKE_KEY)
    monkeypatch.setenv('GPU_BOX', '192.168.1.50')
    monkeypatch.setenv('NTFY_TOKEN', FAKE_TOKEN)
    _write(env_file, (
        "OPENAI_API_KEY=${MY_FAKE_KEY}\n"
        "OLLAMA_API_ENDPOINT=http://${GPU_BOX}:11434/api/generate\n"
        "DEFAULT_MODEL=${MISSING:-qwen3:14b}\n"
        "NOTIFY_WEBHOOK_HEADERS='{\"Authorization\": \"Bearer ${NTFY_TOKEN}\"}'\n"
    ))
    assert config.OPENAI_API_KEY == FAKE_KEY
    assert config.OLLAMA_API_ENDPOINT == 'http://192.168.1.50:11434/api/generate'
    assert config.DEFAULT_MODEL == 'qwen3:14b'
    assert FAKE_TOKEN in config.NOTIFY_WEBHOOK_HEADERS

    # An unrelated save leaves those lines alone.
    assert client.post('/api/settings', json={'GEMINI_MODEL': 'm'}).status_code == 200
    assert '${MY_FAKE_KEY}' in env_file.read_text(encoding='utf-8')
    assert config.OPENAI_API_KEY == FAKE_KEY


@pytest.mark.parametrize('extra, reference, secret', [
    ("NOTIFY_WEBHOOK_HEADERS='{\"Authorization\": \"Bearer FAKE-webhook-token\"}'\n",
     'NOTIFY_WEBHOOK_HEADERS', FAKE_TOKEN),
    ('', 'ANTHROPIC_API_KEY', 'FAKE-anthropic'),
    ('', 'SOME_SERVICE_SECRET', 'FAKE-service'),
    ('', 'QUEUE_LOCATION', 'FAKE-queue-pw'),
    ('OPENAI_API_KEY=FAKE-short\n', 'OPENAI_API_KEY', 'FAKE-short'),
    ('GEMINI_MODEL=${SOME_SERVICE_SECRET}\n', 'GEMINI_MODEL', 'FAKE-service'),
    ('GEMINI_MODEL=${SOME_SERVICE_SECRET}\nPOE_MODEL=${GEMINI_MODEL}\nGEMINI_MODEL=m\n',
     'POE_MODEL', 'FAKE-service'),
])
def test_no_secret_is_served_through_an_old_reference(
        server, monkeypatch, caplog, extra, reference, secret):
    client, env_file = server
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'FAKE-anthropic')
    monkeypatch.setenv('SOME_SERVICE_SECRET', 'FAKE-service')
    monkeypatch.setenv('QUEUE_LOCATION', 'amqp://user:FAKE-queue-pw@queue/')
    _write(env_file, f"{extra}DEFAULT_MODEL=${{{reference}}}\n")

    assert secret not in _everything_readable(client)
    assert config.DEFAULT_MODEL == 'qwen3:14b'
    assert secret not in caplog.text


def test_replaced_key_is_not_served_through_an_old_reference(server):
    client, env_file = server
    _write(env_file, f"DEFAULT_MODEL=${{OPENAI_API_KEY}}\nOPENAI_API_KEY={FAKE_KEY}\n")
    client.post('/api/settings', json={'OPENAI_API_KEY': 'FAKE-new-openai-key-987654'})
    assert FAKE_KEY not in _everything_readable(client)


def test_process_value_is_kept_when_env_file_holds_an_old_reference(server, monkeypatch):
    """At startup the process environment wins over .env, so its value is clean."""
    _client, env_file = server
    env_file.write_text("DEFAULT_MODEL=${OPENAI_API_KEY}\n", encoding='utf-8')
    monkeypatch.setenv('DEFAULT_MODEL', 'from-docker')
    monkeypatch.setattr(config, '_PROCESS_ENV_NAMES', frozenset({'DEFAULT_MODEL'}))
    config._apply_reloadable_env_settings()
    assert config.DEFAULT_MODEL == 'from-docker'


def test_short_placeholder_key_does_not_reset_settings(server):
    _client, env_file = server
    _write(env_file, "OPENAI_API_KEY=lm-studio\nDEFAULT_MODEL=lm-studio-community/model\n")
    assert config.DEFAULT_MODEL == 'lm-studio-community/model'


# --- a value cannot absorb the following lines --------------------------------

@pytest.mark.parametrize('first, last', [
    ({'DEFAULT_MODEL': "'"}, {'POE_MODEL': "x'"}),
    ({'DEFAULT_MODEL': '"'}, {'POE_MODEL': 'x"'}),
])
def test_unbalanced_quote_cannot_absorb_keys(server, first, last):
    client, env_file = server
    _write(env_file, f"DEFAULT_MODEL=a\nMISTRAL_API_KEY={FAKE_KEY}\nPOE_MODEL=b\n")

    client.post('/api/settings', json={**first, **last})

    assert FAKE_KEY not in _everything_readable(client)
    stored = dotenv_values(env_file, interpolate=False)
    assert stored['MISTRAL_API_KEY'] == FAKE_KEY
    assert stored['DEFAULT_MODEL'] == first['DEFAULT_MODEL']
    assert stored['POE_MODEL'] == last['POE_MODEL']


@pytest.mark.parametrize('quoted', [False, True])
@pytest.mark.parametrize('value', [
    'qwen3:14b', "it's", '"quoted"', "'", '"', '\\', 'ends with \\', "\\'", 'a #b', ' padded ',
    '{"text": "hi #1", "path": "C:\\\\x"}', '''mix ' and " and \\n''', 'C:\\models\\a.gguf', '',
])
def test_written_value_reads_back_unchanged(value, quoted):
    line = f"A={env_values.format_env_value(value, quoted)}\nB='kept'\n"
    assert dotenv_values(stream=io.StringIO(line), interpolate=False) == {'A': value, 'B': 'kept'}


def test_control_characters_are_refused(server):
    client, env_file = server
    _write(env_file, "DEFAULT_MODEL=a\n")
    assert client.post('/api/settings', json={'DEFAULT_MODEL': 'a\x00b'}).status_code == 400
    assert env_file.read_text(encoding='utf-8') == "DEFAULT_MODEL=a\n"


# --- webhook secrets stay with their destination ------------------------------

def _with_webhook(env_file):
    _write(env_file, (
        "NOTIFY_WEBHOOK_URL='https://ntfy.example/hook/" + FAKE_TOKEN + "'\n"
        "NOTIFY_WEBHOOK_HEADERS='{\"Authorization\": \"Bearer " + FAKE_TOKEN + "\"}'\n"
    ))


def test_new_webhook_host_does_not_inherit_headers(server, webhook):
    client, env_file = server
    _with_webhook(env_file)

    response = client.post('/api/settings', json={
        'NOTIFY_WEBHOOK_URL': f'http://127.0.0.1:{webhook.server_port}/x'})
    client.post('/api/notifications/test', json={})

    assert response.status_code == 400
    assert response.get_json()['fields'] == ['NOTIFY_WEBHOOK_HEADERS']
    assert FAKE_TOKEN not in repr(webhook.calls)


def test_new_webhook_host_with_its_own_headers_is_accepted(server, webhook):
    client, env_file = server
    _with_webhook(env_file)
    response = client.post('/api/settings', json={
        'NOTIFY_WEBHOOK_URL': f'http://127.0.0.1:{webhook.server_port}/x',
        'NOTIFY_WEBHOOK_HEADERS': json.dumps({'X-Own': 'mine'})})
    assert response.status_code == 200
    assert client.post('/api/notifications/test', json={}).status_code == 200
    assert webhook.calls[0][1]['X-Own'] == 'mine'
    assert FAKE_TOKEN not in repr(webhook.calls)


@pytest.mark.parametrize('payload', [{'NOTIFY_WEBHOOK_URL': ''}, {'DEFAULT_MODEL': 'm'}])
def test_other_saves_with_stored_headers_still_work(server, payload):
    client, env_file = server
    _with_webhook(env_file)
    assert client.post('/api/settings', json=payload).status_code == 200


def test_ambiguous_host_gets_no_stored_secret(server):
    """urllib and requests disagree on the host of such a URL."""
    client, env_file = server
    _with_webhook(env_file)
    url = 'https://other.example\\@ntfy.example/hook/***'
    assert not same_origin(url, 'https://ntfy.example/hook/x')
    assert client.post('/api/settings', json={'NOTIFY_WEBHOOK_URL': url}).status_code == 400
    assert config.NOTIFY_WEBHOOK_URL == f'https://ntfy.example/hook/{FAKE_TOKEN}'
