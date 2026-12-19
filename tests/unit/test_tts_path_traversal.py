"""TTS source filenames must stay inside the translated-files directory.

POST /api/tts/generate used to pass its ``filename`` straight to
FileService.find_file(). A caller with the API token could therefore use
``../`` or an absolute path to read a .txt/.srt/.epub outside the output
directory and write the generated ``*_audio.*`` file beside it.
"""

import os

import pytest
from flask import Flask

from src.api.blueprints import tts_routes


class _SocketStub:
    def emit(self, *_args, **_kwargs):
        pass


class _ThreadSpy:
    created = []

    def __init__(self, target=None, args=(), daemon=None, **_kwargs):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        _ThreadSpy.created.append(self)

    def start(self):
        self.started = True


@pytest.fixture
def tts_app(tmp_path, monkeypatch):
    out = tmp_path / 'translated_files'
    (out / 'uploads').mkdir(parents=True)
    app = Flask(__name__)
    app.register_blueprint(tts_routes.create_tts_blueprint(str(out), _SocketStub()))
    _ThreadSpy.created = []
    monkeypatch.setattr(tts_routes.threading, 'Thread', _ThreadSpy)
    return app.test_client(), out, tmp_path


def _post_tts(client, filename):
    return client.post('/api/tts/generate', json={
        'filename': filename,
        'target_language': 'English',
        'tts_provider': 'edge-tts',
    })


@pytest.mark.parametrize('filename', [
    '../outside.txt',
    '..\\outside.txt',
    'nested/inside.txt',
    '/etc/hosts',
    'C:\\Windows\\System32\\drivers\\etc\\hosts',
])
def test_tts_rejects_non_basename_filenames(tts_app, filename):
    client, _out, tmp_path = tts_app
    (tmp_path / 'outside.txt').write_text('outside', encoding='utf-8')

    response = _post_tts(client, filename)

    assert response.status_code == 400
    assert 'Invalid filename' in response.get_json()['error']
    assert _ThreadSpy.created == []


def test_tts_rejects_absolute_path_to_existing_file_outside(tts_app):
    client, _out, tmp_path = tts_app
    outside = tmp_path / 'outside.txt'
    outside.write_text('outside', encoding='utf-8')

    response = _post_tts(client, str(outside))

    assert response.status_code == 400
    assert _ThreadSpy.created == []


def test_tts_rejects_symlink_escaping_output_directory(tts_app):
    client, out, tmp_path = tts_app
    outside = tmp_path / 'outside.txt'
    outside.write_text('outside', encoding='utf-8')
    try:
        os.symlink(outside, out / 'linked.txt')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks need privileges on this host')

    response = _post_tts(client, 'linked.txt')

    assert response.status_code == 403
    assert _ThreadSpy.created == []


def test_tts_rejects_non_string_filename(tts_app):
    client, _out, _tmp_path = tts_app

    response = _post_tts(client, ['outside.txt'])

    assert response.status_code == 400
    assert _ThreadSpy.created == []


def test_tts_accepts_basename_in_output_directory(tts_app):
    client, out, _tmp_path = tts_app
    source = out / 'book.txt'
    source.write_text('Hello world', encoding='utf-8')

    response = _post_tts(client, 'book.txt')

    assert response.status_code == 200
    assert response.get_json()['success'] is True
    assert len(_ThreadSpy.created) == 1
    assert _ThreadSpy.created[0].started is True
    assert _ThreadSpy.created[0].args[1] == str(source)


def test_tts_accepts_basename_in_uploads_directory(tts_app):
    client, out, _tmp_path = tts_app
    source = out / 'uploads' / 'uploaded.txt'
    source.write_text('Hello world', encoding='utf-8')

    response = _post_tts(client, 'uploaded.txt')

    assert response.status_code == 200
    assert len(_ThreadSpy.created) == 1
    assert _ThreadSpy.created[0].args[1] == str(source)


def test_tts_reports_missing_basename_as_not_found(tts_app):
    client, _out, _tmp_path = tts_app

    response = _post_tts(client, 'missing.txt')

    assert response.status_code == 404
    assert _ThreadSpy.created == []
