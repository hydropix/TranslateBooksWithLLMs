"""
The speech routes read the file they are given and hand its text to a speech
service, so they accept a plain name from the output folder and nothing else.
No speech engine is started here.
"""
import sys
import threading
from pathlib import Path

import pytest
from flask import Flask

from src.api.blueprints import tts_routes
from src.api.services.file_service import FileService
from src.api.services.path_validator import PathValidator
from src.core.job import JobConfig, JobConfigError
from src.utils.security import is_within_directory

UNC = '\\\\attacker.example\\share\\x.txt'


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    (out / 'uploads').mkdir(parents=True)
    (out / 'voice_prompts').mkdir()
    (out / 'book.txt').write_text('hello', encoding='utf-8')
    (out / 'uploads' / 'up.txt').write_text('hello', encoding='utf-8')
    (out / 'voice_prompts' / 'me.wav').write_bytes(b'RIFF')
    (tmp_path / 'secret.txt').write_text('SECRET', encoding='utf-8')
    (tmp_path / 'secret.wav').write_bytes(b'RIFF')

    started = []
    done = threading.Event()

    async def fake_tts(translated_filepath, tts_config, **_kwargs):
        started.append((translated_filepath, tts_config))
        done.set()
        return True, 'ok', None

    class _Socket:
        def emit(self, *args, **kwargs):
            pass

    monkeypatch.setattr(tts_routes, 'generate_tts_for_translation', fake_tts)
    app = Flask(__name__)
    app.register_blueprint(tts_routes.create_tts_blueprint(str(out), _Socket()))
    return app.test_client(), tmp_path, out, started, done


@pytest.mark.parametrize('name', [
    '../secret.txt', '..\\secret.txt', 'uploads/../../secret.txt', '{abs}', '{abs_posix}',
    UNC, '//attacker.example/share/x.txt', '..', 7, ['book.txt'],
])
def test_generate_refuses_anything_but_a_plain_name(sandbox, name):
    client, root, _out, started, _done = sandbox
    if isinstance(name, str):
        name = name.replace('{abs}', str(root / 'secret.txt')).replace(
            '{abs_posix}', (root / 'secret.txt').as_posix())

    response = client.post('/api/tts/generate', json={'filename': name})

    assert response.status_code in (400, 404)
    assert started == []
    assert sorted(p.name for p in root.iterdir()) == ['out', 'secret.txt', 'secret.wav']


@pytest.mark.parametrize('name', ['book.txt', 'up.txt'])
def test_generate_still_accepts_listed_files(sandbox, name):
    client, _root, _out, started, done = sandbox
    assert client.post('/api/tts/generate', json={'filename': name}).status_code == 200
    assert done.wait(5)
    assert Path(started[0][0]).name == name


def test_existence_outside_the_folder_is_not_revealed(sandbox):
    client, _root, _out, _started, _done = sandbox
    present = client.post('/api/tts/generate', json={'filename': '../secret.txt'})
    absent = client.post('/api/tts/generate', json={'filename': '../nothing.txt'})
    assert (present.status_code, present.get_json()) == (absent.status_code, absent.get_json())


def test_voice_prompt_is_confined_to_uploaded_prompts(sandbox):
    client, root, out, started, done = sandbox
    for field, value in [
        ('tts_voice_prompt_path', str(root / 'secret.wav')),
        ('tts_voice_prompt_path', str(out / 'voice_prompts' / '..' / '..' / 'secret.wav')),
        ('tts_voice_prompt_path', UNC),
        ('tts_voice', str(root / 'secret.wav')),
        ('tts_voice', UNC),
    ]:
        response = client.post('/api/tts/generate', json={'filename': 'book.txt', field: value})
        assert response.status_code == 400, (field, value)
    assert started == []

    # What the web UI sends: the absolute path returned by the upload route.
    prompt = str(out / 'voice_prompts' / 'me.wav')
    response = client.post('/api/tts/generate', json={
        'filename': 'book.txt', 'tts_voice': 'fr-FR-DeniseNeural', 'tts_voice_prompt_path': prompt})
    assert response.status_code == 200
    assert done.wait(5)
    assert started[0][1].voice_prompt_path == prompt


def test_operator_voice_prompt_is_accepted(tmp_path, monkeypatch):
    configured = str(tmp_path / 'elsewhere' / 'voice.wav')
    monkeypatch.setattr('src.tts.tts_config.TTS_VOICE_PROMPT_PATH', configured)
    assert PathValidator.validate_tts_voice('', configured, tmp_path / 'out') is None


def _job_request(**extra):
    return {
        'text': 'hello', 'source_language': 'English', 'target_language': 'French',
        'model': 'm', 'llm_provider': 'ollama', 'output_filename': 'o.txt', 'file_type': 'txt',
        'llm_api_endpoint': 'http://localhost:11434/api/generate', 'tts_enabled': True, **extra,
    }


def test_translation_job_applies_the_same_voice_rule(sandbox):
    _client, root, out, _started, _done = sandbox

    def build(**extra):
        return JobConfig.from_web_request(
            _job_request(**extra), output_dir=str(out), uploads_dir=out / 'uploads')

    with pytest.raises(JobConfigError):
        build(tts_voice_prompt_path=str(root / 'secret.wav'))
    with pytest.raises(JobConfigError):
        build(tts_voice=str(root / 'secret.wav'))
    assert build(tts_voice='fr-FR-DeniseNeural').tts['voice'] == 'fr-FR-DeniseNeural'


def test_resumed_job_applies_the_same_voice_rule(sandbox, monkeypatch):
    """A job stored before the rule existed resumes with the configured voice."""
    _client, root, out, _started, _done = sandbox
    monkeypatch.setattr('src.tts.tts_config.TTS_VOICE_PROMPT_PATH', '')
    monkeypatch.setattr('src.tts.tts_config.TTS_VOICE', '')

    def resume(origin='web', **tts):
        stored = JobConfig.from_web_request(
            _job_request(), output_dir=str(out), uploads_dir=out / 'uploads').to_persisted()
        stored['tts_config'].update(tts)
        stored['origin'] = origin
        return JobConfig.from_checkpoint(stored, output_dir=str(out)).tts

    outside = str(root / 'secret.wav')
    assert resume(voice_prompt_path=outside)['voice_prompt_path'] == ''
    assert resume(voice_prompt_path=UNC)['voice_prompt_path'] == ''
    assert resume(voice=outside)['voice'] == ''
    # What a normal job stores is kept, and the command line may use any file.
    uploaded = str(out / 'voice_prompts' / 'me.wav')
    assert resume(voice_prompt_path=uploaded, rate='+5%')['voice_prompt_path'] == uploaded
    assert resume(voice='fr-FR-DeniseNeural')['voice'] == 'fr-FR-DeniseNeural'
    assert resume(origin='cli', voice_prompt_path=outside)['voice_prompt_path'] == outside


@pytest.mark.parametrize('name', ['../../secret.txt', '..', '', None, UNC, 'uploads/up.txt'])
def test_file_service_never_leaves_its_folder(sandbox, name):
    """The check sits in the service, so a new route cannot forget it."""
    _client, root, out, _started, _done = sandbox
    service = FileService(str(out))
    assert service.find_file(name) is None
    assert service.delete_file(name) is False
    assert (root / 'secret.txt').exists()


@pytest.mark.skipif(sys.platform != 'win32', reason='network paths are a Windows notion')
def test_network_path_is_refused_without_being_resolved(tmp_path, monkeypatch):
    resolved = []
    original = Path.resolve

    def spy(self, *args, **kwargs):
        resolved.append(str(self))
        return original(self, *args, **kwargs) if 'attacker' not in str(self) else self

    monkeypatch.setattr(Path, 'resolve', spy)
    for path in (UNC, UNC.replace('\\', '/'), '\\\\?\\UNC\\attacker.example\\share\\x.txt'):
        assert is_within_directory(path, tmp_path) is False
        assert PathValidator.validate_upload_path(path, tmp_path)[0] is None
    assert not [p for p in resolved if 'attacker' in p]
