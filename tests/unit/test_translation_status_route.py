"""GET /api/translation/<id>: what the UI needs to rebuild a finished job."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from flask import Flask

from src.api.blueprints.translation_routes import create_translation_blueprint
from src.api.handlers import WebJobSinks
from src.api.translation_state import TranslationStateManager

JOB_ID = 'trans_1_abcdef'


@pytest.fixture
def server(tmp_path):
    state = TranslationStateManager(checkpoint_manager=MagicMock())
    state.create_translation(JOB_ID, {'output_filename': 'book (French).txt'})
    app = Flask(__name__)
    app.register_blueprint(create_translation_blueprint(
        state, lambda *args, **kwargs: None, str(tmp_path)))
    return state, app.test_client()


def _sinks(state, tmp_path):
    return WebJobSinks(JOB_ID, state, MagicMock()), SimpleNamespace(
        output_path=str(tmp_path / 'book (French).txt'), output_filename='book (French).txt')


def test_logs_are_sent_by_default_and_left_out_on_request(server):
    state, client = server
    state.set_translation_field(JOB_ID, 'logs', [f'line {i}' for i in range(150)])

    assert client.get(f'/api/translation/{JOB_ID}').json['logs'] == [f'line {i}' for i in range(50, 150)]

    slim = client.get(f'/api/translation/{JOB_ID}?logs=0').json
    assert 'logs' not in slim
    assert slim['config'] == {'output_filename': 'book (French).txt'}


@pytest.mark.parametrize('refuse, code', [
    (lambda sinks, job: sinks.job_access_refused(job, 'bad key'), 'provider_access'),
    (lambda sinks, job: sinks.job_rate_limited(job, 'slow down'), None),
])
def test_paused_job_keeps_its_error_code(server, tmp_path, refuse, code):
    state, client = server
    sinks, job = _sinks(state, tmp_path)

    refuse(sinks, job)

    status = client.get(f'/api/translation/{JOB_ID}').json
    assert status['status'] == 'rate_limited'
    assert status['error_code'] == code


def test_nothing_translated_code_is_returned(server):
    state, client = server
    state.set_translation_field(JOB_ID, 'error_code', 'nothing_translated')

    assert client.get(f'/api/translation/{JOB_ID}').json['error_code'] == 'nothing_translated'
