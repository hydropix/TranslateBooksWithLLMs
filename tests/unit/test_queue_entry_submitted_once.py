"""One job per queue entry, however many browser tabs submit it.

Tabs of one browser share the saved queue, so after a reload several of them
submit the next file when a job ends. The book was translated, and billed,
twice.
"""
import threading

import pytest
from flask import Flask

from src.api.blueprints.translation_routes import create_translation_blueprint
from src.api.translation_state import TranslationStateManager


@pytest.fixture
def app(tmp_path):
    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    for name in ('one_book.txt', 'two_book.txt'):
        (uploads / name).write_text('Hello.', encoding='utf-8')
    state = TranslationStateManager(checkpoint_manager=object(), server_session_id='s')
    started = []
    flask_app = Flask(__name__)
    flask_app.started = started
    flask_app.state = state
    flask_app.on_start = lambda: None

    def start(translation_id, job):
        flask_app.on_start()
        started.append(translation_id)

    flask_app.register_blueprint(create_translation_blueprint(
        state, start, str(tmp_path)))
    flask_app.uploads = uploads
    return flask_app


def submit(app, name='one_book.txt', **overrides):
    body = {
        'file_path': str(app.uploads / name), 'file_type': 'txt',
        'source_language': 'English', 'target_language': 'French',
        'model': 'm', 'llm_provider': 'ollama',
        'llm_api_endpoint': 'http://localhost:11434/api/generate',
        'output_filename': 'out.txt', 'skip_if_submitted': True,
    }
    body.update(overrides)
    with app.test_client() as client:
        return client.post('/api/translate', json=body)


def finish(app, translation_id, status='completed'):
    app.state.set_translation_field(translation_id, 'status', status)


def test_simultaneous_submissions_start_one_job(app):
    barrier = threading.Barrier(8)
    answers = []

    def tab():
        barrier.wait()
        answers.append(submit(app).get_json())

    threads = [threading.Thread(target=tab) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(app.started) == 1
    assert {a['translation_id'] for a in answers} == set(app.started)
    assert sum(1 for a in answers if a.get('already_submitted')) == 7


def test_a_late_tab_gets_the_finished_job_back(app):
    submit(app)
    # The worker replaces the requested language with the detected one.
    app.state.set_translation_field(app.started[0], 'config', {
        **app.state.get_translation(app.started[0])['config'], 'source_language': 'German'})
    finish(app, app.started[0])
    assert submit(app).get_json()['already_submitted'] is True
    assert len(app.started) == 1


def test_other_settings_wait_for_the_running_job_then_start(app):
    submit(app)
    # A tab whose copy of the entry differs must not start a parallel run...
    assert submit(app, target_language='German').get_json()['already_submitted'] is True
    finish(app, app.started[0])
    # ...but asking for another language afterwards is a new request.
    assert 'already_submitted' not in submit(app, target_language='German').get_json()
    assert len(app.started) == 2


def test_a_new_upload_of_the_same_file_is_a_new_request(app):
    submit(app)
    submit(app, 'two_book.txt')
    assert len(app.started) == 2


def test_api_callers_may_repeat_a_request(app):
    submit(app, skip_if_submitted=None)
    submit(app, skip_if_submitted=None)
    assert len(app.started) == 2


def test_a_worker_that_cannot_start_leaves_the_entry_free(app):
    def fail():
        raise RuntimeError("can't start new thread")
    app.on_start = fail
    assert submit(app).status_code == 500
    app.on_start = lambda: None
    assert 'already_submitted' not in submit(app).get_json()
    assert len(app.started) == 1
