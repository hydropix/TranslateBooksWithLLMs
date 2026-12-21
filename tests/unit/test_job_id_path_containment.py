"""
Job ids name directories under data/uploads, and several of them arrive as a
URL path segment (DELETE /api/checkpoint/<id>, resume, interrupt, status).
Before the fix, DELETE /api/checkpoint/.. ran shutil.rmtree on data/, and on
Windows '..\\..' or an absolute 'C:\\...' id let the caller delete any
directory.

These tests pin the rule: only a plain id ([A-Za-z0-9_-], 128 chars max) ever
becomes a path, at the route and inside CheckpointManager. Everything runs in
a pytest tmp_path sandbox.
"""
import sys
from pathlib import Path
from urllib.parse import quote

import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.persistence.checkpoint_manager import CheckpointManager
from src.utils.security import SecurityError, is_valid_job_id

VALID_IDS = ['trans_1734790000000_a1b2c3', 'trans_1734790000000', 'cli_1a2b3c4d', 'job_123', 'A-b_9']

INVALID_IDS = [
    '', ' ', '.', '..', '...', 'a.b',
    '../x', 'a/b', '/etc', '..\\..', 'a\\b', '\\\\server\\share',
    'C:', 'C:\\Users\\victim', 'C:/Users/victim', 'c:victim',
    'trans_1\n', 'trans 1', 'x' * 129,
]


@pytest.mark.parametrize('job_id', VALID_IDS)
def test_valid_job_ids(job_id):
    assert is_valid_job_id(job_id)


@pytest.mark.parametrize('job_id', INVALID_IDS + [None, 5, b'trans_1'])
def test_invalid_job_ids(job_id):
    assert not is_valid_job_id(job_id)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A working directory holding data/ plus files an attacker would target."""
    monkeypatch.chdir(tmp_path)
    manager = CheckpointManager()  # relative data/jobs.db and data/uploads
    (tmp_path / 'data' / 'glossaries.db').write_text('keep')
    (tmp_path / 'app_file.txt').write_text('keep')
    victim = tmp_path / 'elsewhere' / 'victim'
    victim.mkdir(parents=True)
    (victim / 'doc.txt').write_text('keep')
    return tmp_path, manager, victim


def _attack_ids(victim):
    # Absolute ids aimed at a directory inside the sandbox: on Windows the
    # backslash form is a real absolute path, on POSIX the forward one is.
    return ['..', '..\\..', '../..', str(victim), str(victim).replace('\\', '/'), '.']


def _assert_untouched(root, victim):
    assert (root / 'data' / 'glossaries.db').exists()
    assert (root / 'data' / 'uploads').is_dir()
    assert (root / 'app_file.txt').exists()
    assert (victim / 'doc.txt').exists()


def test_job_dir_rejects_attack_ids(sandbox):
    root, manager, victim = sandbox
    for job_id in _attack_ids(victim):
        with pytest.raises(SecurityError):
            manager.job_dir(job_id)


def test_job_dir_accepts_plain_id(sandbox):
    _root, manager, _victim = sandbox
    assert manager.job_dir('trans_1_abcdef') == Path('data/uploads/trans_1_abcdef')


def test_delete_checkpoint_refuses_attack_ids(sandbox):
    root, manager, victim = sandbox
    for job_id in _attack_ids(victim):
        assert manager.delete_checkpoint(job_id) is False
    _assert_untouched(root, victim)


def test_prune_job_data_never_deletes_outside_uploads(sandbox):
    root, manager, victim = sandbox
    for job_id in _attack_ids(victim):
        manager.prune_job_data(job_id)
    _assert_untouched(root, victim)


def test_delete_checkpoint_still_removes_a_real_job_dir(sandbox):
    root, manager, victim = sandbox
    job_dir = root / 'data' / 'uploads' / 'trans_1_abcdef'
    job_dir.mkdir()
    (job_dir / 'book.epub').write_text('x')

    manager.delete_checkpoint('trans_1_abcdef')

    assert not job_dir.exists()
    _assert_untouched(root, victim)


def test_other_job_dir_users_refuse_attack_ids(sandbox):
    root, manager, victim = sandbox
    for job_id in _attack_ids(victim):
        assert manager.save_epub_file(job_id, 'OEBPS/ch1.xhtml', b'x') is False
        assert manager.restore_epub_files(job_id, root / 'work') is False
        assert manager.load_xhtml_partial_state(job_id, 'OEBPS/ch1.xhtml') is None
        assert manager.delete_xhtml_partial_state(job_id, 'OEBPS/ch1.xhtml') is False
        assert manager.list_xhtml_partial_states(job_id) == []
    assert not (root / 'work').exists()
    _assert_untouched(root, victim)


# --- Route level ---------------------------------------------------------------

@pytest.fixture
def client(sandbox):
    from src.api.blueprints.translation_routes import create_translation_blueprint
    from src.api.translation_state import TranslationStateManager

    root, manager, _victim = sandbox
    state_manager = TranslationStateManager(checkpoint_manager=manager)
    app = Flask(__name__)
    app.register_blueprint(create_translation_blueprint(
        state_manager, lambda *args, **kwargs: None, str(root / 'out')))
    with app.test_client() as c:
        yield c


def _segment(job_id):
    # Percent-encode everything, dots included, so the client cannot normalise
    # '..' away before it reaches the router.
    return quote(job_id, safe='').replace('.', '%2E')


def test_delete_checkpoint_route_rejects_attack_ids(client, sandbox):
    root, _manager, victim = sandbox
    for job_id in _attack_ids(victim):
        response = client.delete('/api/checkpoint/' + _segment(job_id))
        # '/'-bearing ids never match the route at all (404); every id that
        # does reach the blueprint is refused before the handler runs.
        assert response.status_code in (400, 404), job_id
        if '/' not in job_id:
            assert response.status_code == 400, job_id
    _assert_untouched(root, victim)


@pytest.mark.parametrize('method, template', [
    ('get', '/api/translation/{}'),
    ('post', '/api/translation/{}/interrupt'),
    ('post', '/api/resume/{}'),
    ('delete', '/api/history/{}'),
    ('delete', '/api/checkpoint/{}'),
])
def test_every_job_id_route_rejects_dot_segments(client, method, template):
    for job_id in ('..', '..\\..', 'C:\\Users\\victim'):
        response = getattr(client, method)(template.format(_segment(job_id)))
        assert response.status_code == 400, (template, job_id)


def test_delete_checkpoint_route_accepts_plain_id(client, sandbox):
    root, _manager, victim = sandbox
    job_dir = root / 'data' / 'uploads' / 'trans_1_abcdef'
    job_dir.mkdir()

    response = client.delete('/api/checkpoint/trans_1_abcdef')

    assert response.status_code != 400
    assert not job_dir.exists()
    _assert_untouched(root, victim)
