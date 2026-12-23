"""Work already translated must survive crashes, failed writes and clean-ups.

Covers the resume files (atomic writes, DOCX/PDF retries), the 30-day sweep,
the deletion of a running job and the rate limit met by the EPUB fallback.
"""

import asyncio
import os
import sqlite3
from types import SimpleNamespace

import pytest
from docx import Document
from docx.shared import Mm
from flask import Flask
from lxml import etree

from src.api.blueprints import config_routes
from src.api.blueprints.translation_routes import create_translation_blueprint
from src.api.translation_state import TranslationStateManager
from src.core.adapters import translate_file
from src.core.epub import chunk_fallback, chunk_loop
from src.core.epub.translation_metrics import TranslationMetrics
from src.core.epub.xhtml_translation_state import (
    CHUNK_TRANSLATED, CHUNK_UNTRANSLATED, XHTMLTranslationState)
from src.core.job import JobStatus
from src.core.llm.base import LLMResponse
from src.core.llm.exceptions import RateLimitError
from src.persistence.checkpoint_manager import CheckpointManager
from tests.epub_engine_helpers import run_chunk_loop, translate_chunk
from tests.job_helpers import make_ctx, make_job


@pytest.fixture
def cm(tmp_path):
    manager = CheckpointManager(str(tmp_path / 'data' / 'jobs.db'), server_session_id='s')
    manager.uploads_dir = tmp_path / 'uploads'
    yield manager
    manager.close()


def _state(done=2, total=4):
    return XHTMLTranslationState(
        file_path='c.xhtml', translation_id='job', file_href='c.xhtml',
        source_language='English', target_language='French', model_name='m',
        max_tokens_per_chunk=100, max_retries=1,
        chunks=[{'text': f'c{i}', 'local_tag_map': {}, 'global_indices': []} for i in range(total)],
        global_tag_map={}, placeholder_format=('[id', ']'),
        translated_chunks=[f't{i}' for i in range(done)], current_chunk_index=done,
        original_body_html='', doc_metadata={}, stats={}, created_at='x', updated_at='x')


def _break_writes(monkeypatch):
    """Every file written from now on stops half way (full disk, power cut)."""
    import builtins
    real_open = builtins.open

    class Broken:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()

        def write(self, data):
            self._handle.write(data[:len(data) // 2])
            self._handle.flush()
            raise OSError(28, 'No space left on device')

        def __getattr__(self, name):
            return getattr(self._handle, name)

    def broken_open(file, mode='r', *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        return Broken(handle) if set(mode) & set('wx') else handle

    monkeypatch.setattr(builtins, 'open', broken_open)


# -- resume files --------------------------------------------------------------

def test_failed_state_save_keeps_the_previous_state(cm, monkeypatch):
    assert cm.save_xhtml_partial_state('job', 'c.xhtml', _state(done=2))
    with monkeypatch.context() as patch:
        _break_writes(patch)
        assert cm.save_xhtml_partial_state('job', 'c.xhtml', _state(done=3)) is False
    assert cm.load_xhtml_partial_state('job', 'c.xhtml').current_chunk_index == 2
    # The state and its source companion, no temporary file left behind.
    names = sorted((p.name for p in (cm.job_dir('job') / 'xhtml_states').iterdir()),
                   key=lambda name: name.endswith('.source'))
    assert names[0] == 'c.xhtml.json' and len(names) == 2 and names[1].endswith('.source')


def test_failed_chapter_save_keeps_the_previous_chapter(cm, monkeypatch, tmp_path):
    assert cm.save_epub_file('job', 'OEBPS/c.xhtml', b'<html>first version</html>')
    with monkeypatch.context() as patch:
        _break_writes(patch)
        assert cm.save_epub_file('job', 'OEBPS/c.xhtml', b'<html>second version</html>') is False
    assert cm.restore_epub_files('job', tmp_path / 'work')
    restored = [p for p in (tmp_path / 'work').rglob('*') if p.is_file()]
    assert [p.read_bytes() for p in restored] == [b'<html>first version</html>']


def test_replace_is_retried_while_another_program_holds_the_file(tmp_path, monkeypatch):
    from src.utils import atomic_file
    real_replace, calls = os.replace, []

    def busy_twice(source, destination):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, 'in use')
        real_replace(source, destination)

    monkeypatch.setattr(atomic_file.os, 'replace', busy_twice)
    atomic_file.atomic_write_bytes(tmp_path / 'f', b'new')
    assert (tmp_path / 'f').read_bytes() == b'new'


@pytest.mark.asyncio
async def test_unsaved_progress_is_reported_not_announced_as_saved(monkeypatch):
    async def fake(text, *args, chunk_index=None, **kwargs):
        return text.upper()

    monkeypatch.setattr(chunk_loop, 'translate_chunk_with_fallback', fake)
    events = []
    await run_chunk_loop(
        [{'text': 'hello there', 'local_tag_map': {}, 'global_indices': []}],
        checkpoint_manager=SimpleNamespace(save_xhtml_partial_state=lambda *a: False),
        translation_id='job', file_href='c.xhtml',
        log_callback=lambda key, message='', **kw: events.append(key))
    assert 'xhtml_checkpoint_failed' in events
    assert 'xhtml_checkpoint_saved' not in events


@pytest.mark.asyncio
@pytest.mark.parametrize('finished', [2, 7])
async def test_ctrl_c_keeps_every_finished_chunk(cm, monkeypatch, finished):
    """Ctrl+C cancels the task between two periodic saves (one every 5 chunks)."""
    reached = asyncio.Event()

    async def fake(text, *args, chunk_index=None, **kwargs):
        if chunk_index == finished:
            reached.set()
            await asyncio.Event().wait()
        return text.upper()

    monkeypatch.setattr(chunk_loop, 'translate_chunk_with_fallback', fake)
    chunks = [{'text': f'hello {i}', 'local_tag_map': {}, 'global_indices': []} for i in range(9)]
    task = asyncio.ensure_future(run_chunk_loop(
        chunks, checkpoint_manager=cm, translation_id='job', file_href='c.xhtml',
        source_language='English', target_language='French', model_name='m'))
    await asyncio.wait_for(reached.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    state = cm.load_xhtml_partial_state('job', 'c.xhtml')
    assert state.current_chunk_index == finished
    assert state.translated_chunks == [f'HELLO {i}' for i in range(finished)]


# -- .env ----------------------------------------------------------------------

def test_new_setting_is_not_glued_to_a_last_line_without_newline(tmp_path, monkeypatch):
    monkeypatch.setattr(config_routes, 'get_config_path', lambda: str(tmp_path))
    monkeypatch.setattr(config_routes, 'reload_config', lambda: None)
    env_file = tmp_path / '.env'
    env_file.write_text('PORT=5000\nGEMINI_MODEL=model-a', encoding='utf-8')
    app = Flask(__name__)
    app.register_blueprint(config_routes.create_config_blueprint())
    response = app.test_client().post('/api/settings', json={'DEFAULT_MODEL': 'model-b'})
    assert response.status_code == 200
    assert env_file.read_text(encoding='utf-8').splitlines() == [
        'PORT=5000', 'GEMINI_MODEL=model-a', 'DEFAULT_MODEL=model-b']


# -- 30-day sweep ---------------------------------------------------------------

def _set_dates(cm, job_id, created_days, updated_days):
    conn = sqlite3.connect(cm.db.db_path)
    conn.execute("UPDATE translation_jobs SET created_at = datetime('now', ?), "
                 "updated_at = datetime('now', ?) WHERE translation_id = ?",
                 (f'-{created_days} days', f'-{updated_days} days', job_id))
    conn.commit()
    conn.close()


def test_old_job_active_yesterday_is_kept_and_listed(cm):
    for job_id in ('active', 'abandoned'):
        cm.start_job(job_id, 'txt', {})
        cm.mark_paused(job_id)
        cm.job_dir(job_id).mkdir(parents=True)
    _set_dates(cm, 'active', 45, 1)
    _set_dates(cm, 'abandoned', 45, 40)

    assert cm.cleanup_old_jobs() == (1, 1)
    assert [job['translation_id'] for job in cm.get_resumable_jobs()] == ['active']
    assert cm.job_dir('active').exists()
    assert not cm.job_dir('abandoned').exists()


# -- deleting a running job -------------------------------------------------------

def test_running_job_cannot_be_deleted(cm, tmp_path):
    manager = TranslationStateManager(cm, 's')
    app = Flask(__name__)
    app.register_blueprint(create_translation_blueprint(manager, lambda *a, **k: None, str(tmp_path)))
    client = app.test_client()
    cm.start_job('job', 'txt', {})

    manager.mark_worker_active('job')
    assert client.delete('/api/checkpoint/job').status_code == 409
    assert cm.get_job('job') is not None

    manager.release_worker('job')
    cm.mark_paused('job')
    assert client.delete('/api/checkpoint/job').status_code == 200
    assert cm.get_job('job') is None


def test_job_owned_by_a_live_command_line_run_cannot_be_deleted(cm):
    manager = TranslationStateManager(cm, 's')
    cm.start_job('job', 'txt', {})
    cm.db.touch_owner('job', os.getppid())
    assert manager.is_job_active('job')
    cm.mark_paused('job')
    assert not manager.is_job_active('job')


# -- rate limit in the EPUB fallback -----------------------------------------------

@pytest.mark.asyncio
async def test_rate_limit_in_token_alignment_pauses_the_job(monkeypatch):
    async def no_placeholder_answer(*args, **kwargs):
        return None, False

    async def limited(*args, **kwargs):
        raise RateLimitError('quota', retry_after=5, provider='x')

    monkeypatch.setattr(chunk_fallback, '_phase1_translate', no_placeholder_answer)
    monkeypatch.setattr(chunk_fallback, '_request', limited)
    monkeypatch.setattr('src.config.EPUB_TOKEN_ALIGNMENT_ENABLED', True)
    stats = TranslationMetrics()
    with pytest.raises(RateLimitError):
        await translate_chunk('[id0]Some text to translate[id1]', {'[id0]': '<b>', '[id1]': '</b>'},
                              [0, 1], stats, placeholder_format=('[id', ']'), chunk_index=0)
    assert stats.fallback_used == 0


# -- DOCX / PDF / FB2 resume --------------------------------------------------------

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
SENTENCE = 'Paragraph number {} tells how the old river crossed the quiet valley.'


def _write_docx(path, count=6):
    doc = Document()
    doc.sections[0].page_width = Mm(148)
    for i in range(count):
        paragraph = doc.add_paragraph(SENTENCE.format(i))
        if i == 0:
            paragraph._p.append(etree.fromstring(
                f'<m:oMath {M}><m:r><m:t>E=mc2</m:t></m:r></m:oMath>'))
    doc.save(path)


def _write_fb2(path, count=6):
    body = ''.join(f'<p>{SENTENCE.format(i)}</p>' for i in range(count))
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"><description>'
        '<title-info><lang>en</lang></title-info></description>'
        f'<body><section>{body}</section></body></FictionBook>', encoding='utf-8')


def _write_pdf(path, count=6):
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    for i in range(count):
        page.insert_text((72, 80 + 60 * i), SENTENCE.format(i))
    doc.save(str(path))
    doc.close()


class FakeLLM:
    """Upper-cases the source; refuses the paragraphs listed in ``failing``."""

    model = 'm'
    context_window = 8192

    def __init__(self, failing=()):
        self.failing = failing
        self.sources = []

    async def generate(self, prompt, system_prompt=None, **kwargs):
        from src.config import INPUT_TAG_IN, INPUT_TAG_OUT, TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT
        source = prompt.split(INPUT_TAG_IN)[-1].split(INPUT_TAG_OUT)[0].strip()
        self.sources.append(source)
        if any(f'number {i} ' in source for i in self.failing):
            answer = ''
        else:
            answer = TRANSLATE_TAG_IN + _upper(source) + TRANSLATE_TAG_OUT
        return LLMResponse(content=answer, prompt_tokens=1, completion_tokens=1,
                           context_used=2, context_limit=8192)

    def extract_translation(self, raw):
        from src.config import TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT
        from src.core.llm.utils.extraction import TranslationExtractor
        return TranslationExtractor(TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT).extract(raw)

    async def close(self):
        pass


def _upper(text):
    import re
    return re.sub(r'\[id\d+\]|[^\[]+', lambda m: m[0] if m[0].startswith('[id') else m[0].upper(), text)


def _run(cm, tmp_path, name, llm, monkeypatch, *, plain=False, stop=None):
    monkeypatch.setattr('src.core.llm.factory.create_llm_provider', lambda *a, **k: llm)
    stats = {}
    result = asyncio.run(translate_file(
        make_job(tmp_path / name, tmp_path / f'out-{name}', max_tokens_per_chunk=25,
                 prompt_options={'plain_text_mode': True} if plain else {}),
        make_ctx(translation_id='job', checkpoint_manager=cm, stats_callback=stats.update,
                 check_interruption=stop)))
    return result, stats


WRITERS = {'book.docx': _write_docx, 'book.fb2': _write_fb2, 'book.pdf': _write_pdf}


@pytest.mark.parametrize('name, plain', [
    ('book.docx', False), ('book.docx', True), ('book.pdf', False), ('book.fb2', False)])
def test_failed_chunk_is_retried_alone_and_the_job_completes(cm, tmp_path, monkeypatch, name, plain):
    WRITERS[name](tmp_path / name)
    first, _ = _run(cm, tmp_path, name, FakeLLM(failing=[1]), monkeypatch, plain=plain)
    assert first.status is JobStatus.PARTIAL
    assert cm.load_xhtml_partial_state('job', name) is not None

    llm = FakeLLM()
    second, stats = _run(cm, tmp_path, name, llm, monkeypatch, plain=plain)
    assert llm.sources and all('number 1 ' in source for source in llm.sources)
    assert second.status is JobStatus.COMPLETED
    assert stats['unfinished_chunks'] == 0
    assert stats['completed_chunks'] <= stats['total_chunks']


def test_plain_state_of_an_earlier_version_can_still_complete(cm, tmp_path, monkeypatch):
    """Earlier versions counted a failed segment as final in the state's stats."""
    _write_docx(tmp_path / 'book.docx')
    _run(cm, tmp_path, 'book.docx', FakeLLM(failing=[1]), monkeypatch, plain=True)
    state = cm.load_xhtml_partial_state('job', 'book.docx')
    assert CHUNK_UNTRANSLATED in state.chunk_statuses
    state.stats.update(failed_chunks=1, fallback_used=0)
    cm.save_xhtml_partial_state('job', 'book.docx', state)
    result, _ = _run(cm, tmp_path, 'book.docx', FakeLLM(), monkeypatch, plain=True)
    assert result.status is JobStatus.COMPLETED


def test_docx_resumed_after_a_pause_keeps_equations_and_page_setup(cm, tmp_path, monkeypatch):
    _write_docx(tmp_path / 'book.docx')
    llm = FakeLLM()
    paused, _ = _run(cm, tmp_path, 'book.docx', llm, monkeypatch, stop=lambda: len(llm.sources) >= 2)
    assert paused.status is JobStatus.INTERRUPTED
    state = cm.load_xhtml_partial_state('job', 'book.docx')
    assert state.doc_metadata == {}, "the state of an earlier version looks the same"

    result, _ = _run(cm, tmp_path, 'book.docx', FakeLLM(), monkeypatch)
    assert result.status is JobStatus.COMPLETED
    doc = Document(tmp_path / 'out-book.docx')
    xml = doc.element.xml
    assert 'TTBLL' not in xml.upper()
    assert 'E=mc2' in xml and '<m:oMath' in xml
    assert abs(doc.sections[0].page_width - Mm(148)) < 1000


@pytest.mark.asyncio
async def test_chunk_outcomes_cover_the_chunks_of_earlier_passes(monkeypatch):
    async def fake(text, tags, indices, settings, stats, fmt=None, *, chunk_index=None):
        stats.record_chunk_outcome(chunk_index, CHUNK_TRANSLATED)
        return text

    monkeypatch.setattr(chunk_loop, 'translate_chunk_with_fallback', fake)
    chunks = [{'text': f'word {c}', 'local_tag_map': {}, 'global_indices': []} for c in 'abc']
    _, stats, _ = await run_chunk_loop(
        chunks, start_chunk_index=2, translated_chunks=['a', 'b'],
        chunk_statuses=[CHUNK_TRANSLATED, CHUNK_UNTRANSLATED, 'pending'])
    assert stats.chunk_outcomes == dict.fromkeys(range(3), CHUNK_TRANSLATED)
    assert stats.unfinished_chunk_count() == 0
