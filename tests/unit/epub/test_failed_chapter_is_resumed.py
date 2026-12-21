"""A chapter that failed, or could not be stored, is translated by the resume.

Whole jobs through JobRunner with a fake LLM that knows one sentence.
"""

import asyncio
import re
import zipfile

import pytest

import src.core.epub.translator as translator_module
from src.config import INPUT_TAG_IN, INPUT_TAG_OUT, TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT
from src.core.epub import book_loop, chunk_loop
from src.core.epub.archive import decode_xhtml
from src.core.epub.xhtml_translation_state import CHUNK_UNTRANSLATED
from src.core.job import JobStatus
from src.core.job.runner import JobRunner, JobSinks
from src.core.llm.base import LLMResponse
from src.core.llm.utils.extraction import TranslationExtractor
from src.persistence.checkpoint_manager import CheckpointManager
from tests.job_helpers import make_job

CONTAINER = (
    '<?xml version="1.0"?><container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
    '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
    '</rootfiles></container>')


def chapter(name, encoding='utf-8'):
    text = (f'<?xml version="1.0" encoding="{encoding}"?><html xmlns="http://www.w3.org/1999/xhtml">'
            f'<head><title>T</title></head><body><p>Chapter {name} speaks about a café '
            f'near the old river bank.</p></body></html>')
    return text.encode('latin-1' if encoding == 'iso-8859-1' else 'utf-8')


def write_epub(path, files, missing=()):
    names = list(files) + list(missing)
    items = ''.join(f'<item id="c{i}" href="{n}" media-type="application/xhtml+xml"/>'
                    for i, n in enumerate(names))
    refs = ''.join(f'<itemref idref="c{i}"/>' for i in range(len(names)))
    opf = ('<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0" '
           'unique-identifier="b"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
           '<dc:title>T</dc:title><dc:language>en</dc:language><dc:identifier id="b">x</dc:identifier>'
           f'</metadata><manifest>{items}</manifest><spine>{refs}</spine></package>')
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr('META-INF/container.xml', CONTAINER)
        archive.writestr('OEBPS/content.opf', opf)
        for name, data in files.items():
            archive.writestr(f'OEBPS/{name}', data)


class FakeLLM:
    context_window = 8192
    model = 'm'

    def __init__(self):
        self.sources = []

    async def generate(self, prompt, system_prompt=None, **kwargs):
        source = prompt.split(INPUT_TAG_IN)[-1].split(INPUT_TAG_OUT)[0].strip()
        if 'river bank' in source.lower():
            self.sources.append(source)
        text = re.sub(r'Chapter (\w+) speaks about a café near the old river bank',
                      r'Le chapitre \1 parle d’un café près de la vieille rive du fleuve', source)
        return LLMResponse(content=TRANSLATE_TAG_IN + text + TRANSLATE_TAG_OUT)

    def extract_translation(self, raw):
        return TranslationExtractor(TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT).extract(raw)

    async def close(self):
        pass


class Sinks(JobSinks):
    def __init__(self, stop=None):
        self.stop = stop or (lambda: False)
        self.stats = {}

    def is_interrupted(self):
        return self.stop()

    def notify(self, event, context):
        pass

    def emit_stats(self, stats):
        self.stats.update(stats)


@pytest.fixture
def book(tmp_path, monkeypatch):
    """``run(resume=..., stop=...)`` -> (result, chapters, llm) for one job."""
    manager = CheckpointManager(str(tmp_path / 'jobs.db'))
    manager.uploads_dir = tmp_path / 'uploads'

    def run(resume=False, stop=None, plain=False):
        llm = FakeLLM()
        monkeypatch.setattr(translator_module, 'create_llm_client', lambda *a, **k: llm)
        job = make_job(tmp_path / 'in.epub', tmp_path / 'out.epub', origin='cli',
                       prompt_options={'plain_text_mode': True} if plain else {})
        sinks = Sinks(stop and (lambda: stop(llm)))
        result = asyncio.run(JobRunner(job, translation_id='cli_job', checkpoint_manager=manager,
                                       sinks=sinks, is_resume=resume).run())
        with zipfile.ZipFile(result.output_path) as archive:
            chapters = {n[6:]: archive.read(n).decode('utf-8') for n in archive.namelist()
                        if n.startswith('OEBPS/') and n.endswith('html')}
        return result, chapters, llm

    run.manager, run.path = manager, tmp_path / 'in.epub'
    yield run
    manager.close()


def translated(text):
    return 'la vieille rive du fleuve' in text


FILES = {f'c{i}.xhtml': chapter(f'number{i}') for i in range(4)}


@pytest.mark.parametrize('plain', [False, True])
def test_failed_chapter_is_translated_by_the_resume(book, monkeypatch, plain):
    write_epub(book.path, FILES)
    real = book_loop.translate_document

    async def failing(doc_root, run, task):
        if task.href == 'c1.xhtml':
            raise RuntimeError('unexpected failure')
        return await real(doc_root, run, task)

    with monkeypatch.context() as patch:
        patch.setattr(book_loop, 'translate_document', failing)
        result, chapters, _ = book(plain=plain)
        assert result.status is JobStatus.PARTIAL
        assert result.units_untranslated == 1, "the missing chapter is counted"
        assert [translated(chapters[n]) for n in FILES] == [True, False, True, True]
        # Still failing: the resume must not call the book finished.
        assert book(resume=True, plain=plain)[0].status is JobStatus.PARTIAL

    result, chapters, llm = book(resume=True, plain=plain)
    assert result.status is JobStatus.COMPLETED
    assert all(translated(chapters[n]) for n in FILES)
    assert len(llm.sources) == 1 and 'number1' in llm.sources[0]


def test_job_of_an_earlier_version_is_repaired(book):
    """Its progress says the four files are done; nothing names the failed one."""
    write_epub(book.path, FILES)
    book(stop=lambda llm: len(llm.sources) >= 3)
    manager = book.manager
    manager.db.update_job_progress('cli_job', current_chunk_index=2, unfinished_units={})
    stored = manager.job_dir('cli_job') / 'translated_files' / 'OEBPS' / 'c1.xhtml'
    stored.unlink()

    result, chapters, llm = book(resume=True)
    assert result.status is JobStatus.COMPLETED
    assert all(translated(chapters[n]) for n in FILES)
    assert sorted(re.findall(r'number\d', ' '.join(llm.sources))) == ['number1', 'number3']


def test_chapter_that_could_not_be_stored_is_kept_by_the_resume(book, monkeypatch):
    write_epub(book.path, FILES)
    real = book.manager.save_epub_file
    with monkeypatch.context() as patch:
        patch.setattr(book.manager, 'save_epub_file',
                      lambda **k: False if 'c1' in k['file_href'] else real(**k))
        result, _, _ = book(stop=lambda llm: len(llm.sources) >= 3)
        assert result.status is JobStatus.INTERRUPTED

    result, chapters, llm = book(resume=True)
    assert result.status is JobStatus.COMPLETED
    assert all(translated(chapters[n]) for n in FILES)
    assert len(llm.sources) == 1, "the stored chunks are reused, not paid twice"


def test_repair_that_could_not_be_stored_is_not_forgotten(book, monkeypatch):
    """c0 is repaired, its new version cannot be stored, then the job stops."""
    write_epub(book.path, FILES)
    real_chunk, real_save = chunk_loop.translate_chunk_with_fallback, book.manager.save_epub_file

    async def refuse_c0(text, tags, indices, settings, stats, fmt=None, *, chunk_index=None):
        if 'number0' not in text:
            return await real_chunk(text, tags, indices, settings, stats, fmt, chunk_index=chunk_index)
        stats.record_processed()
        stats.fallback_used += 1
        stats.record_chunk_outcome(chunk_index, CHUNK_UNTRANSLATED)
        return chunk_loop.globalize_placeholders(text, indices)

    with monkeypatch.context() as patch:
        patch.setattr(chunk_loop, 'translate_chunk_with_fallback', refuse_c0)
        book(stop=lambda llm: len(llm.sources) >= 1)
    with monkeypatch.context() as patch:
        patch.setattr(book.manager, 'save_epub_file',
                      lambda **k: False if 'c0' in k['file_href'] else real_save(**k))
        result, _, _ = book(resume=True, stop=lambda llm: len(llm.sources) >= 2)
        assert result.status is JobStatus.INTERRUPTED

    result, chapters, _ = book(resume=True)
    assert result.status is JobStatus.COMPLETED
    assert all(translated(chapters[n]) for n in FILES)


def test_unreadable_checkpoint_storage_stops_the_job(book, monkeypatch):
    write_epub(book.path, FILES)
    book(stop=lambda llm: len(llm.sources) >= 2)
    with monkeypatch.context() as patch:
        patch.setattr(book.manager, 'restore_epub_files', lambda **k: False)
        with pytest.raises((FileNotFoundError, AssertionError)):
            result, _, _ = book(resume=True)
            assert result.status is not JobStatus.FAILED
    assert book.manager.get_job('cli_job')['status'] == 'error'
    result, chapters, _ = book(resume=True)
    assert result.status is JobStatus.COMPLETED
    assert all(translated(chapters[n]) for n in FILES)


def test_file_absent_from_the_archive_is_not_retried_forever(book):
    write_epub(book.path, FILES, missing=['ghost.xhtml'])
    assert book()[0].status is JobStatus.PARTIAL
    book.manager.db.update_job_progress('cli_job', current_chunk_index=4)
    assert book(resume=True)[0].status is JobStatus.COMPLETED


# -- encodings ---------------------------------------------------------------------

def test_chapter_in_its_declared_encoding_is_translated_at_once(book):
    write_epub(book.path, {**FILES, 'c1.xhtml': chapter('number1', 'iso-8859-1')})
    result, chapters, _ = book()
    assert result.status is JobStatus.COMPLETED
    assert 'd’un café' in chapters['c1.xhtml'] and translated(chapters['c1.xhtml'])


@pytest.mark.parametrize('data, expected', [
    ('<?xml version="1.0" encoding="ISO-8859-1"?><p>café</p>'.encode('utf-8'), 'café'),
    ('<?xml version="1.0" encoding="ISO-8859-1"?><p>“café”</p>'.encode('cp1252'), '“café”'),
    ('<?xml version="1.0" encoding="shift_jis"?><p>日本語</p>'.encode('shift_jis'), '日本語'),
    ('<?xml version="1.0" encoding="iso-2022-jp"?><p>日本語</p>'.encode('iso-2022-jp'), '日本語'),
    ('<p>café</p>'.encode('utf-16'), 'café'),
    ('\ufeff<p>café</p>'.encode('utf-8'), '<p>café'),
])
def test_decode_xhtml(data, expected):
    text = decode_xhtml(data)
    assert expected in text and not text.startswith('\ufeff')


def test_decode_xhtml_corrects_the_meta_charset_and_never_guesses():
    page = '<html><head><meta charset="windows-1251"/></head><p>привет</p></html>'
    text = decode_xhtml(page.encode('cp1251'))
    assert 'charset="utf-8"' in text and 'привет' in text
    for data in ('<p>café</p>'.encode('latin-1'),
                 '<?xml version="1.0" encoding="no-such"?><p>é</p>'.encode('latin-1')):
        with pytest.raises(UnicodeDecodeError):
            decode_xhtml(data)


# -- partial-state names -------------------------------------------------------------

def test_two_chapters_never_share_their_partial_state(book, monkeypatch):
    names = ['a/b.xhtml', 'a_b.xhtml']
    write_epub(book.path, {n: chapter(f'number{i}') for i, n in enumerate(names)})
    real = chunk_loop.translate_chunk_with_fallback

    async def refuse_first(text, tags, indices, settings, stats, fmt=None, *, chunk_index=None):
        if 'number0' not in text:
            return await real(text, tags, indices, settings, stats, fmt, chunk_index=chunk_index)
        stats.record_processed()
        stats.fallback_used += 1
        stats.record_chunk_outcome(chunk_index, CHUNK_UNTRANSLATED)
        return chunk_loop.globalize_placeholders(text, indices)

    with monkeypatch.context() as patch:
        patch.setattr(chunk_loop, 'translate_chunk_with_fallback', refuse_first)
        result, chapters, _ = book()
    assert result.status is JobStatus.PARTIAL
    assert 'Chapter number0' in chapters['a/b.xhtml']
    assert 'Le chapitre number1' in chapters['a_b.xhtml']
    result, chapters, _ = book(resume=True)
    assert result.status is JobStatus.COMPLETED
    assert 'Le chapitre number0' in chapters['a/b.xhtml']
    assert 'Le chapitre number1' in chapters['a_b.xhtml']
