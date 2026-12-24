"""A partial state writes its source once, then only what changes."""

import json
from dataclasses import replace

import pytest

from src.core.epub.xhtml_translation_state import XHTMLTranslationState
from src.persistence import checkpoint_manager as module
from src.persistence.checkpoint_manager import CheckpointManager

JOB = 'job1'
HREF = 'OEBPS/chapter1.xhtml'
PICTURE = 'data:image/png;base64,' + 'A' * 200_000


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager = CheckpointManager(db_path=str(tmp_path / 'jobs.db'))
    yield manager
    manager.close()


def make_state(done=1, href=HREF, text='source'):
    chunks = [{'text': f'{text} {i} ' + 'x' * 500, 'local_tag_map': {},
               'global_indices': []} for i in range(20)]
    return XHTMLTranslationState(
        file_path=href, translation_id=JOB, file_href=href,
        source_language='English', target_language='French',
        model_name='m', max_tokens_per_chunk=450, max_retries=1,
        chunks=chunks, global_tag_map={'[id0]': PICTURE},
        placeholder_format=('[', ']'),
        translated_chunks=[f'traduit {i}' for i in range(done)],
        current_chunk_index=done, original_body_html='<body/>',
        doc_metadata={'a': 'b'}, stats={'total_chunks': 20},
        created_at='2026-01-01T00:00:00Z', updated_at='2026-01-01T00:00:00Z',
        prompt_options={'refine': False}, original_chunks=chunks[:2],
        chunk_statuses=['translated'] * done + ['pending'] * (20 - done),
    )


def states_dir(manager):
    return manager.job_dir(JOB) / 'xhtml_states'


def names(manager):
    return sorted(p.name for p in states_dir(manager).iterdir())


def sources(manager):
    return [n for n in names(manager) if n.endswith('.source')]


def save(manager, state):
    assert manager.save_xhtml_partial_state(JOB, state.file_href, state)


def load(manager, href=HREF):
    return manager.load_xhtml_partial_state(JOB, href)


@pytest.fixture
def writes(monkeypatch):
    written = []
    real = module.atomic_write_bytes

    def spy(path, data, tmp_dir=None):
        written.append((path.name, len(data)))
        real(path, data, tmp_dir)

    monkeypatch.setattr(module, 'atomic_write_bytes', spy)
    return written


def test_round_trip(manager):
    state = make_state(done=3)
    save(manager, state)
    assert load(manager).to_dict() == state.to_dict()


def test_progress_does_not_rewrite_the_source(manager, writes):
    save(manager, make_state(done=1))
    first = sum(size for _, size in writes)
    writes.clear()
    state = make_state(done=6)
    save(manager, state)
    assert [name for name, _ in writes] == ['OEBPS_chapter1.xhtml.json']
    assert sum(size for _, size in writes) < 5_000 < 200_000 < first
    assert load(manager).to_dict() == state.to_dict()


def test_resumed_process_does_not_rewrite_the_source(manager, writes):
    save(manager, make_state(done=1))
    state = load(CheckpointManager(db_path=manager.db.db_path))
    writes.clear()
    save(manager, state)
    assert len(writes) == 1


def test_changed_source_replaces_the_companion(manager):
    state = make_state()
    save(manager, state)
    old = sources(manager)
    state.chunks[0]['text'] = 'changed in place'
    save(manager, state)
    assert len(sources(manager)) == 1 and sources(manager) != old
    assert load(manager).chunks[0]['text'] == 'changed in place'


@pytest.mark.parametrize('text', ['source', 'other cuts'])
def test_crash_before_the_main_file_keeps_the_previous_state(manager, monkeypatch, text):
    previous = make_state(done=2)
    save(manager, previous)
    expected = load(manager).to_dict()
    real = module.atomic_write_bytes

    def crash(path, data, tmp_dir=None):
        if path.suffix == '.json':
            raise OSError('power cut')
        real(path, data, tmp_dir)

    monkeypatch.setattr(module, 'atomic_write_bytes', crash)
    assert manager.save_xhtml_partial_state(JOB, HREF, make_state(5, text=text)) is False
    assert load(manager).to_dict() == expected


def test_damaged_companion_is_refused_then_rewritten(manager):
    state = make_state()
    save(manager, state)
    path = states_dir(manager) / sources(manager)[0]
    path.write_bytes(path.read_bytes().replace(b'source 0', b'sourcE 0'))
    assert load(manager) is None
    save(manager, state)
    assert load(manager) is not None


def test_missing_companion_is_an_unreadable_state(manager):
    save(manager, make_state())
    (states_dir(manager) / sources(manager)[0]).unlink()
    assert load(manager) is None


def test_single_file_state_loads_and_is_saved_split(manager):
    state = make_state(done=4)
    states_dir(manager).mkdir(parents=True)
    main = states_dir(manager) / 'OEBPS_chapter1.xhtml.json'
    main.write_text(json.dumps(state.to_dict(), indent=2), encoding='utf-8')
    loaded = load(manager)
    assert loaded.to_dict() == state.to_dict()
    save(manager, loaded)
    assert 'chunks' not in json.loads(main.read_text(encoding='utf-8'))
    assert len(sources(manager)) == 1
    assert load(manager).chunks == state.chunks


def test_delete_removes_every_file_of_the_state(manager):
    save(manager, make_state())
    assert manager.delete_xhtml_partial_state(JOB, HREF)
    assert names(manager) == []


@pytest.mark.parametrize('other', [
    'OEBPS_chapter1.xhtml',       # same historical name
    'OEBPS/chapter1',             # its stem starts the other's
    'OEBPS/chapter1.xhtml.more',  # and the reverse
])
def test_documents_do_not_disturb_each_other(manager, other):
    first = make_state(done=2)
    second = make_state(done=3, href=other, text='second')
    save(manager, first)
    save(manager, second)
    second = replace(second, chunks=make_state(text='third').chunks)
    save(manager, second)
    assert load(manager).chunks == first.chunks
    assert load(manager, other).chunks == second.chunks
    assert sorted(manager.list_xhtml_partial_states(JOB)) == sorted([HREF, other])
    assert manager.delete_xhtml_partial_state(JOB, other)
    assert load(manager).chunks == first.chunks
    assert manager.list_xhtml_partial_states(JOB) == [HREF]


@pytest.mark.parametrize('form', ['../{}', 'sub/{}', '{absolute}', 'x.source', '{}\n'])
def test_doctored_companion_name_is_refused(manager, form):
    save(manager, make_state())
    name = sources(manager)[0]
    source = states_dir(manager) / name
    # The content is there to be read: only the name is at fault.
    (states_dir(manager).parent / name).write_bytes(source.read_bytes())
    main = states_dir(manager) / 'OEBPS_chapter1.xhtml.json'
    data = json.loads(main.read_text(encoding='utf-8'))
    data['source_file'] = form.format(name, absolute=source.resolve())
    main.write_text(json.dumps(data), encoding='utf-8')
    assert load(manager) is None
