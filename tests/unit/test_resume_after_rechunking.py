"""A unit whose text only changed position keeps its translation on resume.

A new version may cut one passage of a file differently. Every unit after it
then has another index: matched by index alone, they were all translated again.
"""
import pytest

import src.core.llm.factory as llm_factory_module
import src.core.translator as translator_module
from src.core.adapters.generic_translator import GenericTranslator
from src.core.adapters.txt_adapter import TxtAdapter
from src.persistence.checkpoint_manager import CheckpointManager
from tests.job_helpers import make_ctx, make_job

PARAGRAPHS = [f"Paragraph {name} tells a short story." for name in
              ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")]


class _Client:
    async def close(self):
        pass


@pytest.fixture
def cm(tmp_path):
    manager = CheckpointManager(db_path=str(tmp_path / "jobs.db"))
    yield manager
    manager.close()


async def _run(tmp_path, cm, calls, stop_after=None):
    adapter = TxtAdapter(str(tmp_path / "in.txt"), str(tmp_path / "out.txt"),
                         {"max_tokens_per_chunk": 12})
    ctx = make_ctx(check_interruption=(
        lambda: stop_after is not None and len(calls) >= stop_after))
    await GenericTranslator(adapter=adapter, checkpoint_manager=cm, translation_id="job").translate(
        make_job(source_language="English", target_language="French", model="m", provider="openai",
                 parallel_workers=1), ctx)


@pytest.mark.asyncio
async def test_units_after_a_new_cut_are_not_translated_again(tmp_path, cm, monkeypatch):
    calls = []

    async def fake_request(main_content=None, **kwargs):
        calls.append(main_content)
        return main_content.upper()

    monkeypatch.setattr(llm_factory_module, "create_llm_provider", lambda cfg: _Client())
    monkeypatch.setattr(translator_module, "generate_translation_request", fake_request)
    source = tmp_path / "in.txt"

    source.write_text("\n\n".join(PARAGRAPHS), encoding="utf-8")
    await _run(tmp_path, cm, calls, stop_after=4)
    assert calls == PARAGRAPHS[:4]

    # Same text for every paragraph but the first, which is now two units.
    calls.clear()
    first = ["Paragraph alpha tells a very short story.", "It goes on for a second paragraph."]
    source.write_text("\n\n".join(first + PARAGRAPHS[1:]), encoding="utf-8")
    await _run(tmp_path, cm, calls, stop_after=1)
    assert calls == first[:1]

    # A second pause must not lose the units that moved.
    calls.clear()
    await _run(tmp_path, cm, calls)
    assert calls == [first[1]] + PARAGRAPHS[4:]
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").startswith(
        "\n\n".join(first + PARAGRAPHS[1:]).upper())
