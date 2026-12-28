"""SRT translate path must retry when the LLM drops [N] index markers.

Before this fix the live SRT path (SrtAdapter + GenericTranslator) accepted
any non-empty LLM response: missing markers were only logged to the server
console, the unit was counted completed, and the affected cues silently kept
the source-language text in the output file.

Now the orchestrator validates each unit via the adapter hook, retries with
a reinforced prompt up to UNIT_VALIDATION_RETRIES times, and after
exhaustion keeps the best-effort content while marking the unit failed
(job ends 'partial', retryable like issue #204).
"""

import pytest

import src.config as config_module
import src.core.llm.factory as llm_factory_module
import src.core.translator as translator_module
from src.core.adapters.generic_translator import GenericTranslator
from src.core.adapters.srt_adapter import SrtAdapter
from src.core.srt_processor import SRTProcessor
from src.persistence.checkpoint_manager import CheckpointManager
from tests.job_helpers import make_ctx, make_job

SRT = """1
00:00:01,000 --> 00:00:02,000
alpha one

2
00:00:03,000 --> 00:00:04,000
bravo two

3
00:00:05,000 --> 00:00:06,000
charlie three
"""

COMPLETE = "[0]ALPHA UN\n[1]BRAVO DEUX\n[2]CHARLIE TROIS"
MISSING_LAST = "[0]ALPHA UN\n[1]BRAVO DEUX"


class FakeLLMClient:
    def __init__(self, **kwargs):
        pass


@pytest.fixture
def cm(tmp_path):
    manager = CheckpointManager(db_path=str(tmp_path / "jobs.db"))
    yield manager
    manager.close()


def _patch_llm(monkeypatch, responses, calls):
    """LLM stub returning responses[i] for call i (last one repeats)."""

    async def fake_request(main_content=None, **kwargs):
        calls.append({
            "content": main_content,
            "prompt_options": kwargs.get("prompt_options") or {},
        })
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr(llm_factory_module, "create_llm_provider", _fake_factory(FakeLLMClient))
    monkeypatch.setattr(
        translator_module, "generate_translation_request", fake_request
    )


async def _run(tmp_path, cm, logs=None):
    input_file = tmp_path / "in.srt"
    output_file = tmp_path / "out.srt"
    input_file.write_text(SRT, encoding="utf-8")
    adapter = SrtAdapter(str(input_file), str(output_file), {})
    translator = GenericTranslator(
        adapter=adapter, checkpoint_manager=cm, translation_id="job"
    )

    def log_callback(msg_type, message, data=None):
        if logs is not None:
            logs.append((msg_type, message))

    success = await translator.translate(
        make_job(source_language="English", target_language="French", model="fake-model", provider="ollama"),
        make_ctx(log_callback=log_callback),
    )
    return success, output_file


@pytest.mark.asyncio
async def test_validate_unit_translation_detects_missing_markers(tmp_path):
    input_file = tmp_path / "in.srt"
    input_file.write_text(SRT, encoding="utf-8")
    adapter = SrtAdapter(str(input_file), str(tmp_path / "out.srt"), {})
    assert await adapter.prepare_for_translation()

    assert adapter.validate_unit_translation("block_0", COMPLETE) is None
    feedback = adapter.validate_unit_translation("block_0", MISSING_LAST)
    assert feedback is not None and "[2]" in feedback
    feedback = adapter.validate_unit_translation("block_0", "no markers at all")
    assert feedback is not None
    assert "[0]" in feedback and "[1]" in feedback and "[2]" in feedback


@pytest.mark.asyncio
async def test_missing_marker_retries_then_succeeds(tmp_path, cm, monkeypatch):
    calls = []
    logs = []
    _patch_llm(monkeypatch, [MISSING_LAST, COMPLETE], calls)

    success, output_file = await _run(tmp_path, cm, logs)

    assert success is True
    assert len(calls) == 2
    # The retry prompt is reinforced with the exact missing markers.
    retry_instructions = calls[1]["prompt_options"].get("custom_instructions", "")
    assert "[2]" in retry_instructions
    # The validation failure is reported through the log callback.
    assert any(t == "unit_validation_failed" for t, _ in logs)

    output = output_file.read_text(encoding="utf-8")
    assert "CHARLIE TROIS" in output
    assert cm.get_job("job")["status"] == "completed"


@pytest.mark.asyncio
async def test_persistent_missing_marker_marks_unit_failed(
    tmp_path, cm, monkeypatch
):
    monkeypatch.setattr(config_module, "UNIT_VALIDATION_RETRIES", 2)
    calls = []
    logs = []
    _patch_llm(monkeypatch, [MISSING_LAST], calls)

    success, output_file = await _run(tmp_path, cm, logs)

    assert success is False
    assert len(calls) == 3  # 1 attempt + 2 retries
    assert any(t == "unit_validation_exhausted" for t, _ in logs)

    # The job is partial and the unit is recorded failed, hence retryable.
    assert cm.get_job("job")["status"] == "partial"
    assert cm.load_checkpoint("job")["failed_chunk_indices"] == [0]

    # Best effort: the cues that did come back are translated, the missing
    # one keeps its source text instead of inheriting a neighbor's.
    output = output_file.read_text(encoding="utf-8")
    assert "ALPHA UN" in output
    assert "BRAVO DEUX" in output
    assert "charlie three" in output


@pytest.mark.asyncio
async def test_complete_response_does_not_retry(tmp_path, cm, monkeypatch):
    calls = []
    _patch_llm(monkeypatch, [COMPLETE], calls)

    success, output_file = await _run(tmp_path, cm)

    assert success is True
    assert len(calls) == 1
    assert cm.get_job("job")["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    "[0]\n[1]\n[2]CHARLIE TROIS",
    "[0]ALPHA UN [1] BRAVO DEUX [2]",
    "Voici : [2] [1] [0]",
], ids=["empty-markers", "empty-last", "markers-without-text"])
async def test_markers_without_their_text_are_missing(tmp_path, answer):
    """The markers were all "present", yet cues kept their source text (TXT-7)."""
    input_file = tmp_path / "in.srt"
    input_file.write_text(SRT, encoding="utf-8")
    adapter = SrtAdapter(str(input_file), str(tmp_path / "out.srt"), {})
    assert await adapter.prepare_for_translation()
    assert adapter.validate_unit_translation("block_0", answer) is not None


@pytest.mark.asyncio
async def test_glued_markers_are_read_as_separate_cues(tmp_path, cm, monkeypatch):
    calls = []
    _patch_llm(monkeypatch, ["<answer>[0]ALPHA UN.[1]BRAVO [9] DEUX.[2]CHARLIE TROIS."], calls)

    success, output_file = await _run(tmp_path, cm)

    assert success is True
    assert len(calls) == 1
    cues = SRTProcessor().parse_srt(output_file.read_text(encoding="utf-8"))
    assert [c["text"] for c in cues] == [
        "ALPHA UN.", "BRAVO [9] DEUX.", "CHARLIE TROIS."]


@pytest.mark.asyncio
async def test_cue_without_words_is_not_required(tmp_path):
    input_file = tmp_path / "in.srt"
    input_file.write_text(SRT.replace("bravo two", "\u266a"), encoding="utf-8")
    adapter = SrtAdapter(str(input_file), str(tmp_path / "out.srt"), {})
    assert await adapter.prepare_for_translation()
    answer = "[0]ALPHA UN\n[1]\n[2]CHARLIE TROIS"
    assert adapter.validate_unit_translation("block_0", answer) is None
    assert await adapter.save_unit_translation("block_0", answer)
    assert "\u266a" in (await adapter.reconstruct_output()).decode("utf-8")


@pytest.mark.asyncio
async def test_unreadable_parts_are_logged(tmp_path, cm, monkeypatch):
    logs = []
    _patch_llm(monkeypatch, [COMPLETE], [])
    monkeypatch.setitem(globals(), "SRT", "Some title\n\n" + SRT)
    success, _ = await _run(tmp_path, cm, logs)
    assert success is True
    assert any(t == "input_warning" and "Some title" in m for t, m in logs)


@pytest.mark.asyncio
async def test_resume_of_a_job_that_had_read_fewer_cues(tmp_path):
    """The older parser skipped cue 2, so its blocks point at shifted cues."""
    input_file = tmp_path / "in.srt"
    input_file.write_text(SRT.replace("00:00:03,000 -->", "00:00:03.000 -->"), encoding="utf-8")
    adapter = SrtAdapter(str(input_file), str(tmp_path / "out.srt"), {"lines_per_block": 1})
    assert await adapter.prepare_for_translation()
    await adapter.resume_from_checkpoint({"resume_from_index": 2, "chunks": [
        {"chunk_index": 0, "status": "completed", "original_text": "[0]alpha one",
         "translated_text": "[0]ALPHA UN", "chunk_data": {"local_to_global": {"0": 0}}},
        {"chunk_index": 1, "status": "completed", "original_text": "[0]charlie three",
         "translated_text": "[0]CHARLIE TROIS", "chunk_data": {"local_to_global": {"0": 1}}},
    ]})
    assert adapter.translations == {0: "ALPHA UN"}


def _fake_factory(client_cls):
    """Stand-in for `create_llm_provider` that builds the test's fake client."""
    def build(cfg):
        return client_cls(provider_type=cfg.provider, model=cfg.model,
                          context_window=cfg.context_window, log_callback=cfg.log_callback)
    return build
