"""An SRT cue written a little differently must not vanish (TXT-7).

parse_srt used to skip, without a word, every block that was not exactly
"number / 00:00:01,000 --> 00:00:02,000 / text": the cue was missing from the
translated file and the job ended as completed.
"""
import pytest

from src.core.srt_processor import SRTProcessor

CUE_1 = "1\n00:00:01,000 --> 00:00:02,000\nHello\n"
CUE_3 = "3\n00:00:05,000 --> 00:00:06,000\nBye\n"


def _parse(text):
    processor = SRTProcessor()
    return processor.parse_srt(text), processor.parse_warnings


@pytest.mark.parametrize("cue", [
    "2\n00:00:03.000 --> 00:00:04.000\nMiddle\n",
    "2\n0:00:03,000 --> 0:00:04,000\nMiddle\n",
    "2\n00:03,000 --> 00:04,000\nMiddle\n",
    "2\n00:00:03 --> 00:00:04\nMiddle\n",
    "2\n00:00:03, 000 --> 00:00:04, 000\nMiddle\n",
    "2\n\n00:00:03,000 --> 00:00:04,000\nMiddle\n",
    "2\n00:00:03,000 --> 00:00:04,000\n\nMiddle\n",
    "2\n00:00:03,000 --> 00:00:04,000 X1:40 Y1:20\nMiddle\n",
    "2\n00:00:03,000 --> 00:00:04,000 Middle\n",
    "00:00:03,000 --> 00:00:04,000\nMiddle\n",
], ids=["dot", "short-hour", "no-hour", "no-millis", "space", "blank-after-number",
        "blank-before-text", "coordinates", "text-on-timing-line", "no-number"])
def test_cue_with_an_unusual_header_is_kept(cue):
    cues, warnings = _parse("\n".join([CUE_1, cue, CUE_3]))
    assert [(c["number"], c["start_time"], c["end_time"], c["text"]) for c in cues] == [
        ("1", "00:00:01,000", "00:00:02,000", "Hello"),
        ("2", "00:00:03,000", "00:00:04,000", "Middle"),
        ("3", "00:00:05,000", "00:00:06,000", "Bye"),
    ]
    assert warnings == []


def test_blank_line_inside_a_cue_keeps_the_second_half():
    cues, _ = _parse("1\n00:00:01,000 --> 00:00:02,000\nfirst\n\nsecond\n\n" + CUE_3)
    assert [c["text"] for c in cues] == ["first\n\nsecond", "Bye"]


def test_missing_blank_line_between_two_cues():
    cues, _ = _parse(CUE_1 + CUE_3)
    assert [(c["number"], c["text"]) for c in cues] == [("1", "Hello"), ("3", "Bye")]


def test_number_ending_a_text_is_not_taken_for_the_next_cue_number():
    cues, _ = _parse("00:00:01,000 --> 00:00:02,000\nIn\n1984\n\n00:00:03,000 --> 00:00:04,000\nBye\n")
    assert [(c["number"], c["text"]) for c in cues] == [("1", "In\n1984"), ("2", "Bye")]


def test_cue_without_text_stays_in_the_file_but_is_not_sent():
    processor = SRTProcessor()
    cues = processor.parse_srt(CUE_1 + "\n2\n00:00:03,000 --> 00:00:04,000\n\n" + CUE_3)
    assert [c["text"] for c in cues] == ["Hello", "", "Bye"]
    groups = processor.group_subtitles_for_translation(cues)
    assert [[c["number"] for c in group] for group in groups] == [["1", "3"]]


def test_own_signature_is_not_read_as_text(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "ATTRIBUTION_ENABLED", True)
    processor = SRTProcessor()
    written = processor.reconstruct_srt(processor.parse_srt(CUE_1 + "\n" + CUE_3))
    assert "# Translated with" in written
    assert [c["text"] for c in processor.parse_srt(written)] == ["Hello", "Bye"]


def test_what_cannot_be_read_is_reported():
    _, warnings = _parse("Episode one\n\n" + CUE_1 + "\n2\n00:xx:03 --> 00:00:04\nMiddle\n")
    assert len(warnings) == 2
    assert "Episode one" in warnings[0]
    assert "00:xx:03" in warnings[1]


def test_upload_check_accepts_what_the_parser_reads(tmp_path):
    from src.utils.security import SecureFileHandler
    path = tmp_path / "a.srt"
    path.write_text("1\n0:00:01.000 --> 0:00:02.000\nHello\n", encoding="utf-8")
    result = SecureFileHandler(tmp_path)._validate_srt_file(path)
    assert result.is_valid, result.error_message
