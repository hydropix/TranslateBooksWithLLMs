"""A blank line holding spaces or tabs must still end an SRT cue.

parse_srt split cues on an exact "\n\n", so a separator such as "\n \n" (left by
subtitle editors that pad blank lines) kept the next cue's number and timecode
inside the previous cue's text: the second cue vanished from the cue list and
its raw header was sent to the LLM as text to translate.
"""
import pytest

from src.core.srt_processor import SRTProcessor


@pytest.mark.parametrize("separator", ["\n \n", "\n\t\n", "\r\n \r\n", "\n  \n\n"])
def test_parse_srt_splits_cues_on_whitespace_only_line(separator):
    srt = (
        "1\n00:00:01,000 --> 00:00:02,000\nمرحبا بالعالم"
        + separator
        + "2\n00:00:03,000 --> 00:00:04,000\nHello\n"
    )
    subtitles = SRTProcessor().parse_srt(srt)
    assert [s["number"] for s in subtitles] == ["1", "2"]
    assert subtitles[0]["text"] == "مرحبا بالعالم"
    assert subtitles[1]["text"] == "Hello"


def test_parse_srt_accepts_trailing_space_after_cue_number():
    srt = "1 \n00:00:01,000 --> 00:00:02,000\nHello\n\n2\t\n00:00:03,000 --> 00:00:04,000\nBye\n"
    subtitles = SRTProcessor().parse_srt(srt)
    assert [s["number"] for s in subtitles] == ["1", "2"]


def test_parse_srt_keeps_whitespace_only_line_inside_cue_text():
    srt = "1\n00:00:01,000 --> 00:00:02,000\nfirst\n \nsecond\n\n2\n00:00:03,000 --> 00:00:04,000\nBye\n"
    subtitles = SRTProcessor().parse_srt(srt)
    assert [s["number"] for s in subtitles] == ["1", "2"]
    assert subtitles[0]["text"] == "first\n \nsecond"
