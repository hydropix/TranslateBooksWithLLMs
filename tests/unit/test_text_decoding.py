"""One decoder for TXT, Markdown and SRT (TXT-15).

Markdown replaced every byte it could not read with U+FFFD and ended as
completed; TXT and SRT refused UTF-16 files that say they are UTF-16.
"""
import pytest

from src.core.adapters.markdown_adapter import MarkdownAdapter
from src.core.adapters.srt_adapter import SrtAdapter
from src.core.adapters.txt_adapter import TxtAdapter
from src.utils.text_decoding import UnknownTextEncodingError, decode_text

SRT = "1\r\n00:00:01,000 --> 00:00:02,000\r\nUn été à Paris\r\n"
CASES = [
    (TxtAdapter, "a.txt", "Un été à Paris\r\n"),
    (MarkdownAdapter, "a.md", "# Été\r\n\r\nUn été à Paris\r\n"),
    (SrtAdapter, "a.srt", SRT),
]


async def _output(cls, name, data, tmp_path):
    path = tmp_path / name
    path.write_bytes(data)
    adapter = cls(str(path), str(tmp_path / ("out_" + name)), {})
    assert await adapter.prepare_for_translation()
    assert all("\ufffd" not in unit.content for unit in adapter.get_translation_units())
    return (await adapter.reconstruct_output()).decode("utf-8").lstrip("\ufeff")


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,name,text", CASES)
@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
async def test_marked_encodings_give_the_same_output_as_utf8(cls, name, text, encoding, tmp_path):
    expected = await _output(cls, name, text.encode("utf-8"), tmp_path)
    assert "été à Paris" in expected
    assert await _output(cls, name, text.encode(encoding), tmp_path) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,name,text", CASES)
async def test_unmarked_legacy_encoding_is_refused_with_a_clear_message(cls, name, text, tmp_path):
    path = tmp_path / name
    path.write_bytes(text.encode("cp1252"))
    adapter = cls(str(path), str(tmp_path / "out"), {})
    with pytest.raises(RuntimeError, match="Save it again as UTF-8"):
        await adapter.prepare_for_translation()


def test_error_names_the_line():
    with pytest.raises(UnknownTextEncodingError, match="line 3"):
        decode_text(b"one\ntwo\ncaf\xe9\n")


def test_previews_can_still_read_a_damaged_file():
    assert decode_text(b"caf\xe9", errors="replace") == "caf\ufffd"
