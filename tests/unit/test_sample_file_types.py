"""Sample & Compare must read every file type the Translate tab accepts (#365)."""

from pathlib import Path
from typing import get_args

import pytest

from src.api.blueprints import sample_routes
from src.utils.file_detector import FileType, detect_file_type

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FB2_FIXTURE = FIXTURES / "fb2" / "sample.fb2"
TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "src" / "web" / "templates" / "translation_interface.html"
)


class TestFb2Extraction:
    def test_extracts_block_text_without_markup(self):
        text = sample_routes._extract_plain_text(str(FB2_FIXTURE), "fb2")

        assert "Chapter 1. Arrival" in text
        assert "The previous keeper, Mr. Hale, met her on the jetty." in text
        # Inline formatting is flattened, nothing of the XML leaks through.
        assert "the ledger of passing ships" in text
        assert "<" not in text and "l:href" not in text
        # One block per paragraph.
        assert "\n\n" in text

    def test_source_units_are_chunked(self):
        units = sample_routes._load_source_units(str(FB2_FIXTURE), detect_file_type(str(FB2_FIXTURE)))

        assert units
        assert "Chapter 1. Arrival" in "".join(u["main_content"] for u in units)

    def test_decodes_legacy_encoding(self, tmp_path):
        xml = (
            '<?xml version="1.0" encoding="windows-1251"?>'
            '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">'
            "<body><section><p>Привет, мир</p></section></body></FictionBook>"
        )
        path = tmp_path / "ru.fb2"
        path.write_bytes(xml.encode("windows-1251"))

        assert sample_routes._extract_plain_text(str(path), "fb2") == "Привет, мир"

    def test_invalid_fb2_is_a_value_error(self, tmp_path):
        path = tmp_path / "bad.fb2"
        path.write_bytes(b"<html><body>nope</body></html>")

        with pytest.raises(ValueError, match="Invalid FB2"):
            sample_routes._extract_plain_text(str(path), "fb2")


class TestEveryDetectedTypeIsHandled:
    @pytest.mark.parametrize("file_type", [t for t in get_args(FileType) if t != "srt"])
    def test_no_type_is_rejected_as_unsupported(self, file_type, tmp_path):
        # A missing/invalid file may fail for other reasons, never as "unsupported".
        path = tmp_path / f"empty.{file_type}"
        path.write_bytes(b"")
        try:
            sample_routes._extract_plain_text(str(path), file_type)
        except Exception as exc:
            assert "Unsupported file type" not in str(exc)


class TestSampleFilePicker:
    @pytest.mark.parametrize("ext", [".txt", ".md", ".markdown", ".epub", ".srt", ".docx", ".pdf", ".pgn", ".fb2"])
    def test_picker_accepts_extension(self, ext):
        html = TEMPLATE.read_text(encoding="utf-8")
        line = next(l for l in html.splitlines() if 'id="sampleFileInput"' in l)

        assert ext in line.split('accept="')[1].split('"')[0].split(",")
