"""
Regression tests for issue #382: Plain Text Mode merged every paragraph of a
multi-paragraph <blockquote> into one line.

`blockquote` sat in BLOCK_TAGS, so `_collect_block` treated it as a leaf and
`_extract_text_keep_inline` flattened all of its children — nested <p> included
— into one paragraph string; the rebuild then emitted a single <blockquote>
holding the whole letter. A blockquote that holds block-level children is now
descended into like a container: each inner block is its own paragraph, and the
rebuild wraps the group back in a <blockquote> carrying the source attributes.
A blockquote whose content is inline only stays one block, as before.
"""
import zipfile
from pathlib import Path

import pytest
from lxml import etree

from src.core.epub.plain_extractor import (
    extract_plain_paragraphs,
    replace_body_with_paragraphs,
)

import src.core.epub.translator as translator_module
from src.core.epub.translator import translate_epub_file

from tests.unit.epub.conftest import (
    REAL_CSS,
    _build_cjk_epub_dir,
    _disable_attribution,
    _echo_llm_client,
    _write,
    _zip_dir_as_epub,
)
from tests.job_helpers import make_ctx, make_job


XHTML_NS = "http://www.w3.org/1999/xhtml"


def _parse_body(body_inner: str) -> etree._Element:
    doc = f"""<html xmlns="{XHTML_NS}"><body>{body_inner}</body></html>"""
    root = etree.fromstring(doc.encode("utf-8"))
    return root.find(f"{{{XHTML_NS}}}body")


def _extract(body_inner: str):
    return extract_plain_paragraphs(_parse_body(body_inner))


def _tags(elem: etree._Element):
    return [child.tag.split("}")[-1] for child in elem]


def _texts(elem: etree._Element):
    return ["".join(child.itertext()) for child in elem]


LETTER = (
    '<blockquote class="letter" id="bq1">'
    '<p class="salutation"><em>Dear Dr. &amp; Dr. Granger,</em></p>'
    '<p class="body">I apologize for the necessary impropriety of addressing you in print.</p>'
    '<p class="signature">Yours, Hermione</p>'
    '</blockquote>'
)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def test_blockquote_with_paragraphs_extracts_each_paragraph():
    """The exact shape reported in the issue: 3 <p> inside one <blockquote>."""
    paragraphs, tags, _images, _attrib = _extract(LETTER)

    assert paragraphs == [
        "Dear Dr. & Dr. Granger,",
        "I apologize for the necessary impropriety of addressing you in print.",
        "Yours, Hermione",
    ]
    assert tags == ["p", "p", "p"]


def test_blockquote_with_inline_content_only_stays_one_block():
    """A blockquote that holds text directly keeps its single blockquote block."""
    paragraphs, tags, _images, attrib = _extract(
        '<blockquote class="quote">The sea keeps what it takes.</blockquote>'
    )

    assert paragraphs == ["The sea keeps what it takes."]
    assert tags == ["blockquote"]
    assert attrib == [{"class": "quote"}]


def test_blockquote_loose_text_around_paragraphs_is_extracted_in_order():
    paragraphs, tags, _images, _attrib = _extract(
        '<blockquote class="q">Loose lead<p>Para</p>tail <b>bold</b> end</blockquote>'
    )

    assert paragraphs == ["Loose lead", "Para", "tail bold end"]
    assert tags == ["p", "p", "p"]


def test_blockquote_inner_block_tags_and_attributes_survive_extraction():
    paragraphs, tags, _images, attrib = _extract(
        '<blockquote class="letter"><p class="salutation">Dear,</p><h2>Heading</h2></blockquote>'
    )

    assert paragraphs == ["Dear,", "Heading"]
    assert tags == ["p", "h2"]
    assert attrib[0].get("class") == "salutation"
    assert attrib[1].get("class") is None


def test_blockquote_holding_only_a_div_is_descended_into():
    paragraphs, tags, _images, _attrib = _extract(
        '<blockquote class="q"><div class="calibre8">Quoted div text</div></blockquote>'
    )

    assert paragraphs == ["Quoted div text"]
    assert tags == ["div"]


# ---------------------------------------------------------------------------
# Rebuild
# ---------------------------------------------------------------------------

def test_rebuild_wraps_inner_paragraphs_back_in_one_blockquote():
    body = _parse_body(LETTER)
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Cher Dr Granger,", "Je vous prie de m'excuser.", "Bien à vous"],
        tags, images, source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    wrapper = body[0]
    assert wrapper.tag.split("}")[-1] == "blockquote"
    assert wrapper.get("class") == "letter"
    assert wrapper.get("id") == "bq1"
    assert _tags(wrapper) == ["p", "p", "p"]
    assert _texts(wrapper) == [
        "Cher Dr Granger,", "Je vous prie de m'excuser.", "Bien à vous",
    ]


def test_rebuild_keeps_inner_paragraph_attributes_inside_the_blockquote():
    body = _parse_body(LETTER)
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Cher Dr Granger,", "Je vous prie de m'excuser.", "Bien à vous"],
        tags, images, source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    inner = list(body[0])
    assert inner[0].get("class") == "salutation"
    assert inner[1].get("class") == "body"
    assert inner[2].get("class") == "signature"


def test_rebuild_keeps_loose_paragraphs_inside_the_blockquote():
    body = _parse_body(
        '<blockquote class="q">Loose lead<p>Para</p>tail</blockquote>'
    )
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Lead FR", "Para FR", "Tail FR"], tags, images,
        source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    assert _tags(body[0]) == ["p", "p", "p"]
    assert _texts(body[0]) == ["Lead FR", "Para FR", "Tail FR"]


def test_nested_blockquotes_keep_their_nesting():
    body = _parse_body(
        '<blockquote class="outer"><p>One</p>'
        '<blockquote class="inner"><p>Two</p></blockquote>'
        '<p>Three</p></blockquote>'
    )
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Un", "Deux", "Trois"], tags, images,
        source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    outer = body[0]
    assert outer.tag.split("}")[-1] == "blockquote"
    assert outer.get("class") == "outer"
    assert _tags(outer) == ["p", "blockquote", "p"]
    assert "".join(list(outer)[0].itertext()) == "Un"
    assert list(outer)[1].get("class") == "inner"
    assert _tags(list(outer)[1]) == ["p"]
    assert _texts(list(outer)[1]) == ["Deux"]
    assert "".join(list(outer)[2].itertext()) == "Trois"


def test_blockquote_blocks_stay_separate_across_two_blockquotes():
    body = _parse_body(
        '<blockquote class="a"><p>First</p></blockquote>'
        '<p>Middle</p>'
        '<blockquote class="b"><p>Last</p></blockquote>'
    )
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Premier", "Milieu", "Dernier"], tags, images,
        source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert _tags(body) == ["blockquote", "p", "blockquote"]
    assert _texts(body[0]) == ["Premier"]
    assert _texts(body[2]) == ["Dernier"]
    assert body[0].get("class") == "a"
    assert body[2].get("class") == "b"


def test_bilingual_rebuild_keeps_both_languages_inside_the_blockquote():
    body = _parse_body(LETTER)
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["Cher Dr Granger,", "Je vous prie de m'excuser.", "Bien à vous"],
        tags, images, bilingual=True, source_paragraphs=paragraphs,
        paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    wrapper = body[0]
    assert _tags(wrapper) == ["p"] * 6
    assert wrapper.get("id") == "bq1"
    # The blockquote id is emitted once, on the wrapper, never duplicated.
    assert all(child.get("id") is None for child in wrapper)
    assert _texts(wrapper)[0] == "Dear Dr. & Dr. Granger,"
    assert _texts(wrapper)[1] == "Cher Dr Granger,"


def test_empty_translation_falls_back_inside_the_blockquote():
    body = _parse_body(LETTER)
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["", "Je vous prie de m'excuser.", ""], tags, images,
        source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    assert _texts(body[0]) == [
        "Dear Dr. & Dr. Granger,", "Je vous prie de m'excuser.", "Yours, Hermione",
    ]


def test_blockquote_without_inner_blocks_is_untouched_by_the_rebuild():
    body = _parse_body(
        '<blockquote class="quote">The sea keeps what it takes.</blockquote>'
    )
    paragraphs, tags, images, attrib = extract_plain_paragraphs(body)

    replace_body_with_paragraphs(
        body, ["La mer garde ce qu'elle prend."], tags, images,
        source_paragraphs=paragraphs, paragraphs_attrib=attrib,
    )

    assert len(body) == 1
    assert body[0].tag.split("}")[-1] == "blockquote"
    assert body[0].get("class") == "quote"
    assert body[0].text == "La mer garde ce qu'elle prend."


# ---------------------------------------------------------------------------
# End-to-end: the real EPUB adapter path
# ---------------------------------------------------------------------------

BLOCKQUOTE_CHAPTER_XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>part0011</title></head>'
    '<body class="calibre">\n'
    '<p class="calibre1">Hermione read the letter twice.</p>\n'
    '<blockquote class="calibre15">\n'
    '  <p class="calibre7"><em class="calibre12">Dear Dr. Granger,</em></p>\n'
    '  <p class="calibre7">I apologize for the necessary impropriety of addressing you in print.</p>\n'
    '  <p class="calibre7">Yours, Hermione</p>\n'
    '</blockquote>\n'
    '</body></html>\n'
)

BLOCKQUOTE_SENTENCES = (
    "Hermione read the letter twice.",
    "Dear Dr. Granger,",
    "I apologize for the necessary impropriety of addressing you in print.",
    "Yours, Hermione",
)


@pytest.fixture
def blockquote_chapter_epub(tmp_path: Path) -> Path:
    root = _build_cjk_epub_dir(tmp_path / "src_epub", REAL_CSS.read_text(encoding="utf-8"))
    _write(root / "OEBPS" / "Text" / "intro.xhtml", BLOCKQUOTE_CHAPTER_XHTML)
    return _zip_dir_as_epub(root, tmp_path / "input.epub")


@pytest.mark.asyncio
async def test_blockquote_paragraphs_survive_the_full_plain_text_pipeline(
    blockquote_chapter_epub, tmp_path, monkeypatch
):
    """With an echo LLM, the letter must come out as one blockquote of three <p>."""
    monkeypatch.setattr(
        translator_module, "create_llm_client", lambda *args, **kwargs: _echo_llm_client()
    )
    _disable_attribution(monkeypatch)

    output_epub = tmp_path / "output_plain.epub"
    await translate_epub_file(
        make_job(
            input_path=str(blockquote_chapter_epub),
            output_path=str(output_epub),
            source_language="English",
            target_language="French",
            prompt_options={"plain_text_mode": True},
        ),
        make_ctx(),
    )

    with zipfile.ZipFile(output_epub) as archive:
        output_text = archive.read("OEBPS/Text/intro.xhtml").decode("utf-8")

    parser = etree.XMLParser(recover=True)
    output_root = etree.fromstring(output_text.encode("utf-8"), parser)
    blocks = [
        el for el in output_root.iter()
        if isinstance(el.tag, str) and el.tag.split("}")[-1] == "blockquote"
    ]
    assert len(blocks) == 1
    assert _tags(blocks[0]) == ["p", "p", "p"]
    assert _texts(blocks[0]) == list(BLOCKQUOTE_SENTENCES[1:])
    body = output_root.find(f"{{{XHTML_NS}}}body")
    assert " ".join("".join(body.itertext()).split()) == " ".join(BLOCKQUOTE_SENTENCES)
