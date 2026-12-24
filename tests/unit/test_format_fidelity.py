"""Text that chunking or tag protection altered before the model saw it.

- TXT-13: tags quoted in an HTML comment broke the whole chapter.
- TXT-14: an oversized paragraph was cut inside "3.14" and "www.example.com".
- TXT-16: Chinese and Japanese were cut mid-sentence, sometimes in a marker.
- TXT-18: "[id0]" printed in the book was taken for one of our placeholders.

The model is an echo, so the output must equal the source.
"""
import re
import zipfile

import pytest
from docx import Document
from lxml import etree

from src.core.adapters import translate_file
from src.core.chunking.reassembly import join_inline, join_pieces
from src.core.chunking.token_chunker import TokenChunker
from src.core.common.plain_text_pipeline import build_plain_segments
from src.core.epub.document_chunking import chunk_body_html
from src.core.epub.text_splitter import TextSplitter
from tests.characterization import fake_llm
from tests.job_helpers import make_ctx, make_job
from src.persistence.checkpoint_manager import CheckpointManager

XHTML = "http://www.w3.org/1999/xhtml"


@pytest.fixture
def echo(monkeypatch):
    fake_llm.install(monkeypatch)


@pytest.fixture
def cm(tmp_path):
    manager = CheckpointManager(db_path=str(tmp_path / "jobs.db"))
    yield manager
    manager.close()


def _write_epub(path, body):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("book.opf",
                   '<package xmlns="http://www.idpf.org/2007/opf" version="2.0"><metadata '
                   'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>T</dc:title>'
                   '<dc:language>en</dc:language></metadata><manifest><item id="c" href="c.xhtml" '
                   'media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/>'
                   '</spine></package>')
        z.writestr("c.xhtml", f'<html xmlns="{XHTML}"><head><title>T</title></head>'
                              f'<body>{body}</body></html>')


async def _translate(src, out, cm, **fields):
    result = await translate_file(
        make_job(str(src), str(out), **fields),
        make_ctx(translation_id="job", checkpoint_manager=cm))
    return result


async def _epub_paragraphs(tmp_path, cm, body, **fields):
    src, out = tmp_path / "in.epub", tmp_path / "out.epub"
    _write_epub(src, body)
    result = await _translate(src, out, cm, **fields)
    assert result.ok, result
    with zipfile.ZipFile(out) as z:
        root = etree.fromstring(z.read("c.xhtml"))
    paragraphs = ["".join(p.xpath(".//text()"))
                  for p in root.iter(f"{{{XHTML}}}p")]
    return paragraphs, etree.tostring(root, encoding="unicode")


# --- TXT-13 -----------------------------------------------------------------

@pytest.mark.asyncio
async def test_epub_comment_quoting_tags_does_not_block_the_chapter(tmp_path, cm, echo):
    comment = "<!-- <p>old <b>draft</p> a > b -->"
    paragraphs, markup = await _epub_paragraphs(
        tmp_path, cm, f"<p>First one.</p>{comment}<p>Second {comment}one.</p>")
    assert paragraphs[:2] == ["First one.", "Second one."]
    assert "".join(markup.split()).count("".join(comment.split())) == 2


def test_comment_is_never_sent_to_the_model():
    prepared = chunk_body_html("<p>Hello</p><!-- <p>secret</p> --><p>Bye</p>", 400)
    assert [c["text"] for c in prepared.chunks] == ["[id0]Hello[id1]Bye[id2]"]


# --- TXT-14 -----------------------------------------------------------------

TRICKY = ("The value of pi is 3.14 today... or so they say. See www.example.com for more: it "
          "opens at 10:30 sharp.  Two spaces here. He said “Stop.” Then he left (at last.) "
          "Mr. Smith agreed... and that was the end.")


@pytest.mark.parametrize("text", [TRICKY, "他说：“走吧。”然后离开了！真的吗？是的。" * 4],
                         ids=["latin", "chinese"])
def test_sentence_cuts_give_the_source_back(text):
    chunks = TokenChunker(max_tokens=20).chunk_text(text)
    assert len(chunks) > 2
    assert "".join(c["join_with"] + c["main_content"] for c in chunks) == text


@pytest.mark.asyncio
async def test_txt_with_an_oversized_paragraph_keeps_its_punctuation(tmp_path, cm, echo):
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(TRICKY, encoding="utf-8")
    await _translate(src, out, cm, max_tokens_per_chunk=20)
    assert "3.14 today... or" in out.read_text(encoding="utf-8")
    assert "www.example.com" in out.read_text(encoding="utf-8")


def test_plain_text_mode_segments_keep_the_source_punctuation():
    segments = build_plain_segments([TRICKY], 20)
    assert len(segments) > 2
    assert " ".join(s["text"] for s in segments).split() == TRICKY.split()


def test_translations_of_touching_sentences_are_separated_when_the_script_needs_it():
    assert join_inline(["It ends.", "Next.", " Then[id3]", "more"]) == "It ends. Next. Then[id3]more"
    assert join_inline(["終わり。", "次。"]) == "終わり。次。"
    assert join_pieces(["It ends.", "Next."]) == "It ends. Next."
    assert join_pieces(["“走吧。”", "他说。"]) == "“走吧。”他说。"


# --- TXT-16 -----------------------------------------------------------------

def test_cjk_segment_is_cut_after_its_sentences():
    sentence = "彼は静かに部屋を出て「さようなら。」と[id7]言った[id8]。"
    segment = sentence * 12
    pieces = TextSplitter(60, TokenChunker(60)).split_oversized_segment(segment)
    assert len(pieces) > 3
    assert "".join(pieces) == segment
    assert all(piece.endswith(("。」", "。")) for piece in pieces)


def test_forced_cut_never_falls_inside_a_marker():
    segment = "".join(f"漢字漢字[id{n}]" for n in range(100, 160))
    for limit in range(15, 40):
        pieces = TextSplitter(limit, TokenChunker(limit)).split_oversized_segment(segment)
        assert len(pieces) > 1
        assert "".join(pieces) == segment
        assert sum(len(re.findall(r"\[id\d+\]", piece)) for piece in pieces) == 60


# --- TXT-18 -----------------------------------------------------------------

LITERAL = ["See [id0] and [id12] in the log.", "[id1]", "Then <b>x[id2]</b> ends."]
LITERAL_TEXT = ["See [id0] and [id12] in the log.", "[id1]", "Then x[id2] ends."]


@pytest.mark.asyncio
@pytest.mark.parametrize("plain", [False, True])
async def test_epub_keeps_placeholders_printed_in_the_book(tmp_path, cm, echo, plain):
    body = "".join(f"<p>{p}</p>" for p in LITERAL)
    paragraphs, _ = await _epub_paragraphs(
        tmp_path, cm, body, prompt_options={"plain_text_mode": plain})
    assert paragraphs[:3] == LITERAL_TEXT


@pytest.mark.asyncio
async def test_docx_keeps_placeholders_printed_in_the_document(tmp_path, cm, echo):
    src, out = tmp_path / "in.docx", tmp_path / "out.docx"
    document = Document()
    for text in LITERAL_TEXT:
        document.add_paragraph(text)
    document.save(src)
    await _translate(src, out, cm)
    assert [p.text for p in Document(out).paragraphs] == LITERAL_TEXT


def test_placeholder_made_up_by_the_model_is_removed():
    from src.core.epub.tag_preservation import TagPreserver
    assert TagPreserver().restore_tags("[id0]Hi [id9]you[id1]", {"[id0]": "<p>", "[id1]": "</p>"}) \
        == "<p>Hi you</p>"
