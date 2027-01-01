"""Regression tests: TOC labels keep titles that span several blocks.

A chapter often opens with its number and its title in two blocks ("Chapter 1"
then "What Is an Index?") while the TOC shows both. The label used to become
the first heading alone, and the nav pass stopped at the first link holding
inline markup, leaving every later label in the source language.
"""
import asyncio
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from lxml import etree

import src.core.epub.translator as translator_module
from src.config import INPUT_TAG_IN, INPUT_TAG_OUT
from src.core.epub.translator import translate_epub_file
from src.core.job import JobStatus
from src.core.llm.base import LLMResponse

from tests.job_helpers import make_ctx, make_job
from tests.unit.epub.conftest import _disable_attribution, _read, _write, _zip_dir_as_epub

XHTML = '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'


def _build_book(root: Path, chapters) -> Path:
    """An EPUB 3 with an NCX; ``chapters`` are (label markup, body) pairs."""
    items, spine, points, links = "", "", "", ""
    for n, (label, body) in enumerate(chapters, 1):
        _write(root / f"ch{n}.xhtml",
               f"{XHTML}<head><title>Book</title></head><body>{body}</body></html>")
        text = re.sub(r"<[^>]+>", "", label)
        items += f'<item id="c{n}" href="ch{n}.xhtml" media-type="application/xhtml+xml"/>'
        spine += f'<itemref idref="c{n}"/>'
        points += f'<navPoint><navLabel><text>{text}</text></navLabel><content src="ch{n}.xhtml"/></navPoint>'
        links += f'<li><a href="ch{n}.xhtml">{label}</a></li>'
    _write(root / "META-INF" / "container.xml",
           '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0"><rootfiles>'
           '<rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
    _write(root / "mimetype", "application/epub+zip")
    _write(root / "book.opf",
           '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/><manifest>'
           '<item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>'
           '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
           f'{items}</manifest><spine toc="ncx">{spine}</spine></package>')
    _write(root / "toc.ncx",
           f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>{points}</navMap></ncx>')
    _write(root / "nav.xhtml",
           f'{XHTML}<head><title>Book</title></head><body><nav epub:type="toc"><ol>{links}</ol></nav></body></html>')
    return root


def _upper_llm_client() -> MagicMock:
    """Fake translator: upper-cases the source text, so translation is visible."""
    client = MagicMock()
    client.context_window = 2048

    async def generate(user_prompt, system_prompt=None, **kwargs):
        content = user_prompt.split(INPUT_TAG_IN)[-1].split(INPUT_TAG_OUT)[0].strip("\n")
        content = re.sub(r"\[id\d+\]|[^\[]+", lambda m: m.group() if m.group()[0] == "[" else m.group().upper(),
                         content)
        return LLMResponse(content=content, prompt_tokens=10, completion_tokens=10,
                           context_used=20, context_limit=4096, was_truncated=False)

    client.generate = generate
    client.extract_translation = lambda response: response
    return client


@pytest.fixture
def toc_labels(tmp_path, monkeypatch):
    """Translate a book and return its TOC labels (the same in NCX and nav)."""
    monkeypatch.setattr(translator_module, "create_llm_client",
                        lambda *args, **kwargs: _upper_llm_client())
    _disable_attribution(monkeypatch)

    def translate(chapters, **prompt_options):
        book = _zip_dir_as_epub(_build_book(tmp_path / "src", chapters), tmp_path / "in.epub")
        output = tmp_path / "out.epub"
        result = asyncio.run(translate_epub_file(
            make_job(str(book), str(output), prompt_options=prompt_options), make_ctx()))
        assert result.status is JobStatus.COMPLETED
        ncx = etree.fromstring(_read(output, "toc.ncx").encode())
        nav = etree.fromstring(_read(output, "nav.xhtml").encode())
        labels = ["".join(a.itertext()) for a in nav.iter("{*}a")]
        assert labels == [text.text for text in ncx.iter("{*}text")]
        return labels

    return translate


@pytest.mark.parametrize("label,body,expected", [
    # Two headings in a row.
    ("Chapter 1: What Is an Index?",
     "<h1>Chapter 1</h1><h1>What Is an Index?</h1><p>Text.</p>", "CHAPTER 1: WHAT IS AN INDEX?"),
    # An hgroup holding a heading and a paragraph.
    ("I. Mosque", "<section><hgroup><h2>I</h2><p>Mosque</p></hgroup><p>Text.</p></section>", "I. MOSQUE"),
    # The number above the heading.
    ("Chapter 1 - The Well", '<div><p class="num">Chapter 1</p></div><h1>The Well</h1><p>Text.</p>',
     "CHAPTER 1 - THE WELL"),
    # Only the title is in the TOC.
    ("The Well", "<h1>Chapter 1</h1><h2>The Well</h2><p>Text.</p>", "THE WELL"),
    # A line break inside a heading is a space.
    ("Chapter 1 The Old Well", "<h1>Chapter 1</h1><h2>The Old<br/>Well</h2><p>Text.</p>",
     "CHAPTER 1 THE OLD WELL"),
    # Invisible characters do not count.
    ("I: Rope\u2014Cat", "<h2>I</h2><p>Rope\u2060\u2014Cat</p><p>Text.</p>", "I: ROPE\u2014CAT"),
    # One heading, as before.
    ("The Well", "<h1>The Well</h1><p>Text.</p>", "THE WELL"),
    # The label is not in the document: first heading, as before.
    ("Start reading", "<h1>Chapter 1</h1><h2>The Well</h2><p>Text.</p>", "CHAPTER 1"),
    # Its text stands at two places: first heading, as before.
    ("The Well", "<h1>Chapter 1</h1><p>The Well</p><p>Text.</p><p>The Well</p>", "CHAPTER 1"),
])
def test_label_is_rebuilt_from_the_lines_it_spells(toc_labels, label, body, expected):
    assert toc_labels([(label, body)]) == [expected]


def test_links_after_one_with_markup_are_translated(toc_labels):
    chapters = [(f"<span>{number}</span>: {title}", f"<h2>{number}</h2><p>{title}</p><p>Text.</p>")
                for number, title in (("I", "The well"), ("II", "The rope"), ("III", "The cat"))]
    assert toc_labels(chapters) == ["I: THE WELL", "II: THE ROPE", "III: THE CAT"]


def test_label_is_kept_when_the_lines_were_merged(toc_labels):
    """Plain Text Mode joins the hgroup: the title must not be dropped."""
    body = "<hgroup><h2>I</h2><p>The well</p></hgroup><p>Text.</p>"
    assert toc_labels([("I: The well", body)], plain_text_mode=True) == ["I: The well"]
