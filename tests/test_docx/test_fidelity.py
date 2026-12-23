"""What a DOCX lost on its way through the translation (TXT-9, TXT-12).

Headings, list items and table cells wrote their bare text while paragraphs
kept breaks, formats and pictures; Plain Text Mode skipped every piece of text
Word stores inside a wrapper (tracked insertion, content control).
"""
import io
import struct
import zlib

import pytest
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches

from src.core.docx.converter import DocxHtmlConverter
from src.core.docx.plain_extractor import build_minimal_docx, extract_plain_paragraphs


def _png(shade: int) -> io.BytesIO:
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))
    return io.BytesIO(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
                      + chunk(b"IDAT", zlib.compress(bytes([0, shade, shade] * 2))) + chunk(b"IEND", b""))


def _round_trip(document, tmp_path):
    source, output = str(tmp_path / "in.docx"), str(tmp_path / "out.docx")
    document.save(source)
    converter = DocxHtmlConverter()
    html, metadata = converter.to_html(source)
    converter.from_html(html, metadata, output, source_docx_path=source)
    return Document(output)


def _from_html(html, tmp_path):
    output = str(tmp_path / "out.docx")
    DocxHtmlConverter().from_html(html, {}, output)
    return Document(output)


def _pictures(element):
    return [(int(e.get("cx")), int(e.get("cy"))) for e in element.iter(qn("wp:extent"))]


def test_line_breaks_survive_everywhere(tmp_path):
    document = Document()
    document.add_paragraph("one\ntwo")
    document.add_heading("three\nfour", 1)
    document.add_paragraph("five\nsix", style="List Bullet")
    document.add_table(1, 1).cell(0, 0).text = "seven\neight"
    out = _round_trip(document, tmp_path)
    assert [p.text for p in out.paragraphs] == ["one\ntwo", "three\nfour", "five\nsix"]
    assert [p.style.name for p in out.paragraphs] == ["Normal", "Heading 1", "List Bullet"]
    assert out.tables[0].cell(0, 0).text == "seven\neight"


def test_cell_keeps_its_paragraphs_lists_and_formats(tmp_path):
    document = Document()
    cell = document.add_table(1, 2).cell(0, 0)
    cell.text = "First"
    cell.add_paragraph().add_run("Second").bold = True
    cell.add_paragraph("Item", style="List Bullet")
    out = _round_trip(document, tmp_path).tables[0].cell(0, 0)
    assert [(p.text, p.style.name) for p in out.paragraphs] == [
        ("First", "Normal"), ("Second", "Normal"), ("Item", "List Bullet")]
    assert out.paragraphs[1].runs[0].bold


def test_pictures_of_headings_items_and_cells_keep_their_own_size(tmp_path):
    document = Document()
    document.add_heading("Title ", 1).add_run().add_picture(_png(10), width=Inches(1))
    document.add_paragraph("Item ", style="List Bullet").add_run().add_picture(_png(20), width=Inches(2))
    table = document.add_table(1, 1)
    table.cell(0, 0).paragraphs[0].add_run().add_picture(_png(30), width=Inches(3))
    document.add_paragraph().add_run().add_picture(_png(40), width=Inches(4))
    expected = _pictures(document.element.body)
    assert len(expected) == 4
    out = _round_trip(document, tmp_path)
    assert _pictures(out.element.body) == expected


def test_picture_lost_by_the_translation_does_not_shift_the_sizes(tmp_path):
    document = Document()
    document.add_paragraph().add_run().add_picture(_png(10), width=Inches(1))
    document.add_paragraph().add_run().add_picture(_png(20), width=Inches(2))
    source, output = str(tmp_path / "in.docx"), str(tmp_path / "out.docx")
    document.save(source)
    converter = DocxHtmlConverter()
    html, metadata = converter.to_html(source)
    converter.from_html(html[html.index("</p>") + 4:], metadata, output)
    assert _pictures(Document(output).element.body) == [(Inches(2), Inches(2))]


def test_list_item_with_several_paragraphs_has_one_bullet(tmp_path):
    out = _from_html("<ul><li><p>One</p><p>Two</p><ul><li>Deep</li></ul></li></ul>", tmp_path)
    assert [(p.text, p.style.name) for p in out.paragraphs] == [
        ("One", "List Bullet"), ("Two", "List Continue"), ("Deep", "List Bullet 2")]


def test_text_left_between_blocks_is_kept(tmp_path):
    out = _from_html("<p>One</p>stray <strong>text</strong><p>Two</p>", tmp_path)
    assert [p.text for p in out.paragraphs] == ["One", "stray text", "Two"]


def test_equation_next_to_a_line_break_keeps_the_rest_of_its_run(tmp_path):
    document = Document()
    document.add_paragraph("x")
    path = str(tmp_path / "eq.docx")
    paragraph = document.paragraphs[0]
    paragraph.clear()
    paragraph.add_run("before\nsee __TTBLLEQ0EQTTBLL__ here\nafter").bold = True
    document.save(path)
    omml = ('<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            '<m:r><m:t>E</m:t></m:r></m:oMath>')
    DocxHtmlConverter()._restore_equations(path, {0: omml})
    paragraph = Document(path).paragraphs[0]
    assert paragraph.text == "before\nsee  here\nafter"
    assert all(run.bold for run in paragraph.runs)
    assert len(paragraph._p.findall(".//" + qn("m:oMath"))) == 1


# --- Plain Text Mode ---------------------------------------------------------

def _wrapped_run(kind, text):
    run = f"<w:r><w:t xml:space='preserve'>{text}</w:t></w:r>"
    if kind == "sdt":
        run = f"<w:sdtPr/><w:sdtContent>{run}</w:sdtContent>"
    return parse_xml(f"<w:{kind} {nsdecls('w')}>{run}</w:{kind}>")


@pytest.mark.parametrize("kind", ["ins", "moveTo", "sdt", "smartTag", "fldSimple"])
def test_plain_mode_reads_wrapped_text(kind, tmp_path):
    document = Document()
    paragraph = document.add_paragraph("Start ")
    paragraph._p.append(_wrapped_run(kind, "middle "))
    paragraph.add_run("end")
    document.save(str(tmp_path / "in.docx"))
    assert extract_plain_paragraphs(str(tmp_path / "in.docx")).paragraphs_text == ["Start middle end"]


def test_plain_mode_leaves_deleted_text_out(tmp_path):
    document = Document()
    paragraph = document.add_paragraph("Kept")
    paragraph._p.append(_wrapped_run("moveFrom", " moved away"))
    paragraph._p.append(parse_xml(
        f"<w:del {nsdecls('w')}><w:r><w:delText> deleted</w:delText></w:r></w:del>"))
    document.save(str(tmp_path / "in.docx"))
    assert extract_plain_paragraphs(str(tmp_path / "in.docx")).paragraphs_text == ["Kept"]


def test_plain_mode_reads_rows_and_cells_in_content_controls(tmp_path):
    document = Document()
    table = document.add_table(2, 2)
    for i, cell in enumerate(table._cells):
        cell.text = f"c{i}"

    def wrap(element):
        control, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
        element.addprevious(control)
        control.append(content)
        content.append(element)

    wrap(table.rows[0].cells[1]._tc)
    wrap(table._tbl.findall(qn("w:tr"))[1])
    source, output = str(tmp_path / "in.docx"), str(tmp_path / "out.docx")
    document.save(source)
    content = extract_plain_paragraphs(source)
    assert content.paragraphs_text == ["c0", "c1", "c2", "c3"]
    build_minimal_docx(content.paragraphs_text, content, output)
    assert [c.text for c in Document(output).tables[0]._cells] == ["c0", "c1", "c2", "c3"]
