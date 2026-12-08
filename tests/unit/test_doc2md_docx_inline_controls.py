from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from paddleocr import doc2md_convert


def _wrap_in_content_control(element, identifier):
    control = OxmlElement("w:sdt")
    properties = OxmlElement("w:sdtPr")
    control_id = OxmlElement("w:id")
    control_id.set(qn("w:val"), str(identifier))
    properties.append(control_id)
    control.append(properties)
    content = OxmlElement("w:sdtContent")
    control.append(content)
    element.addprevious(control)
    content.append(element)
    return control


def test_docx_keeps_inline_content_control_values(tmp_path):
    document = Document()
    paragraph = document.add_paragraph("Name: ")
    name = paragraph.add_run("Ada Lovelace")
    name.bold = True
    _wrap_in_content_control(name._r, 101)
    paragraph.add_run(" / confirmed")

    reference = document.add_paragraph().add_run("Reference 1842")
    nested = _wrap_in_content_control(reference._r, 102)
    _wrap_in_content_control(nested, 103)

    block = document.add_paragraph("Block content control")
    _wrap_in_content_control(block._p, 104)

    cell = document.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
    cell.add_run("Status: ")
    value = cell.add_run("Reviewed")
    _wrap_in_content_control(value._r, 105)
    cell.add_run(".")

    path = tmp_path / "content-controls.docx"
    document.save(path)

    result = doc2md_convert(path)

    assert "Name: **Ada Lovelace** / confirmed" in result.markdown
    assert "Reference 1842" in result.markdown.splitlines()
    assert "Block content control" in result.markdown.splitlines()
    assert "<td>Status: Reviewed.</td>" in result.markdown
