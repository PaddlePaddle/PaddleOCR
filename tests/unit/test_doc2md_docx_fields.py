# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import xml.etree.ElementTree as ET

import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from paddleocr import doc2md_convert

URL = "https://example.test/report"
INSTRUCTION_PARTS = [
    pytest.param((f' HYPERLINK "{URL}" ',), id="single-run"),
    pytest.param((" HYPERLINK ", f'"{URL}" '), id="split-before-url"),
    pytest.param(
        (' HYPERLINK "https://example.', 'test/report" '), id="split-inside-url"
    ),
]


def _append_field_char(paragraph, kind):
    """Append one standard complex-field delimiter.

    Args:
        paragraph: Paragraph receiving the field delimiter.
        kind: WordprocessingML delimiter type.
    """
    element = OxmlElement("w:fldChar")
    element.set(qn("w:fldCharType"), kind)
    paragraph.add_run()._r.append(element)


def _append_instructions(paragraph, parts):
    """Write field-code text in separate Word runs.

    Args:
        paragraph: Paragraph receiving the field-code runs.
        parts: Instruction fragments in document order.
    """
    for part in parts:
        element = OxmlElement("w:instrText")
        element.set(qn("xml:space"), "preserve")
        element.text = part
        paragraph.add_run()._r.append(element)


def _append_field(paragraph, instructions, text):
    """Append a complex field with its saved display text.

    Args:
        paragraph: Paragraph receiving the field.
        instructions: Field-code fragments in document order.
        text: Saved result displayed by Word.
    """
    _append_field_char(paragraph, "begin")
    _append_instructions(paragraph, instructions)
    _append_field_char(paragraph, "separate")
    paragraph.add_run(text)
    _append_field_char(paragraph, "end")


@pytest.mark.parametrize("parts", INSTRUCTION_PARTS)
@pytest.mark.parametrize("location", ["body", "table", "header"])
def test_docx_field_hyperlink_instruction_runs(tmp_path, parts, location):
    """Preserve one hyperlink regardless of its field-code run boundaries.

    Args:
        tmp_path: Temporary directory for a real DOCX document.
        parts: Identical hyperlink instruction split at different boundaries.
        location: Supported Word content container.
    """
    document = Document()
    if location == "table":
        paragraph = document.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
        paragraph.text = "Read "
    elif location == "header":
        document.add_paragraph("Body")
        header = document.sections[0].header
        header.is_linked_to_previous = False
        paragraph = header.paragraphs[0]
        paragraph.text = "Read "
    else:
        paragraph = document.add_paragraph("Read ")
    _append_field(paragraph, parts, "Visit report")
    source = tmp_path / "field.docx"
    document.save(source)

    markdown = doc2md_convert(source).markdown

    if location == "table":
        cell = ET.fromstring(markdown).find("./tr/td")
        assert cell is not None
        assert "".join(cell.itertext()) == "Read Visit report"
        assert [link.get("href") for link in cell.findall("a")] == [URL]
    else:
        expected = f"Read [Visit report]({URL})"
        if location == "header":
            expected += "\n\nBody"
        assert markdown == expected


@pytest.mark.parametrize("parts", INSTRUCTION_PARTS[1:])
@pytest.mark.parametrize("with_prefix", [False, True], ids=["empty", "nonempty"])
def test_docx_field_hyperlink_instructions_across_paragraphs(
    tmp_path, parts, with_prefix
):
    """Keep field-code fragments while advancing to the result paragraph.

    Args:
        tmp_path: Temporary directory for a real DOCX document.
        parts: Hyperlink instruction fragments in separate paragraphs.
        with_prefix: Whether the first paragraph also contains visible text.
    """
    document = Document()
    first = document.add_paragraph("Intro" if with_prefix else "")
    _append_field_char(first, "begin")
    _append_instructions(first, parts[:1])
    second = document.add_paragraph()
    _append_instructions(second, parts[1:])
    _append_field_char(second, "separate")
    second.add_run("Visit report")
    _append_field_char(second, "end")
    source = tmp_path / "paragraphs.docx"
    document.save(source)

    markdown = doc2md_convert(source).markdown

    expected = f"[Visit report]({URL})"
    if with_prefix:
        expected = "Intro\n\n" + expected
    assert markdown == expected


def test_docx_field_instructions_reset_between_fields(tmp_path):
    """Keep a following non-hyperlink field's result as plain text.

    Args:
        tmp_path: Temporary directory for a real DOCX document.
    """
    document = Document()
    paragraph = document.add_paragraph()
    _append_field(paragraph, (f' HYPERLINK "{URL}" ',), "First")
    paragraph.add_run(" / ")
    _append_field(paragraph, (" PAGE ",), "7")
    source = tmp_path / "successive.docx"
    document.save(source)

    assert doc2md_convert(source).markdown == f"[First]({URL}) / 7"


def test_docx_relationship_hyperlink_is_preserved(tmp_path):
    """Preserve the existing relationship-based Word hyperlink format.

    Args:
        tmp_path: Temporary directory for a real DOCX document.
    """
    document = Document()
    paragraph = document.add_paragraph("Read ")
    relationship = paragraph.part.relate_to(URL, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "Visit report"
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    source = tmp_path / "relationship.docx"
    document.save(source)

    assert doc2md_convert(source).markdown == f"Read [Visit report]({URL})"
