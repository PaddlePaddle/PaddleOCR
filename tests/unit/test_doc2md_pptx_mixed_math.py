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

import pytest
from lxml import etree
from pptx import Presentation
from pptx.util import Inches

from paddleocr import doc2md_convert

_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _presentation_with_paragraph():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    shape = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(7), Inches(2))
    return presentation, shape.text_frame.paragraphs[0]


def _add_math(paragraph, text):
    # Office 2010 permits a14:m inline math zones among a:p text runs.
    # python-pptx can preserve these elements but does not author their OMML.
    zone = etree.Element(f"{{{_A14}}}m", nsmap={"a14": _A14, "m": _M})
    math = etree.SubElement(zone, f"{{{_M}}}oMath")
    run = etree.SubElement(math, f"{{{_M}}}r")
    etree.SubElement(run, f"{{{_M}}}t").text = text
    paragraph._p.append(zone)


def _convert(presentation, tmp_path):
    path = tmp_path / "presentation.pptx"
    presentation.save(path)
    result = doc2md_convert(path)
    assert result.metadata == {"format": "PPTX", "slide_count": 1}
    assert result.images == {}
    return result.markdown


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        ([("text", "Before "), ("math", "x")], "- Before $x$"),
        ([("math", "x"), ("text", " After")], "- $x$ After"),
        (
            [("text", "Before "), ("math", "x"), ("text", " After")],
            "- Before $x$ After",
        ),
        (
            [
                ("text", "Start "),
                ("math", "x"),
                ("text", " between "),
                ("math", "y"),
                ("text", " end"),
            ],
            "- Start $x$ between $y$ end",
        ),
    ],
    ids=["text-before", "text-after", "text-around", "text-between-formulas"],
)
def test_doc2md_preserves_text_in_inline_math_order(segments, expected, tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    for kind, text in segments:
        if kind == "math":
            _add_math(paragraph, text)
        else:
            paragraph.add_run().text = text

    assert _convert(presentation, tmp_path) == expected


def test_doc2md_preserves_mixed_math_formatting_and_links(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    before = paragraph.add_run()
    before.text = "Before "
    before.font.bold = True
    _add_math(paragraph, "x")
    paragraph.add_run().text = " "
    linked = paragraph.add_run()
    linked.text = "Docs"
    linked.hyperlink.address = "https://example.com/(x)"
    after = paragraph.add_run()
    after.text = " After"
    after.font.italic = True

    assert (
        _convert(presentation, tmp_path)
        == "- **Before** $x$ [Docs](https://example.com/%28x%29) *After*"
    )


def test_doc2md_preserves_mixed_math_list_level(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    paragraph.level = 2
    paragraph.add_run().text = "Before "
    _add_math(paragraph, "x")
    paragraph.add_run().text = " After"

    assert _convert(presentation, tmp_path) == "    - Before $x$ After"


def test_doc2md_keeps_ordinary_text_paragraph(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    paragraph.add_run().text = "Ordinary text"

    assert _convert(presentation, tmp_path) == "- Ordinary text"


def test_doc2md_keeps_ordinary_formatted_link_paragraph(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    first = paragraph.add_run()
    first.text = "Before "
    first.font.bold = True
    linked = paragraph.add_run()
    linked.text = "Docs"
    linked.hyperlink.address = "https://example.com/(x)"
    last = paragraph.add_run()
    last.text = " After"
    last.font.italic = True

    assert (
        _convert(presentation, tmp_path)
        == "- **Before** [Docs](https://example.com/%28x%29) *After*"
    )


def test_doc2md_keeps_math_only_display_paragraph(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    _add_math(paragraph, "x")

    assert _convert(presentation, tmp_path) == "$$\nx\n$$"


def test_doc2md_keeps_multiple_math_only_zones(tmp_path):
    presentation, paragraph = _presentation_with_paragraph()
    _add_math(paragraph, "x")
    _add_math(paragraph, "y")

    assert _convert(presentation, tmp_path) == "$$\nx\n$$\n$$\ny\n$$"


def test_doc2md_keeps_link_newlines_without_empty_links(tmp_path):
    for name, with_math, expected in [
        (
            "ordinary",
            False,
            "- <br>[Docs](https://example.com/docs)<br> After",
        ),
        (
            "mixed",
            True,
            "- <br>[Docs](https://example.com/docs)<br>$x$ After",
        ),
    ]:
        presentation, paragraph = _presentation_with_paragraph()
        linked = paragraph.add_run()
        linked.text = "\nDocs\n"
        linked.hyperlink.address = "https://example.com/docs"
        if with_math:
            _add_math(paragraph, "x")
        paragraph.add_run().text = " After"
        directory = tmp_path / name
        directory.mkdir()

        assert _convert(presentation, directory) == expected
