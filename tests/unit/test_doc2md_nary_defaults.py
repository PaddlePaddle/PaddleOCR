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
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from paddleocr import doc2md_convert


def _expression(name, text):
    """Build one OMML argument containing a text run.

    Args:
        name: Qualified OMML argument element name.
        text: Text of the argument.

    Returns:
        The argument XML element.
    """
    element = OxmlElement(name)
    run = OxmlElement("m:r")
    value = OxmlElement("m:t")
    value.text = text
    run.append(value)
    element.append(run)
    return element


@pytest.mark.parametrize("properties", ["omitted", "empty", "integral", "sum"])
@pytest.mark.parametrize("in_table", [False, True], ids=["body", "table"])
def test_docx_nary_operator_defaults(tmp_path, properties, in_table):
    """Retain the default operator and explicit operator choices in Word math.

    Args:
        tmp_path: Temporary directory for a generated DOCX document.
        properties: Whether operator properties are omitted, empty or explicit.
        in_table: Whether to put the equation in a table cell.

    Returns:
        None.
    """
    document = Document()
    paragraph = (
        document.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
        if in_table
        else document.add_paragraph()
    )
    paragraph.add_run("Equation: ")
    equation = OxmlElement("m:oMath")
    operator = OxmlElement("m:nary")
    if properties != "omitted":
        operator_properties = OxmlElement("m:naryPr")
        if properties != "empty":
            character = OxmlElement("m:chr")
            character.set(qn("m:val"), "∑" if properties == "sum" else "∫")
            operator_properties.append(character)
        operator.append(operator_properties)
    operator.append(_expression("m:sub", "0"))
    operator.append(_expression("m:sup", "1"))
    operator.append(_expression("m:e", "x"))
    equation.append(operator)
    paragraph._p.append(equation)
    source = tmp_path / "equation.docx"
    document.save(source)

    markdown = doc2md_convert(source).markdown

    symbol = r"\sum" if properties == "sum" else r"\int"
    expected = "Equation: $" + symbol + "_{0}^{1}x$"
    if in_table:
        cell = ET.fromstring(markdown).find("./tr/td")
        assert cell is not None
        assert "".join(cell.itertext()) == expected
    else:
        assert markdown == expected
