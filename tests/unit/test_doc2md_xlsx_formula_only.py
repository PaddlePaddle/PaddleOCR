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

import posixpath
from zipfile import ZipFile

import pytest
from lxml import etree

openpyxl = pytest.importorskip("openpyxl")
from openpyxl.chart import BarChart

from paddleocr import doc2md_convert


@pytest.fixture
def workbook_with_drawing_equation(tmp_path):
    path = tmp_path / "equations.xlsx"
    workbook = openpyxl.Workbook()
    equations = workbook.active
    equations.title = "Equations"
    equations.add_chart(BarChart(), "B2")
    workbook.create_sheet("Empty")
    workbook.create_sheet("Data")["A1"] = "Revenue"
    workbook.save(path)
    workbook.close()

    # Use the saved drawing anchor and replace its chart with an OMML text box,
    # which openpyxl cannot author. Excel stores the drawing target relatively.
    rels_path = "xl/worksheets/_rels/sheet1.xml.rels"
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    rels = etree.fromstring(parts[rels_path])
    (relationship,) = rels
    drawing_path = relationship.get("Target").lstrip("/")
    relationship.set("Target", posixpath.relpath(drawing_path, "xl/worksheets"))
    parts[rels_path] = etree.tostring(rels)
    drawing = etree.fromstring(parts[drawing_path])
    (anchor,) = drawing
    chart = anchor.find("{*}graphicFrame")
    anchor.replace(
        chart,
        etree.fromstring(
            b"""
            <mc:AlternateContent
              xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
              xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
              xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
              xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main"
              xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
              <mc:Choice Requires="a14">
                <xdr:sp>
                  <xdr:nvSpPr>
                    <xdr:cNvPr id="1" name="Equation 1"/>
                    <xdr:cNvSpPr txBox="1"/>
                  </xdr:nvSpPr>
                  <xdr:spPr><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></xdr:spPr>
                  <xdr:txBody><a:bodyPr/><a:lstStyle/><a:p>
                    <a14:m><m:oMath><m:r><m:t>E=mc</m:t></m:r></m:oMath></a14:m>
                  </a:p></xdr:txBody>
                </xdr:sp>
              </mc:Choice>
              <mc:Fallback/>
            </mc:AlternateContent>
            """
        ),
    )
    parts[drawing_path] = etree.tostring(drawing)
    with ZipFile(path, "w") as archive:
        for name, payload in parts.items():
            archive.writestr(name, payload)
    return path


def test_doc2md_keeps_equations_on_a_worksheet_without_cells(
    workbook_with_drawing_equation,
):
    result = doc2md_convert(workbook_with_drawing_equation)

    assert result.markdown.startswith("## Equations\n\n$$\nE=mc\n$$")
    assert "## Empty" not in result.markdown
    assert "## Data\n\n<table>\n<tr>\n<th>Revenue</th>" in result.markdown
    selected = doc2md_convert(workbook_with_drawing_equation, sheet_name="Equations")
    assert selected.markdown == "## Equations\n\n$$\nE=mc\n$$"
    assert selected.metadata["sheet_names"] == ["Equations", "Empty", "Data"]


def test_doc2md_can_skip_drawing_equations(workbook_with_drawing_equation):
    result = doc2md_convert(workbook_with_drawing_equation, extract_drawings=False)

    assert (
        result.markdown == "## Data\n\n<table>\n<tr>\n<th>Revenue</th>\n</tr>\n</table>"
    )
