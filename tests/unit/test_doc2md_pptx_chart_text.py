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
from lxml import html
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from paddleocr import doc2md_convert


@pytest.mark.parametrize(
    "literal",
    [
        pytest.param("Region <ROI>", id="angle-tag"),
        pytest.param("literal &copy; marker", id="entity"),
        pytest.param("literal <br> marker", id="literal-br"),
        pytest.param("Revenue Q1", id="plain"),
        pytest.param("R&D", id="bare-ampersand"),
    ],
)
def test_pptx_chart_preserves_visible_literal_text(tmp_path, literal):
    document = Presentation()
    slide = document.slides.add_slide(document.slide_layouts[6])
    data = CategoryChartData()
    data.categories = [literal, "Q2"]
    data.add_series(literal, [3.125, 0.0])
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(1),
        Inches(1),
        Inches(6),
        Inches(4),
        data,
    ).chart
    chart.has_title = True
    chart.chart_title.text_frame.text = literal
    chart.category_axis.has_title = True
    chart.category_axis.axis_title.text_frame.text = literal
    chart.value_axis.has_title = True
    chart.value_axis.axis_title.text_frame.text = literal
    path = tmp_path / "chart.pptx"
    document.save(path)

    result = doc2md_convert(path)
    table = html.fromstring(result.markdown)

    assert table.xpath(".//caption")[0].text_content() == literal
    assert [cell.text_content() for cell in table.xpath(".//thead/tr/th")] == [
        literal,
        literal,
    ]
    assert [
        [cell.text_content() for cell in row.xpath("td")]
        for row in table.xpath(".//tbody/tr")
    ] == [[literal, "3.125"], ["Q2", "0.0"]]
    assert result.metadata["format"] == "PPTX"
    assert result.metadata["slide_count"] == 1
    assert result.images == {}
