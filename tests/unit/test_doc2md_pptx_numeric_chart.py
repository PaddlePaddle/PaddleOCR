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
from pptx.chart.data import BubbleChartData, CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from paddleocr import doc2md_convert


@pytest.mark.parametrize(
    ("kind", "multiple"),
    [("scatter", False), ("bubble", False), ("scatter", True), ("bubble", True)],
    ids=["scatter-single", "bubble-single", "scatter-multiple", "bubble-multiple"],
)
def test_numeric_chart_preserves_each_series_points(tmp_path, kind, multiple):
    """Retain independent numeric coordinates and sizes through the public API.

    Args:
        tmp_path: Directory for the generated real PowerPoint file.
        kind: Scatter or Bubble chart type.
        multiple: Whether to add another series with independent X coordinates.

    Returns:
        None.
    """
    document = Presentation()
    slide = document.slides.add_slide(document.slide_layouts[6])
    data = BubbleChartData() if kind == "bubble" else XyChartData()
    points = [
        [
            (0, 0, 0),
            (101.123456, 7.765432, 31.111119),
            (203.246813, 11.135791, 43.222229),
        ]
    ]
    if multiple:
        points.append([(509.99, 17, 57.5), (701.01, 23.2, 61.25)])
    for series_points in points:
        # Unnamed series use the existing generic-name fallback. This test does
        # not depend on the separate named-series repair.
        series = data.add_series("")
        for x_value, y_value, size in series_points:
            if kind == "bubble":
                series.add_data_point(x_value, y_value, size)
            else:
                series.add_data_point(x_value, y_value)
    chart_type = XL_CHART_TYPE.BUBBLE if kind == "bubble" else XL_CHART_TYPE.XY_SCATTER
    chart = slide.shapes.add_chart(
        chart_type, Inches(1), Inches(1), Inches(6), Inches(4), data
    ).chart
    chart.chart_title.text_frame.text = "Numeric points"
    source = tmp_path / "numeric.pptx"
    document.save(source)

    result = doc2md_convert(source)
    table = html.fromstring(result.markdown)
    expected_headers = ["Series", "X", "Y"]
    if kind == "bubble":
        expected_headers.append("Size")
    assert [
        cell.text_content() for cell in table.xpath("./thead/tr/th")
    ] == expected_headers
    expected_rows = [
        ["Series1", "0.0", "0.0"],
        ["Series1", "101.1235", "7.7654"],
        ["Series1", "203.2468", "11.1358"],
    ]
    expected_sizes = ["0.0", "31.1111", "43.2222"]
    if multiple:
        expected_rows.extend(
            [["Series2", "509.99", "17.0"], ["Series2", "701.01", "23.2"]]
        )
        expected_sizes.extend(["57.5", "61.25"])
    if kind == "bubble":
        expected_rows = [
            row + [size] for row, size in zip(expected_rows, expected_sizes)
        ]
    assert [
        [cell.text_content() for cell in row.xpath("./td")]
        for row in table.xpath("./tbody/tr")
    ] == expected_rows
    assert table.xpath("./caption/text()") == ["Numeric points"]
    assert result.images == {}
    assert result.metadata == {"format": "PPTX", "slide_count": 1}


def test_category_chart_keeps_existing_output(tmp_path):
    """Keep the existing category-chart table and numeric formatting intact.

    Args:
        tmp_path: Directory for the generated real PowerPoint file.

    Returns:
        None.
    """
    document = Presentation()
    slide = document.slides.add_slide(document.slide_layouts[6])
    data = CategoryChartData()
    data.categories = ["First", "Second"]
    data.add_series("", [7.765432, 11.135791])
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(6), Inches(4), data
    ).chart
    chart.chart_title.text_frame.text = "Category points"
    source = tmp_path / "category.pptx"
    document.save(source)

    result = doc2md_convert(source)
    table = html.fromstring(result.markdown)
    assert [cell.text_content() for cell in table.xpath("./thead/tr/th")] == [
        "",
        "Series1",
    ]
    assert [
        [cell.text_content() for cell in row.xpath("./td")]
        for row in table.xpath("./tbody/tr")
    ] == [["First", "7.7654"], ["Second", "11.1358"]]
    assert table.xpath("./caption/text()") == ["Category points"]
    assert result.images == {}
    assert result.metadata == {"format": "PPTX", "slide_count": 1}
