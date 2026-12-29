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

from paddleocr import doc2md_convert

openpyxl = pytest.importorskip("openpyxl")


def test_sparse_sheet_keeps_empty_cells_without_allocating_them(tmp_path, monkeypatch):
    path = tmp_path / "sparse.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet["B2"] = "Name"
    sheet["D2"] = "Count"
    sheet.merge_cells("B3:C3")
    sheet["B3"] = "Apples"
    sheet["D4"] = 0
    workbook.save(path)

    loaded = openpyxl.load_workbook(path, data_only=True)
    original_cells = set(loaded.active._cells)
    monkeypatch.setattr(openpyxl, "load_workbook", lambda *args, **kwargs: loaded)

    result = doc2md_convert(path)

    assert (
        result.markdown
        == """## Sheet

<table>
<tr>
<th>Name</th>
<th></th>
<th>Count</th>
</tr>
<tr>
<td colspan="2">Apples</td>
<td></td>
</tr>
<tr>
<td></td>
<td></td>
<td>0</td>
</tr>
</table>"""
    )
    assert set(loaded.active._cells) == original_cells


def test_image_in_otherwise_empty_cell_is_preserved(tmp_path):
    image = pytest.importorskip("PIL.Image")
    picture = tmp_path / "dot.png"
    image.new("RGB", (2, 2), "red").save(picture)
    path = tmp_path / "image.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet["A1"] = "Diagram"
    sheet.add_image(openpyxl.drawing.image.Image(picture), "C2")
    workbook.save(path)

    result = doc2md_convert(path)

    assert '<td><img src="images/image1.png"' in result.markdown
    assert result.images["images/image1.png"] == picture.read_bytes()
