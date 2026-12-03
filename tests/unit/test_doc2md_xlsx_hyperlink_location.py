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

pytestmark = pytest.mark.py38_incompatible
openpyxl = pytest.importorskip("openpyxl")
from openpyxl.worksheet.hyperlink import Hyperlink

from paddleocr import doc2md_convert


def test_doc2md_keeps_the_location_of_external_xlsx_links(tmp_path):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Report section", "Budget range", "Direct link"])
    sheet["A1"].hyperlink = Hyperlink(
        ref="A1", target="https://example.org/report.html", location="sales%20review"
    )
    sheet["B1"].hyperlink = Hyperlink(
        ref="B1", target="../budget.xlsx", location="Sheet2!A1:B2"
    )
    sheet["C1"].hyperlink = "https://example.org/help.html#intro"
    source = tmp_path / "links.xlsx"
    workbook.save(source)
    workbook.close()

    markdown = doc2md_convert(source).markdown

    assert '<a href="https://example.org/help.html#intro">Direct link</a>' in markdown
    assert (
        '<a href="https://example.org/report.html#sales%20review">Report section</a>'
        in markdown
    )
    assert '<a href="../budget.xlsx#Sheet2!A1:B2">Budget range</a>' in markdown
