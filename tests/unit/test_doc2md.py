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

import subprocess
import sys

import pytest
from openpyxl import Workbook

from paddleocr import doc2md_convert


@pytest.fixture
def workbook_path(tmp_path):
    workbook = Workbook()
    workbook.active.title = "January"
    workbook.active["A1"] = "First month's sales"
    workbook.create_sheet("February")["A1"] = "Second month's sales"
    workbook.create_sheet("Empty")
    path = tmp_path / "sales.xlsx"
    workbook.save(path)
    workbook.close()
    return path


def test_doc2md_missing_worksheet_preserves_existing_output(workbook_path, tmp_path):
    output = tmp_path / "sales.md"
    output.write_text("previous export", encoding="utf-8")

    with pytest.raises(ValueError, match="Worksheet 'Febuary' not found"):
        doc2md_convert(workbook_path, output=output, sheet_name="Febuary")

    assert output.read_text(encoding="utf-8") == "previous export"


def test_doc2md_cli_missing_worksheet_preserves_existing_output(
    workbook_path, tmp_path
):
    output = tmp_path / "sales.md"
    output.write_text("previous export", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "paddleocr",
            "doc2md",
            "-i",
            str(workbook_path),
            "-o",
            str(output),
            "--sheet-name",
            "Febuary",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "Worksheet 'Febuary' not found" in result.stderr
    assert output.read_text(encoding="utf-8") == "previous export"


def test_doc2md_converts_only_requested_worksheet(workbook_path):
    result = doc2md_convert(workbook_path, sheet_name="February")

    assert "## February" in result.markdown
    assert "Second month's sales" in result.markdown
    assert "First month's sales" not in result.markdown


def test_doc2md_accepts_existing_empty_worksheet(workbook_path):
    result = doc2md_convert(workbook_path, sheet_name="Empty")

    assert result.markdown == ""


def test_doc2md_converts_all_worksheets_by_default(workbook_path):
    result = doc2md_convert(workbook_path)

    assert result.markdown.index("## January") < result.markdown.index("## February")
    assert result.metadata["sheet_names"] == ["January", "February", "Empty"]
