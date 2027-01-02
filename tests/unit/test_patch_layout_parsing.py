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

"""Tests for the layout parsing patches (issues #17503 and #18615).

These tests verify the fixed functions directly without importing the
full paddleocr package (which requires paddlex).
"""

from pathlib import Path
import sys
import types

import importlib.util
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


# Import the patch module directly to avoid triggering the full paddleocr
# import chain which requires paddlex
def _import_patch_module():
    """Import _patch_layout_parsing without triggering paddleocr.__init__."""
    spec = importlib.util.spec_from_file_location(
        "paddleocr._pipelines._patch_layout_parsing",
        REPO_ROOT / "paddleocr" / "_pipelines" / "_patch_layout_parsing.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_patch_mod = _import_patch_module()
_fixed_calculate_overlap_ratio = _patch_mod._fixed_calculate_overlap_ratio
_fixed_calculate_minimum_enclosing_bbox = (
    _patch_mod._fixed_calculate_minimum_enclosing_bbox
)
_narrow_line_mask = _patch_mod._narrow_line_mask
_fixed_group_boxes_into_lines = _patch_mod._fixed_group_boxes_into_lines


class TestFixedCalculateOverlapRatio:
    """Tests for the overflow-safe calculate_overlap_ratio."""

    def test_normal_overlap(self):
        bbox1 = [0, 0, 100, 100]
        bbox2 = [50, 50, 150, 150]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union")
        # Intersection: 50x50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        expected = 2500.0 / 17500.0
        assert abs(ratio - expected) < 1e-6

    def test_no_overlap(self):
        bbox1 = [0, 0, 50, 50]
        bbox2 = [100, 100, 200, 200]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union")
        assert ratio == 0.0

    def test_complete_overlap(self):
        bbox1 = [0, 0, 100, 100]
        bbox2 = [0, 0, 100, 100]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union")
        assert abs(ratio - 1.0) < 1e-6

    def test_large_coordinates_no_overflow(self):
        """Verify no integer overflow with large coordinate values.

        This is the primary bug from issue #17503. With int32 arithmetic,
        inter_width * inter_height would overflow for large images
        (e.g. after document unwarping).
        """
        # Coordinates large enough to cause int32 overflow when multiplied
        bbox1 = np.array([0, 0, 50000, 50000], dtype=np.int32)
        bbox2 = np.array([0, 0, 50000, 50000], dtype=np.int32)
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union")
        # Should be 1.0 (identical boxes), not corrupted by overflow
        assert abs(ratio - 1.0) < 1e-6

    def test_large_coordinates_partial_overlap(self):
        """Verify correct overlap ratio with large coordinates."""
        bbox1 = np.array([0, 0, 60000, 60000], dtype=np.int32)
        bbox2 = np.array([30000, 30000, 90000, 90000], dtype=np.int32)
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="small")
        # Intersection: 30000x30000 = 900_000_000
        # Small box area: 60000*60000 = 3_600_000_000
        expected = 900_000_000.0 / 3_600_000_000.0
        assert abs(ratio - expected) < 1e-6

    def test_mode_small(self):
        bbox1 = [0, 0, 100, 100]
        bbox2 = [0, 0, 200, 200]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="small")
        # Intersection = 100*100 = 10000, small area = 10000
        assert abs(ratio - 1.0) < 1e-6

    def test_mode_large(self):
        bbox1 = [0, 0, 100, 100]
        bbox2 = [0, 0, 200, 200]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="large")
        # Intersection = 100*100 = 10000, large area = 40000
        expected = 10000.0 / 40000.0
        assert abs(ratio - expected) < 1e-6

    def test_zero_area_bbox(self):
        bbox1 = [0, 0, 0, 0]
        bbox2 = [0, 0, 100, 100]
        ratio = _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union")
        assert ratio == 0.0

    def test_invalid_mode_raises(self):
        bbox1 = [0, 0, 100, 100]
        bbox2 = [50, 50, 150, 150]
        with pytest.raises(ValueError, match="Invalid mode"):
            _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="invalid")


class TestFixedCalculateMinimumEnclosingBbox:
    """Tests for the empty-safe calculate_minimum_enclosing_bbox."""

    def test_single_bbox(self):
        result = _fixed_calculate_minimum_enclosing_bbox([[10, 20, 30, 40]])
        np.testing.assert_array_equal(result, [10, 20, 30, 40])

    def test_multiple_bboxes(self):
        bboxes = [[10, 20, 30, 40], [5, 15, 35, 45]]
        result = _fixed_calculate_minimum_enclosing_bbox(bboxes)
        np.testing.assert_array_equal(result, [5, 15, 35, 45])

    def test_empty_list_returns_degenerate_bbox(self):
        """Verify empty list returns a degenerate bbox instead of raising.

        This is the secondary fix from issue #17503. The original code
        raises ValueError("The list of bounding boxes is empty.").
        """
        result = _fixed_calculate_minimum_enclosing_bbox([])
        assert result is not None
        np.testing.assert_array_equal(result, [0, 0, 0, 0])

    def test_none_input_returns_degenerate_bbox(self):
        result = _fixed_calculate_minimum_enclosing_bbox(None)
        assert result is not None
        np.testing.assert_array_equal(result, [0, 0, 0, 0])


class TestNarrowLineMask:
    """Tests for the vertical-line width filter (issue #18615)."""

    def test_single_speck_is_dropped(self):
        heights = [200, 200, 8, 200, 200, 200]
        mask = _narrow_line_mask(heights)
        assert mask.tolist() == [False, False, True, False, False, False]

    def test_uniform_columns_are_kept(self):
        heights = [200, 200, 200, 200, 200]
        assert not np.any(_narrow_line_mask(heights))

    def test_ruby_minority_is_dropped(self):
        heights = [100, 40, 100, 45, 100, 100]
        mask = _narrow_line_mask(heights)
        assert mask.tolist() == [False, True, False, True, False, False]

    def test_moderately_varied_columns_are_kept(self):
        heights = [250, 100, 112, 118, 125]
        assert not np.any(_narrow_line_mask(heights))

    def test_two_columns_are_both_kept(self):
        heights = [200, 60]
        assert not np.any(_narrow_line_mask(heights))

    def test_narrow_majority_is_kept(self):
        heights = [8, 8, 8, 200]
        assert not np.any(_narrow_line_mask(heights))

    def test_exactly_forty_percent_narrow_is_kept(self):
        heights = [8, 8, 200, 200, 200]
        assert not np.any(_narrow_line_mask(heights))

    def test_fifty_percent_width_is_kept(self):
        heights = [100, 50, 100, 100]
        assert not np.any(_narrow_line_mask(heights))

    def test_empty_input(self):
        mask = _narrow_line_mask([])
        assert mask.size == 0


# Minimal stand-ins for the paddlex classes used by
# _fixed_group_boxes_into_lines so the grouping behaviour can be tested
# without installing paddlex.
class _FakeTextSpan:
    def __init__(self, box, text, label):
        self.box = box
        self.text = text
        self.label = label


class _FakeTextLine:
    def __init__(self, spans=None, direction="horizontal"):
        self.spans = list(spans) if spans else []
        self.direction = direction
        self.region_box = self._region_box()

    def _region_box(self):
        if not self.spans:
            return None
        boxes = np.array([span.box for span in self.spans])
        return [
            boxes[:, 0].min(),
            boxes[:, 1].min(),
            boxes[:, 2].max(),
            boxes[:, 3].max(),
        ]

    def add_span(self, span):
        self.spans.append(span)
        self.region_box = self._region_box()

    @property
    def height(self):
        if self.direction == "horizontal":
            return abs(self.region_box[3] - self.region_box[1])
        return abs(self.region_box[2] - self.region_box[0])

    @property
    def width(self):
        if self.direction == "horizontal":
            return abs(self.region_box[2] - self.region_box[0])
        return abs(self.region_box[3] - self.region_box[1])


def _fake_projection_overlap_ratio(bbox1, bbox2, direction="horizontal", mode="small"):
    start_idx, end_idx = (0, 2) if direction == "horizontal" else (1, 3)
    overlap = min(bbox1[end_idx], bbox2[end_idx]) - max(
        bbox1[start_idx], bbox2[start_idx]
    )
    if overlap <= 0:
        return 0
    if mode == "small":
        ref_width = min(
            bbox1[end_idx] - bbox1[start_idx], bbox2[end_idx] - bbox2[start_idx]
        )
    else:
        ref_width = max(
            bbox1[end_idx] - bbox1[start_idx], bbox2[end_idx] - bbox2[start_idx]
        )
    return overlap / ref_width if ref_width > 0 else 0.0


class _FakeLayoutBlock:
    def __init__(self):
        self.direction = "horizontal"
        self.text_line_height = 0
        self.text_line_width = 0

    def calculate_text_line_direction(self, bboxes, direction_ratio=1.5):
        horizontal_box_num = 0
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            horizontal_box_num += 1 if width * direction_ratio >= height else 0
        return "horizontal" if horizontal_box_num >= len(bboxes) * 0.5 else "vertical"

    def update_direction(self, direction=None):
        self.direction = direction


@pytest.fixture
def fake_paddlex(monkeypatch):
    """Register minimal fake paddlex layout parsing modules in sys.modules."""

    def add_module(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    for package in [
        "paddlex",
        "paddlex.inference",
        "paddlex.inference.pipelines",
        "paddlex.inference.pipelines.layout_parsing",
    ]:
        pkg = types.ModuleType(package)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, package, pkg)

    utils = add_module(
        "paddlex.inference.pipelines.layout_parsing.utils",
        calculate_projection_overlap_ratio=_fake_projection_overlap_ratio,
        calculate_overlap_ratio=lambda *args, **kwargs: 0.0,
        calculate_minimum_enclosing_bbox=lambda *args, **kwargs: None,
    )
    layout_objects = add_module(
        "paddlex.inference.pipelines.layout_parsing.layout_objects",
        TextSpan=_FakeTextSpan,
        TextLine=_FakeTextLine,
        LayoutBlock=_FakeLayoutBlock,
    )
    pipeline_v2 = add_module(
        "paddlex.inference.pipelines.layout_parsing.pipeline_v2",
        calculate_overlap_ratio=lambda *args, **kwargs: 0.0,
        calculate_minimum_enclosing_bbox=lambda *args, **kwargs: None,
    )
    return types.SimpleNamespace(
        utils=utils,
        layout_objects=layout_objects,
        pipeline_v2=pipeline_v2,
    )


def _run_grouping(boxes, texts):
    ocr_rec_res = {
        "boxes": [np.array(box) for box in boxes],
        "rec_texts": list(texts),
        "rec_labels": ["text"] * len(boxes),
    }
    block = _FakeLayoutBlock()
    lines = _fixed_group_boxes_into_lines(block, ocr_rec_res, 0.6)
    return block, lines


class TestFixedGroupBoxesIntoLines:
    """Tests for the patched vertical-line grouping (issue #18615)."""

    def test_issue_reproducer_keeps_all_columns(self, fake_paddlex):
        columns = [[1600 - 250 * i, 730, 1800 - 250 * i, 3020] for i in range(5)]
        texts = ["第一列正文", "第二列正文", "第三列正文", "第四列正文", "第五列正文"]
        speck = [560, 1024, 568, 1037]

        block, lines = _run_grouping(columns, texts)
        assert block.direction == "vertical"
        assert len(lines) == 5
        assert [line.spans[0].text for line in lines] == texts

        block, lines = _run_grouping(columns + [speck], texts + [""])
        assert block.direction == "vertical"
        assert len(lines) == 5
        assert [line.spans[0].text for line in lines] == texts

    def test_speck_with_recognised_text_is_dropped(self, fake_paddlex):
        columns = [
            [2000, 100, 1800, 2000],
            [1700, 100, 1500, 2000],
            [592, 100, 600, 1500],
        ]
        texts = ["一", "二", "丶"]

        _, lines = _run_grouping(columns, texts)
        assert [line.spans[0].text for line in lines] == ["一", "二"]

    def test_two_columns_are_both_kept(self, fake_paddlex):
        columns = [[2000, 100, 1800, 2000], [1700, 100, 1640, 1800]]
        texts = ["题", "一"]

        _, lines = _run_grouping(columns, texts)
        assert [line.spans[0].text for line in lines] == texts

    def test_horizontal_text_is_not_filtered(self, fake_paddlex):
        boxes = [[100, 100, 1000, 130], [100, 200, 900, 228], [100, 300, 950, 325]]
        texts = ["lines", "are", "kept"]

        block, lines = _run_grouping(boxes, texts)
        assert block.direction == "horizontal"
        assert [line.spans[0].text for line in lines] == texts


def test_apply_patches_installs_fixed_vertical_filter(fake_paddlex, monkeypatch):
    monkeypatch.setattr(_patch_mod, "_patched", False)

    _patch_mod.apply_patches()

    assert _patch_mod._patched is True
    assert (
        fake_paddlex.layout_objects.LayoutBlock.group_boxes_into_lines
        is _fixed_group_boxes_into_lines
    )
    assert fake_paddlex.utils.calculate_overlap_ratio is _fixed_calculate_overlap_ratio
    assert (
        fake_paddlex.utils.calculate_minimum_enclosing_bbox
        is _fixed_calculate_minimum_enclosing_bbox
    )
