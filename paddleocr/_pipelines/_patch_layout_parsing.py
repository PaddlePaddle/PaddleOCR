# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

"""
Patches for paddlex layout parsing utilities to fix:
- Integer overflow in calculate_overlap_ratio when bounding box coordinates
  are large (e.g. after doc_unwarping), causing RuntimeWarning and incorrect
  overlap calculations.
- ValueError in calculate_minimum_enclosing_bbox when the bounding box list
  is empty, which can happen when overflow causes all overlap matches to fail.
- Vertical text columns being dropped in LayoutBlock.group_boxes_into_lines
  when a block contains one very narrow box, because the width filter used
  the narrowest line as the reference instead of the median.

See:
- https://github.com/PaddlePaddle/PaddleOCR/issues/17503
- https://github.com/PaddlePaddle/PaddleOCR/issues/18615
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

_patched = False


def _fixed_calculate_overlap_ratio(bbox1, bbox2, mode="union"):
    """
    Calculate the overlap ratio between two bounding boxes.

    This version casts coordinates to float64 before computing areas to
    prevent integer overflow when bounding box coordinates are large
    (e.g. after document unwarping).
    """
    bbox1 = np.array(bbox1, dtype=np.float64)
    bbox2 = np.array(bbox2, dtype=np.float64)

    x_min_inter = np.maximum(bbox1[0], bbox2[0])
    y_min_inter = np.maximum(bbox1[1], bbox2[1])
    x_max_inter = np.minimum(bbox1[2], bbox2[2])
    y_max_inter = np.minimum(bbox1[3], bbox2[3])

    inter_width = np.maximum(0, x_max_inter - x_min_inter)
    inter_height = np.maximum(0, y_max_inter - y_min_inter)

    inter_area = inter_width * inter_height

    bbox1_area = abs((bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]))
    bbox2_area = abs((bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]))

    if mode == "union":
        ref_area = bbox1_area + bbox2_area - inter_area
    elif mode == "small":
        ref_area = np.minimum(bbox1_area, bbox2_area)
    elif mode == "large":
        ref_area = np.maximum(bbox1_area, bbox2_area)
    else:
        raise ValueError(
            f"Invalid mode {mode}, must be one of ['union', 'small', 'large']."
        )

    if ref_area == 0:
        return 0.0

    return inter_area / ref_area


def _fixed_calculate_minimum_enclosing_bbox(bboxes):
    """
    Calculate the minimum enclosing bounding box for a list of bounding boxes.

    This version returns a zero-area bounding box at the origin instead of
    raising ValueError when the list is empty, allowing the caller to
    continue without crashing.
    """
    if not bboxes:
        logger.debug(
            "calculate_minimum_enclosing_bbox received an empty list; "
            "returning a degenerate bounding box"
        )
        return np.array([0, 0, 0, 0])

    bboxes_array = np.array(bboxes)

    min_x = np.min(bboxes_array[:, 0])
    min_y = np.min(bboxes_array[:, 1])
    max_x = np.max(bboxes_array[:, 2])
    max_y = np.max(bboxes_array[:, 3])

    return np.array([min_x, min_y, max_x, max_y])


def _narrow_line_mask(line_heights):
    """
    Return a boolean mask marking narrow outlier lines that should be dropped.

    For vertical text, a line's height is its column width. A line is
    considered narrow when its height is less than half the median height.
    Narrow lines are only marked for removal when they are a minority
    (less than 40% of all lines), so blocks made mostly of narrow lines are
    kept unchanged. Using the median instead of the minimum as the reference
    prevents a single narrow box (e.g. a speck or stray mark) from causing
    normal columns to be removed.
    """
    heights = np.asarray(line_heights, dtype=np.float64)
    if heights.size == 0:
        return np.zeros(0, dtype=bool)

    narrow = heights < np.median(heights) * 0.5
    if np.sum(narrow) >= heights.size * 0.4:
        return np.zeros(heights.size, dtype=bool)
    return narrow


def _fixed_group_boxes_into_lines(self, ocr_rec_res, line_height_iou_threshold):
    """
    Group the bounding boxes into lines based on their direction.

    This mirrors paddlex's LayoutBlock.group_boxes_into_lines, except that the
    vertical-line width filter drops narrow outlier lines relative to the
    median line height instead of the narrowest line. See issue #18615.
    """
    from paddlex.inference.pipelines.layout_parsing.layout_objects import (
        TextLine,
        TextSpan,
    )
    from paddlex.inference.pipelines.layout_parsing.utils import (
        calculate_projection_overlap_ratio,
    )

    rec_boxes = ocr_rec_res["boxes"]
    rec_texts = ocr_rec_res["rec_texts"]
    rec_labels = ocr_rec_res["rec_labels"]

    text_boxes = [
        rec_boxes[i] for i in range(len(rec_boxes)) if rec_labels[i] == "text"
    ]
    direction = self.calculate_text_line_direction(text_boxes)
    self.update_direction(direction)

    spans = [TextSpan(*span) for span in zip(rec_boxes, rec_texts, rec_labels)]

    if not spans:
        return []

    # sort spans by direction
    if self.direction == "vertical":
        spans.sort(key=lambda span: span.box[0], reverse=True)  # sort by x coordinate
        match_direction = "horizontal"
    else:
        spans.sort(key=lambda span: span.box[1], reverse=False)  # sort by y coordinate
        match_direction = "vertical"

    lines = []
    current_line = TextLine([spans[0]], direction=self.direction)

    for span in spans[1:]:
        overlap_ratio = calculate_projection_overlap_ratio(
            current_line.region_box, span.box, match_direction, mode="small"
        )

        if overlap_ratio >= line_height_iou_threshold:
            current_line.add_span(span)
        else:
            lines.append(current_line)
            current_line = TextLine([span], direction=self.direction)

    lines.append(current_line)

    if lines and self.direction == "vertical":
        line_heights = np.array([line.height for line in lines])
        drop_mask = _narrow_line_mask(line_heights)
        if np.any(drop_mask):
            lines = [line for line, drop in zip(lines, drop_mask) if not drop]

    # calculate the average height of the text line
    if lines:
        line_heights = [line.height for line in lines]
        line_widths = [line.width for line in lines]
        self.text_line_height = np.mean(line_heights)
        self.text_line_width = np.mean(line_widths)
    else:
        self.text_line_height = 0
        self.text_line_width = 0

    return lines


def apply_patches():
    """
    Apply patches to paddlex layout parsing utilities to fix integer overflow,
    empty bounding box errors, and dropped vertical text columns.

    This function is idempotent and safe to call multiple times.
    """
    global _patched
    if _patched:
        return

    try:
        import paddlex.inference.pipelines.layout_parsing.layout_objects as lp_objects
        import paddlex.inference.pipelines.layout_parsing.utils as lp_utils
    except ImportError:
        logger.debug("paddlex layout parsing modules not available; skipping patches")
        return

    # Patch the utils module
    lp_utils.calculate_overlap_ratio = _fixed_calculate_overlap_ratio
    lp_utils.calculate_minimum_enclosing_bbox = _fixed_calculate_minimum_enclosing_bbox

    # Patch the vertical line width filter
    lp_objects.LayoutBlock.group_boxes_into_lines = _fixed_group_boxes_into_lines

    # Also patch the references imported directly into pipeline_v2, since
    # Python binds names at import time
    try:
        import paddlex.inference.pipelines.layout_parsing.pipeline_v2 as lp_pipeline
    except ImportError:
        lp_pipeline = None

    if lp_pipeline is not None:
        if hasattr(lp_pipeline, "calculate_overlap_ratio"):
            lp_pipeline.calculate_overlap_ratio = _fixed_calculate_overlap_ratio
        if hasattr(lp_pipeline, "calculate_minimum_enclosing_bbox"):
            lp_pipeline.calculate_minimum_enclosing_bbox = (
                _fixed_calculate_minimum_enclosing_bbox
            )

    _patched = True
    logger.debug("Applied layout parsing patches for issues #17503 and #18615")
