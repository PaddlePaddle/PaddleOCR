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

from unittest.mock import patch

import pytest

from ppocr.metrics.bleu import compute_edit_distance
from ppocr.metrics.rec_metric import LaTeXOCRMetric


@pytest.mark.parametrize(
    "prediction,label,distance",
    [
        ("", "", 0),
        ("  x  y ", "x y", 1),
        ("x + y", "x y", 1),
        ("x y", "y x", 2),
        ("α + β", "x - y", 3),
        ("long_symbol", "z", 1),
        (" ".join(["x"] * 512), "x", 511),
    ],
)
def test_formula_token_edit_distance(prediction, label, distance):
    assert compute_edit_distance(prediction, label) == distance


@pytest.mark.parametrize("enabled", [False, True])
def test_latexocr_optional_bleu(enabled):
    metric = LaTeXOCRMetric(cal_bleu_score=enabled)
    predictions = ["a b c d", "a b c e", "w x y z"]
    labels = ["a b c d"] * 3
    with patch(
        "ppocr.metrics.rec_metric.compute_bleu_score", return_value=0.25
    ) as bleu:
        metric(predictions, labels)
    scores = metric.get_metric()
    assert bleu.call_count == (3 if enabled else 0)
    assert scores.get("bleu_score") == (0.25 if enabled else None)
    assert scores["exp_rate"] == pytest.approx(1 / 3)
    assert scores["exp_rate<=1 "] == pytest.approx(2 / 3)
    assert scores["exp_rate<=3 "] == pytest.approx(2 / 3)
    assert scores["edit distance"] == pytest.approx(5 / 21)
