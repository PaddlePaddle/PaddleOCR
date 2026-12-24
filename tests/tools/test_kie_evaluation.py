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

import json
from argparse import Namespace

import pytest

from ppstructure.kie.tools.eval_with_label_end2end import eval_e2e


def _write_results(path, images, label_key):
    with path.open("w", encoding="utf-8") as output:
        for name, text in images.items():
            fields = []
            if text:
                fields.append({"bbox": [0, 0, 8, 4], "text": text, label_key: "ANSWER"})
            output.write(f"{name}\t{json.dumps({'ocr_info': fields})}\n")


def _evaluate(tmp_path, predictions):
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    _write_results(gt, {"first.jpg": "ab", "second.jpg": "cd"}, "label")
    _write_results(pred, predictions, "pred")

    eval_e2e(
        Namespace(
            gt_json_path=gt,
            pred_json_path=pred,
            ignore_background=True,
            ignore_space=True,
            ignore_case=False,
            ignore_ser_prediction=False,
            iou_thres=0.5,
        )
    )


@pytest.mark.parametrize("empty_page", [False, True])
def test_missing_and_empty_pages_count_as_missed_fields(tmp_path, capsys, empty_page):
    predictions = {"first.jpg": "ab"}
    if empty_page:
        predictions["second.jpg"] = ""
    _evaluate(tmp_path, predictions)

    lines = capsys.readouterr().out.splitlines()
    assert "recall: 50.00%" in lines
    assert "precision: 100.00%" in lines
    assert "fmeasure: 66.67%" in lines
    assert "character_acc: 50.00%" in lines
    assert "avg_edit_dist_img: 1.00" in lines


def test_predictions_outside_the_evaluation_set_are_rejected(tmp_path):
    with pytest.raises(KeyError, match="other.jpg"):
        _evaluate(tmp_path, {"other.jpg": "ab"})
