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

import numpy as np
import paddle
import pytest

from ppocr.metrics.rec_metric import CANMetric


def test_can_word_rate_is_independent_of_batch_padding():
    labels = np.array([[1, 2, 0, 0], [1, 2, 3, 4]])
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]])
    predictions = paddle.to_tensor([[1, 2, 3, 4], [1, 2, 5, 5]])
    probs = paddle.nn.functional.one_hot(predictions, num_classes=6).astype("float32")

    separate = CANMetric()
    separate(probs[:1, :2], (labels[:1, :2], mask[:1, :2]))
    separate(probs[1:], (labels[1:], mask[1:]))

    together = CANMetric()
    together(probs, (labels, mask))

    # Four of six valid symbols match, and one of two expressions is exact.
    expected = {"word_rate": 4 / 6, "exp_rate": 1 / 2}
    assert separate.get_metric() == pytest.approx(expected)
    assert together.get_metric() == pytest.approx(expected)
