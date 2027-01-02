# Copyright (c) 2027 PaddlePaddle Authors. All Rights Reserved.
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

from ppocr.data.imaug.make_border_map import MakeBorderMap


def test_rectangular_border_map():
    data = {
        "image": np.zeros((32, 64, 3), dtype=np.uint8),
        "polys": np.array([[[10, 8], [50, 8], [50, 24], [10, 24]]], dtype=np.float32),
        "ignore_tags": [False],
    }
    result = MakeBorderMap()(data)
    border = result["threshold_map"]
    assert border.shape == (32, 64)
    # Both axes peak at the rectangle edges and fall toward the center.
    np.testing.assert_allclose(border[16, [10, 30, 50]], [0.7, 0.3, 0.7])
    np.testing.assert_allclose(border[[8, 16, 24], 30], [0.7, 0.3, 0.7])
