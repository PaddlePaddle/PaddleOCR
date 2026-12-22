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

from paddleocr_mcp.selection import resolve_model, tool_for_model


@pytest.mark.parametrize("provider", ["aistudio", "local", "self_hosted"])
def test_vl_18_supported_providers(provider):
    model = resolve_model("PaddleOCR-VL-1.8", provider)
    assert model == "PaddleOCR-VL-1.8"
    assert tool_for_model(model) == "paddleocr_vl"


def test_vl_18_rejected_for_qianfan():
    with pytest.raises(ValueError, match="qianfan"):
        resolve_model("PaddleOCR-VL-1.8", "qianfan")
