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

import importlib.util
import sys
import types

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


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="paddleocr_mcp inference requires Python >= 3.10",
)
def test_vl_18_aistudio_inference_instantiation(monkeypatch):
    if importlib.util.find_spec("httpx") is None:
        monkeypatch.setitem(sys.modules, "httpx", types.ModuleType("httpx"))

    from paddleocr._api_client.models import Model
    from paddleocr_mcp.inference.factory import create_inference

    model = resolve_model("PaddleOCR-VL-1.8", "aistudio")
    inference = create_inference(model=model, provider="aistudio", token="test-token")
    assert inference._model is Model.PADDLE_OCR_VL_18


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="paddleocr_mcp inference requires Python >= 3.10",
)
def test_vl_18_aistudio_inference_reports_outdated_paddleocr(monkeypatch):
    if importlib.util.find_spec("httpx") is None:
        monkeypatch.setitem(sys.modules, "httpx", types.ModuleType("httpx"))

    from paddleocr._api_client.errors import InvalidRequestError
    from paddleocr_mcp.inference.paddleocr_vl import aistudio as vl_aistudio

    def _raise_unsupported(model):
        raise InvalidRequestError(f"Unsupported model: {model}")

    monkeypatch.setattr(vl_aistudio, "resolve_document_model", _raise_unsupported)

    with pytest.raises(ValueError, match="upgrade 'paddleocr'"):
        vl_aistudio.PaddleOCRVLAIStudioInference(
            token="test-token", model="PaddleOCR-VL-1.8"
        )
