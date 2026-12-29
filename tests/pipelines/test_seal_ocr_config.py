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

from unittest.mock import Mock

import pytest

from paddleocr import PPChatOCRv4Doc, PPDocTranslation, PPStructureV3


@pytest.mark.parametrize(
    "pipeline_cls", [PPStructureV3, PPDocTranslation, PPChatOCRv4Doc]
)
def test_seal_ocr_constructor_options_are_independent(monkeypatch, pipeline_cls):
    create_pipeline = Mock()
    monkeypatch.setattr("paddleocr._pipelines.base.create_pipeline", create_pipeline)

    pipeline_cls(
        device="cpu",
        use_seal_recognition=True,
        text_det_limit_side_len=640,
        text_rec_score_thresh=0.25,
        seal_det_limit_side_len=960,
        seal_rec_score_thresh=0.85,
    )

    pipelines = create_pipeline.call_args.kwargs["config"]["SubPipelines"]
    if "LayoutParser" in pipelines:
        pipelines = pipelines["LayoutParser"]["SubPipelines"]
    general = pipelines["GeneralOCR"]["SubModules"]
    seal = pipelines["SealRecognition"]["SubPipelines"]["SealOCR"]["SubModules"]
    assert general["TextDetection"]["limit_side_len"] == 640
    assert general["TextRecognition"]["score_thresh"] == 0.25
    assert seal["TextDetection"]["limit_side_len"] == 960
    assert seal["TextRecognition"]["score_thresh"] == 0.85
