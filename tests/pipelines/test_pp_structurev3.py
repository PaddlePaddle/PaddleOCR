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

from paddleocr import PPStructureV3
from ..testing_utils import (
    TEST_DATA_DIR,
    check_simple_inference_result,
    check_wrapper_simple_inference_param_forwarding,
)


@pytest.fixture(scope="module")
def pp_structurev3_pipeline():
    return PPStructureV3()


@pytest.mark.resource_intensive
@pytest.mark.parametrize(
    "image_path",
    [
        TEST_DATA_DIR / "doc_with_formula.png",
    ],
)
def test_predict(pp_structurev3_pipeline, image_path):
    result = pp_structurev3_pipeline.predict(str(image_path))

    check_simple_inference_result(result)
    res = result[0]
    overall_ocr_res = res["overall_ocr_res"]
    assert len(overall_ocr_res["dt_polys"]) > 0
    assert len(overall_ocr_res["rec_texts"]) > 0
    assert len(overall_ocr_res["rec_polys"]) > 0
    assert len(overall_ocr_res["rec_boxes"]) > 0


@pytest.mark.parametrize(
    "params",
    [
        {"use_doc_orientation_classify": False},
        {"use_doc_unwarping": False},
        {"use_table_recognition": False},
        {"use_formula_recognition": False},
        {"layout_threshold": 0.88},
        {"layout_threshold": [0.45, 0.4]},
        {"layout_threshold": {0: 0.45, 2: 0.48, 7: 0.4}},
        {"layout_nms": False},
        {"layout_unclip_ratio": 1.1},
        {"layout_unclip_ratio": [1.2, 1.5]},
        {"layout_unclip_ratio": {0: 1.2, 2: 1.5, 7: 1.8}},
        {"layout_merge_bboxes_mode": "large"},
        {"layout_merge_bboxes_mode": {0: "large", 2: "small", 7: "union"}},
        {"text_det_limit_side_len": 640, "text_det_limit_type": "min"},
        {"text_det_thresh": 0.5},
        {"text_det_box_thresh": 0.3},
        {"text_det_unclip_ratio": 3.0},
        {"text_rec_score_thresh": 0.5},
    ],
)
def test_predict_params(
    monkeypatch,
    pp_structurev3_pipeline,
    params,
):
    check_wrapper_simple_inference_param_forwarding(
        monkeypatch,
        pp_structurev3_pipeline,
        "paddlex_pipeline",
        "dummy_path",
        params,
    )


@pytest.fixture
def no_pipeline_creation(monkeypatch):
    monkeypatch.setattr(PPStructureV3, "_create_paddlex_pipeline", lambda self: None)


def _general_ocr_submodules(pipeline):
    subpipelines = pipeline._merged_paddlex_config["SubPipelines"]
    return (
        subpipelines["GeneralOCR"]["SubModules"],
        subpipelines["TableRecognition"]["SubPipelines"]["GeneralOCR"]["SubModules"],
    )


@pytest.mark.parametrize(
    "lang",
    [None, "ch", "chinese_cht", "en", "japan", "fr", "de", "vi", "ku", "az", "fi"],
)
def test_pp_ocrv6_model_names(no_pipeline_creation, lang):
    lang_arg = {} if lang is None else {"lang": lang}
    pipeline = PPStructureV3(ocr_version="PP-OCRv6", paddlex_config={}, **lang_arg)

    for modules in _general_ocr_submodules(pipeline):
        assert modules["TextDetection"]["model_name"] == "PP-OCRv6_medium_det"
        assert modules["TextRecognition"]["model_name"] == "PP-OCRv6_medium_rec"


def test_no_ocr_options_preserves_config(no_pipeline_creation):
    assert PPStructureV3(paddlex_config={})._merged_paddlex_config == {}


@pytest.mark.parametrize(
    "lang, ocr_version, det, rec",
    [
        ("ch", None, "PP-OCRv5_server_det", "PP-OCRv5_server_rec"),
        ("ru", None, "PP-OCRv5_server_det", "eslav_PP-OCRv5_mobile_rec"),
        ("ar", None, "PP-OCRv3_mobile_det", "arabic_PP-OCRv3_mobile_rec"),
        ("ch", "PP-OCRv5", "PP-OCRv5_server_det", "PP-OCRv5_server_rec"),
        ("en", "PP-OCRv4", "PP-OCRv4_mobile_det", "en_PP-OCRv4_mobile_rec"),
        ("ch", "PP-OCRv3", "PP-OCRv3_mobile_det", "PP-OCRv3_mobile_rec"),
    ],
)
def test_legacy_ocr_model_names_unchanged(
    no_pipeline_creation, lang, ocr_version, det, rec
):
    pipeline = PPStructureV3(lang=lang, ocr_version=ocr_version, paddlex_config={})

    for modules in _general_ocr_submodules(pipeline):
        assert modules["TextDetection"]["model_name"] == det
        assert modules["TextRecognition"]["model_name"] == rec


@pytest.mark.parametrize("lang", ["pi", "ru", "ar", "korean", "xx", "", "EN"])
def test_unsupported_lang_version_raises(no_pipeline_creation, lang):
    with pytest.raises(ValueError, match="No models are available"):
        PPStructureV3(lang=lang, ocr_version="PP-OCRv6", paddlex_config={})


@pytest.mark.parametrize("override", [{}, {"text_detection_model_name": "custom"}])
def test_unknown_ocr_version_raises(no_pipeline_creation, override):
    with pytest.raises(ValueError, match="Invalid OCR version: PP-OCRv7"):
        PPStructureV3(ocr_version="PP-OCRv7", paddlex_config={}, **override)


@pytest.mark.parametrize(
    "option, module, key",
    [
        ("text_detection_model_name", "TextDetection", "model_name"),
        ("text_detection_model_dir", "TextDetection", "model_dir"),
        ("text_recognition_model_name", "TextRecognition", "model_name"),
        ("text_recognition_model_dir", "TextRecognition", "model_dir"),
    ],
)
def test_explicit_ocr_model_overrides_v6(no_pipeline_creation, option, module, key):
    with pytest.warns(UserWarning, match="`lang` and `ocr_version` will be ignored"):
        pipeline = PPStructureV3(
            lang="pi", ocr_version="PP-OCRv6", paddlex_config={}, **{option: "custom"}
        )

    for modules in _general_ocr_submodules(pipeline):
        assert modules == {module: {key: "custom"}}


# TODO: Test constructor and other methods
