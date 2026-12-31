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

from paddleocr._utils.version import (
    check_paddle_version_for_config,
    check_paddle_version_for_model,
)


@pytest.mark.parametrize("version", ["3.0.0", "3.0.0.post1", "3.0.9", "2.6.2"])
@pytest.mark.parametrize("model_name", ["PP-OCRv6_medium_rec", "PP-OCRv6_medium_det"])
def test_ppocrv6_rejects_old_paddlepaddle(version, model_name):
    with patch("paddleocr._utils.version._get_paddle_version", return_value=version):
        with pytest.raises(
            RuntimeError,
            match=rf"{model_name} requires paddlepaddle>=3\.1\.0, but found {version}",
        ):
            check_paddle_version_for_model(model_name)


@pytest.mark.parametrize(
    "version", ["3.1.0", "3.1.1", "3.2.0", "3.3.1", "4.0.0", "0.0.0"]
)
@pytest.mark.parametrize("model_name", ["PP-OCRv6_medium_rec", "PP-OCRv6_medium_det"])
def test_ppocrv6_allows_supported_and_dev_paddlepaddle(version, model_name):
    with patch("paddleocr._utils.version._get_paddle_version", return_value=version):
        check_paddle_version_for_model(model_name)


@pytest.mark.parametrize(
    "model_name",
    ["PP-OCRv5_server_rec", "PP-LCNet_x1_0_textline_ori", None],
)
def test_non_ppocrv6_models_allowed_on_paddle_3_0_0(model_name):
    with patch("paddleocr._utils.version._get_paddle_version", return_value="3.0.0"):
        check_paddle_version_for_model(model_name)


def test_config_check_rejects_nested_ppocrv6_on_old_paddle():
    pipeline_config = {
        "pipeline_name": "OCR",
        "SubModules": {
            "TextDetection": {"model_name": "PP-OCRv5_server_det"},
            "TextRecognition": {"model_name": "PP-OCRv6_medium_rec"},
        },
    }
    with patch("paddleocr._utils.version._get_paddle_version", return_value="3.0.0"):
        with pytest.raises(
            RuntimeError,
            match=r"PP-OCRv6_medium_rec requires paddlepaddle>=3\.1\.0, but found 3\.0\.0",
        ):
            check_paddle_version_for_config(pipeline_config)


def test_config_check_allows_nested_ppocrv6_on_supported_paddle():
    pipeline_config = {
        "pipeline_name": "OCR",
        "SubModules": {
            "TextDetection": {"model_name": "PP-OCRv6_medium_det"},
            "TextRecognition": {"model_name": "PP-OCRv6_medium_rec"},
        },
    }
    with patch("paddleocr._utils.version._get_paddle_version", return_value="3.1.0"):
        check_paddle_version_for_config(pipeline_config)


def test_text_recognition_checks_paddle_version_before_predictor_creation():
    from paddleocr import TextRecognition

    with patch("paddleocr._utils.version._get_paddle_version", return_value="3.0.0"):
        with patch("paddleocr._models.base.create_predictor") as mock_create:
            with pytest.raises(
                RuntimeError,
                match=r"PP-OCRv6_medium_rec requires paddlepaddle>=3\.1\.0, but found 3\.0\.0",
            ):
                TextRecognition()
            mock_create.assert_not_called()
