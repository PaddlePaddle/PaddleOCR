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

import re
from typing import Any, Optional, Tuple

_PPOCRV6_MODEL_PREFIX = "PP-OCRv6"
_PPOCRV6_MIN_PADDLE_VERSION = (3, 1, 0)
_PPOCRV6_MIN_PADDLE_VERSION_STR = "3.1.0"
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


def _parse_version_tuple(version_str: str) -> Optional[Tuple[int, int, int]]:
    if not isinstance(version_str, str):
        return None
    match = _VERSION_PATTERN.match(version_str.strip())
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def _get_paddle_version() -> Optional[str]:
    try:
        import paddle
    except ImportError:
        return None
    return getattr(paddle, "__version__", None)


def check_paddle_version_for_model(model_name: Optional[str]) -> None:
    """Validate minimum PaddlePaddle version required by the given model."""
    if not isinstance(model_name, str) or not model_name.startswith(
        _PPOCRV6_MODEL_PREFIX
    ):
        return

    paddle_version = _get_paddle_version()
    if not paddle_version:
        return

    parsed = _parse_version_tuple(paddle_version)
    # Ignore unparseable versions and source/dev builds that report "0.0.0".
    if parsed is None or parsed == (0, 0, 0):
        return

    if parsed < _PPOCRV6_MIN_PADDLE_VERSION:
        raise RuntimeError(
            f"{model_name} requires paddlepaddle>={_PPOCRV6_MIN_PADDLE_VERSION_STR}, "
            f"but found {paddle_version}. "
            f"Please upgrade PaddlePaddle (e.g., `pip install --upgrade paddlepaddle>={_PPOCRV6_MIN_PADDLE_VERSION_STR}`)."
        )


def check_paddle_version_for_config(config: Any) -> None:
    """Recursively validate model names inside a pipeline config dict/list."""
    if isinstance(config, dict):
        model_name = config.get("model_name")
        if isinstance(model_name, str):
            check_paddle_version_for_model(model_name)
        for value in config.values():
            if isinstance(value, (dict, list, tuple)):
                check_paddle_version_for_config(value)
    elif isinstance(config, (list, tuple)):
        for item in config:
            if isinstance(item, (dict, list, tuple)):
                check_paddle_version_for_config(item)
