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

"""Tests for the Arabic-script branch of the CTC decoder (issue #18539).

Arabic recognisers emit the text in visual order and `pred_reverse` turns it
back into logical order. Arabic-Indic digits and space separated number groups
were coming out reversed or in visual order.
"""

import pytest

from ppocr.postprocess.rec_postprocess import BaseRecLabelDecode


@pytest.fixture(scope="module")
def decoder():
    return BaseRecLabelDecode()


@pytest.mark.parametrize(
    "visual, logical",
    [
        # Arabic-Indic and Extended Arabic-Indic digits keep their order.
        ("١٢٣", "١٢٣"),
        ("۱۲۳", "۱۲۳"),
        ("٢٠٢٦/١٢/١٤", "٢٠٢٦/١٢/١٤"),
        ("السعر ١٢٣٤٫٥٦ ريال", "لاير ١٢٣٤٫٥٦ رعسلا"),
        # Space separated number groups swap, the digits inside a group do not.
        ("0711 123 456", "456 123 0711"),
        ("الهاتف ٠١٠ ١٢٣ ٤٥٦٧", "٤٥٦٧ ١٢٣ ٠١٠ فتاهلا"),
        ("12:30 – 13:00", "13:00 – 12:30"),
        # A Latin run is a left-to-right island and is left alone.
        ("abc def", "abc def"),
        ("abc 123", "abc 123"),
        # Arabic letters are still reversed, as before.
        ("مرحبا", "ابحرم"),
        ("مرحبا بالعالم", "ملاعلاب ابحرم"),
    ],
)
def test_pred_reverse_keeps_digits_readable(decoder, visual, logical):
    assert decoder.pred_reverse(visual) == logical
