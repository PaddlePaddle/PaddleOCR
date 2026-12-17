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

import asyncio
import io
import json
from unittest.mock import patch

import pytest
import requests
from urllib3.response import HTTPResponse

from paddleocr._api_client._core import (
    default_payload,
    job_id_for_task,
    resolve_document_model,
    resolve_document_options,
    resolve_ocr_model,
    raise_for_status,
    validate_input_source,
)
from paddleocr._api_client._async_poller import AsyncPoller
from paddleocr._api_client.client import PaddleOCRClient
from paddleocr._api_client.errors import (
    APIError,
    AuthError,
    InvalidRequestError,
    JobFailedError,
    PollTimeoutError,
    ResponseFormatError,
)
from paddleocr._api_client.models import (
    Model,
    OCROptions,
    PaddleOCRVLOptions,
    PPStructureV3Options,
)
from paddleocr._utils.naming import snake_to_camel
from paddleocr._api_client._poller import parse_doc_parsing_result, parse_ocr_result
from paddleocr._api_client.results import Job


def test_ppstructurev3_options_to_payload_uses_official_camel_case_keys():
    assert snake_to_camel("top_p") == "topP"
    assert snake_to_camel("use_e2e_wired_table_rec_model") == "useE2eWiredTableRecModel"

    options = PPStructureV3Options(
        use_e2e_wired_table_rec_model=True,
        format_block_content=True,
        markdown_ignore_labels=["image"],
        text_det_limit_side_len=1280,
        extra_options={"futureOption": "enabled"},
    )
    assert options.to_payload() == {
        "useE2eWiredTableRecModel": True,
        "formatBlockContent": True,
        "markdownIgnoreLabels": ["image"],
        "textDetLimitSideLen": 1280,
        "futureOption": "enabled",
    }


def test_paddleocr_vl_options_include_service_parameters_and_extra_options():
    options = PaddleOCRVLOptions(
        use_ocr_for_image_block=True,
        format_block_content=True,
        markdown_ignore_labels=["image"],
        vlm_extra_args={"temperature": 0.1},
        return_markdown_images=False,
        output_formats=["docx"],
        extra_options={"futureOption": "enabled"},
    )

    assert options.to_payload() == {
        "useOcrForImageBlock": True,
        "formatBlockContent": True,
        "markdownIgnoreLabels": ["image"],
        "vlmExtraArgs": {"temperature": 0.1},
        "returnMarkdownImages": False,
        "outputFormats": ["docx"],
        "futureOption": "enabled",
    }


def test_result_parsers_preserve_raw_fields_and_data_info():
    ocr_line = {
        "result": {
            "dataInfo": {"numPages": 1},
            "ocrResults": [
                {
                    "prunedResult": {"rec_texts": ["hello"]},
                    "ocrImage": "ocr.png",
                    "docPreprocessingImage": "pre.png",
                    "inputImage": "input.png",
                }
            ],
        }
    }
    ocr_result = parse_ocr_result("job-ocr", [ocr_line])
    assert ocr_result.data_info == {"numPages": 1}
    assert ocr_result.pages[0].doc_preprocessing_image_url == "pre.png"
    assert ocr_result.pages[0].input_image_url == "input.png"
    assert ocr_result.pages[0].raw["ocrImage"] == "ocr.png"

    doc_page = {
        "prunedResult": {"blocks": [{"label": "text", "content": "hello"}]},
        "markdown": {
            "text": "hello",
            "images": {"figure.png": "figure-url"},
            "isStart": True,
        },
        "outputImages": {"page.png": "page-url"},
        "inputImage": "input.png",
        "exports": {"docx": "docx-url"},
    }
    doc_line = {
        "result": {
            "dataInfo": {"numPages": 1},
            "layoutParsingResults": [doc_page],
        }
    }
    doc_result = parse_doc_parsing_result("job-doc", [doc_line])
    assert doc_result.data_info == {"numPages": 1}
    assert doc_result.pages[0].pruned_result == doc_page["prunedResult"]
    assert doc_result.pages[0].markdown == doc_page["markdown"]
    assert doc_result.pages[0].exports == {"docx": "docx-url"}
    assert doc_result.pages[0].raw == doc_page


def test_core_resolves_models_and_default_payloads():
    assert resolve_ocr_model("PP-OCRv5") is Model.PP_OCRV5
    assert resolve_ocr_model("PP-OCRv5-latin") is Model.PP_OCRV5_LATIN
    assert resolve_ocr_model("PP-OCRv6") is Model.PP_OCRV6
    assert resolve_document_model("PaddleOCR-VL-1.6") is Model.PADDLE_OCR_VL_16

    assert default_payload(Model.PP_OCRV5) == OCROptions().to_payload()
    assert default_payload(Model.PP_OCRV5_LATIN) == OCROptions().to_payload()
    assert default_payload(Model.PP_OCRV6) == OCROptions().to_payload()
    assert default_payload(Model.PADDLE_OCR_VL_16) == PaddleOCRVLOptions().to_payload()

    with pytest.raises(InvalidRequestError):
        resolve_ocr_model("PP-StructureV3")

    with pytest.raises(InvalidRequestError):
        resolve_document_model("unknown-model")


def test_core_selects_document_options_by_model():
    assert isinstance(
        resolve_document_options(Model.PP_STRUCTURE_V3, None),
        PPStructureV3Options,
    )
    assert isinstance(
        resolve_document_options(Model.PADDLE_OCR_VL_16, None),
        PaddleOCRVLOptions,
    )

    with pytest.raises(InvalidRequestError):
        resolve_document_options(Model.PP_STRUCTURE_V3, PaddleOCRVLOptions())

    with pytest.raises(InvalidRequestError):
        resolve_document_options(Model.PADDLE_OCR_VL_16, PPStructureV3Options())


def test_core_validates_input_source_and_job_task():
    validate_input_source("https://example.test/file.pdf", None)
    validate_input_source(None, "/tmp/file.pdf")

    with pytest.raises(InvalidRequestError):
        validate_input_source(None, None)

    with pytest.raises(InvalidRequestError):
        validate_input_source("https://example.test/file.pdf", "/tmp/file.pdf")

    job = Job(job_id="job-1", model=Model.PP_OCRV5.value, task="ocr")
    assert job_id_for_task(job, "ocr") == "job-1"
    assert job_id_for_task("job-2", "ocr") == "job-2"

    with pytest.raises(InvalidRequestError):
        job_id_for_task(job, "document_parsing")


_POLL_CASES = [
    pytest.param("done", 0.5, 0.0, None, ["status", "result"], id="early-completion"),
    pytest.param(
        "done", 1.0, 0.0, PollTimeoutError, ["status"], id="completion-at-deadline"
    ),
    pytest.param(
        "done", 2.0, 0.0, PollTimeoutError, ["status"], id="completion-after-deadline"
    ),
    pytest.param(
        "done",
        0.5,
        2.0,
        PollTimeoutError,
        ["status", "result"],
        id="result-after-deadline",
    ),
    pytest.param(
        "pending", 2.0, 0.0, PollTimeoutError, ["status"], id="pending-after-deadline"
    ),
    pytest.param(
        "failed", 2.0, 0.0, JobFailedError, ["status"], id="failed-job-after-deadline"
    ),
    pytest.param(
        "http_error", 2.0, 0.0, AuthError, ["status"], id="status-error-after-deadline"
    ),
    pytest.param(
        "bad_result",
        0.5,
        2.0,
        None,
        ["status", "result"],
        id="result-error-after-deadline",
    ),
    pytest.param(
        "bad_url", 2.0, 0.0, ResponseFormatError, ["status"], id="malformed-result-url"
    ),
]


def _poll_status(state):
    if state == "failed":
        return {"state": state, "errorMsg": "Job failed"}
    if state == "pending":
        return {"state": state}
    return {
        "state": "done",
        "resultUrl": (
            {}
            if state == "bad_url"
            else {"jsonUrl": "https://example.test/result.jsonl"}
        ),
    }


@pytest.mark.parametrize(
    "state,status_latency,result_latency,expected_error,expected_calls", _POLL_CASES
)
def test_sync_completed_poll_deadline(
    monkeypatch, state, status_latency, result_latency, expected_error, expected_calls
):
    clock = [100.0]
    calls = []
    monkeypatch.setattr(
        "paddleocr._api_client._poller.time.monotonic", lambda: clock[0]
    )

    def send(adapter, request, **kwargs):
        assert request.method == "GET"
        if request.url == "https://example.test/api/v2/ocr/jobs/job-1":
            calls.append("status")
            clock[0] += status_latency
            status = 401 if state == "http_error" else 200
            payload = {"code": 0, "data": _poll_status(state)}
        else:
            assert request.url == "https://example.test/result.jsonl"
            calls.append("result")
            clock[0] += result_latency
            status = 404 if state == "bad_result" else 200
            payload = {
                "result": {"ocrResults": [{"prunedResult": {"rec_texts": ["hello"]}}]}
            }
        raw = HTTPResponse(
            body=io.BytesIO(json.dumps(payload).encode("utf-8")),
            status=status,
            headers={"Content-Type": "application/json"},
            preload_content=False,
        )
        return adapter.build_response(request, raw)

    monkeypatch.setattr("requests.adapters.HTTPAdapter.send", send)
    if state == "bad_result":
        expected_error = requests.HTTPError
    with PaddleOCRClient(
        token="offline-test",
        base_url="https://example.test",
        request_timeout=5.0,
        poll_timeout=1.0,
    ) as client:
        if expected_error:
            with pytest.raises(expected_error):
                client.wait_ocr_result("job-1")
        else:
            result = client.wait_ocr_result("job-1")
            assert result.pages[0].pruned_result == {"rec_texts": ["hello"]}
    assert calls == expected_calls


@pytest.mark.parametrize(
    "state,status_latency,result_latency,expected_error,expected_calls", _POLL_CASES
)
def test_async_completed_poll_deadline(
    state, status_latency, result_latency, expected_error, expected_calls
):
    async def run():
        clock = [100.0]
        calls = []

        class HTTPBoundary:
            async def get_job_status(self, job_id):
                assert job_id == "job-1"
                calls.append("status")
                clock[0] += status_latency
                if state == "http_error":
                    raise_for_status(401, "Unauthorized")
                return _poll_status(state)

            async def fetch_jsonl(self, url):
                assert url == "https://example.test/result.jsonl"
                calls.append("result")
                clock[0] += result_latency
                if state == "bad_result":
                    raise_for_status(404, "Result unavailable")
                return [{"result": {"ocrResults": []}}]

        error = APIError if state == "bad_result" else expected_error
        loop = asyncio.get_running_loop()
        # Restore the clock before asyncio.run shuts down its event loop.
        with patch.object(loop, "time", lambda: clock[0]):
            poller = AsyncPoller(HTTPBoundary(), max_wait_time=1.0)
            if error:
                with pytest.raises(error):
                    await poller.poll_until_done("job-1")
            else:
                result, data = await poller.poll_until_done("job-1")
                assert result == [{"result": {"ocrResults": []}}]
                assert data["state"] == "done"
        assert calls == expected_calls

    asyncio.run(run())
