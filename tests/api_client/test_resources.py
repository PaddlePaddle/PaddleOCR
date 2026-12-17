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

from pathlib import Path

import pytest

from paddleocr._api_client.client import PaddleOCRClient
from paddleocr._api_client.errors import InvalidRequestError
from paddleocr._api_client.results import (
    DocParsingPage,
    DocParsingResult,
    OCRPage,
    OCRResult,
)


class _Response:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        return None


def test_save_resource_writes_single_url(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return _Response(b"content")

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)

    client = PaddleOCRClient(token="token", request_timeout=12.0)
    saved_path = client.save_resource(
        "https://example.test/path/image.png", str(tmp_path)
    )

    assert saved_path == str(tmp_path / "image.png")
    assert (tmp_path / "image.png").read_bytes() == b"content"
    assert calls == [("https://example.test/path/image.png", 12.0)]


def test_save_ocr_result_resources_uses_stable_page_names(tmp_path, monkeypatch):
    contents = [b"one", b"two"]

    def fake_get(url, timeout):
        return _Response(contents.pop(0))

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)

    client = PaddleOCRClient(token="token")
    result = OCRResult(
        job_id="job-1",
        pages=[
            OCRPage(pruned_result={}, ocr_image_url="https://example.test/a.png?sig=1"),
            OCRPage(pruned_result={}, ocr_image_url="https://example.test/b.jpg"),
        ],
    )

    saved_paths = client.save_ocr_result_resources(result, str(tmp_path))

    assert saved_paths == [
        str(tmp_path / "ocr-page-1.png"),
        str(tmp_path / "ocr-page-2.jpg"),
    ]
    assert (tmp_path / "ocr-page-1.png").read_bytes() == b"one"
    assert (tmp_path / "ocr-page-2.jpg").read_bytes() == b"two"


def test_save_document_parsing_result_resources_sorts_and_validates_keys(
    tmp_path, monkeypatch
):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return _Response(url.encode())

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)

    client = PaddleOCRClient(token="token")
    result = DocParsingResult(
        job_id="job-1",
        pages=[
            DocParsingPage(
                markdown_text="",
                markdown_images={
                    "b.png": "https://example.test/b",
                    "a.png": "https://example.test/a",
                },
                output_images={"rendered.jpg": "https://example.test/rendered"},
            )
        ],
    )

    saved_paths = client.save_document_parsing_result_resources(result, str(tmp_path))

    assert saved_paths == [
        str(tmp_path / "a.png"),
        str(tmp_path / "b.png"),
        str(tmp_path / "rendered.jpg"),
    ]
    assert calls == [
        "https://example.test/a",
        "https://example.test/b",
        "https://example.test/rendered",
    ]

    for unsafe_key in ("../escape.png", "nested\\escape.png"):
        bad_result = DocParsingResult(
            job_id="job-2",
            pages=[
                DocParsingPage(
                    markdown_text="",
                    markdown_images={unsafe_key: "https://example.test/escape"},
                )
            ],
        )
        with pytest.raises(InvalidRequestError):
            client.save_document_parsing_result_resources(bad_result, str(tmp_path))


@pytest.mark.parametrize("resource_kind", ["markdown_images", "output_images"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_document_resources_keep_same_named_images_from_different_pages(
    tmp_path, monkeypatch, resource_kind, overwrite
):
    payloads = {
        "https://example.test/page-one": b"page-one",
        "https://example.test/page-two": b"page-two",
    }
    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return _Response(payloads[url])

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)
    pages = [
        DocParsingPage(
            markdown_text="one",
            **{resource_kind: {"shared.png": "https://example.test/page-one"}},
        ),
        DocParsingPage(
            markdown_text="two",
            **{resource_kind: {"shared.png": "https://example.test/page-two"}},
        ),
    ]
    client = PaddleOCRClient(token="token", request_timeout=12.0)
    try:
        saved_paths = client.save_document_parsing_result_resources(
            DocParsingResult(job_id="job-pages", pages=pages),
            str(tmp_path),
            overwrite=overwrite,
        )
    finally:
        client.close()

    assert saved_paths == [
        str(tmp_path / "page-1" / "shared.png"),
        str(tmp_path / "page-2" / "shared.png"),
    ]
    assert (tmp_path / "page-1" / "shared.png").read_bytes() == b"page-one"
    assert (tmp_path / "page-2" / "shared.png").read_bytes() == b"page-two"
    assert calls == [(url, 12.0) for url in payloads]


def test_document_resources_keep_page_indices_and_resource_order(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return _Response(url.encode())

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)
    result = DocParsingResult(
        job_id="job-order",
        pages=[
            DocParsingPage(markdown_text="empty"),
            DocParsingPage(
                markdown_text="second",
                markdown_images={
                    "b.png": "https://example.test/b",
                    "a.png": "https://example.test/a",
                },
                output_images={"rendered.jpg": "https://example.test/rendered"},
            ),
            DocParsingPage(
                markdown_text="third",
                output_images={"last.png": "https://example.test/last"},
            ),
        ],
    )
    client = PaddleOCRClient(token="token")
    try:
        saved_paths = client.save_document_parsing_result_resources(
            result, str(tmp_path)
        )
    finally:
        client.close()

    assert saved_paths == [
        str(tmp_path / "page-2" / "a.png"),
        str(tmp_path / "page-2" / "b.png"),
        str(tmp_path / "page-2" / "rendered.jpg"),
        str(tmp_path / "page-3" / "last.png"),
    ]
    assert calls == [
        "https://example.test/a",
        "https://example.test/b",
        "https://example.test/rendered",
        "https://example.test/last",
    ]
    assert not (tmp_path / "page-1").exists()
    for saved_path, url in zip(saved_paths, calls):
        assert Path(saved_path).read_bytes() == url.encode()


def test_document_resources_with_empty_pages_do_not_create_directories(
    tmp_path, monkeypatch
):
    def unexpected_get(url, timeout):
        raise AssertionError("Empty pages must not download resources")

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", unexpected_get)
    result = DocParsingResult(
        job_id="job-empty",
        pages=[
            DocParsingPage(markdown_text="one"),
            DocParsingPage(markdown_text="two"),
        ],
    )
    client = PaddleOCRClient(token="token")
    try:
        assert (
            client.save_document_parsing_result_resources(result, str(tmp_path)) == []
        )
    finally:
        client.close()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("overwrite", [False, True])
def test_document_resources_preserve_existing_file_overwrite_rules(
    tmp_path, monkeypatch, overwrite
):
    existing = tmp_path / "page-1" / "shared.png"
    existing.parent.mkdir()
    existing.write_bytes(b"old")
    unrelated = tmp_path / "notes.txt"
    unrelated.write_bytes(b"keep")
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return _Response(url.encode())

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", fake_get)
    result = DocParsingResult(
        job_id="job-overwrite",
        pages=[
            DocParsingPage(
                markdown_text="one",
                output_images={"shared.png": "https://example.test/one"},
            ),
            DocParsingPage(
                markdown_text="two",
                output_images={"shared.png": "https://example.test/two"},
            ),
        ],
    )
    client = PaddleOCRClient(token="token")
    try:
        if overwrite:
            saved_paths = client.save_document_parsing_result_resources(
                result, str(tmp_path), overwrite=True
            )
            assert saved_paths == [
                str(existing),
                str(tmp_path / "page-2" / "shared.png"),
            ]
            assert existing.read_bytes() == b"https://example.test/one"
            assert Path(saved_paths[1]).read_bytes() == b"https://example.test/two"
        else:
            with pytest.raises(InvalidRequestError, match="Destination already exists"):
                client.save_document_parsing_result_resources(result, str(tmp_path))
            assert existing.read_bytes() == b"old"
            assert calls == []
    finally:
        client.close()
    assert unrelated.read_bytes() == b"keep"


def test_document_resources_validate_page_keys_before_creating_page_directory(
    tmp_path, monkeypatch
):
    def unexpected_get(url, timeout):
        raise AssertionError("Unsafe resource keys must not download")

    monkeypatch.setattr("paddleocr._api_client._resources.requests.get", unexpected_get)
    result = DocParsingResult(
        job_id="job-unsafe",
        pages=[
            DocParsingPage(
                markdown_text="one",
                output_images={"../escape.png": "https://example.test/escape"},
            ),
            DocParsingPage(markdown_text="two"),
        ],
    )
    client = PaddleOCRClient(token="token")
    try:
        with pytest.raises(InvalidRequestError, match="Unsafe resource filename"):
            client.save_document_parsing_result_resources(result, str(tmp_path))
    finally:
        client.close()
    assert list(tmp_path.iterdir()) == []
