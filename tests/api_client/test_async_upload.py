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
import hashlib
import io
import json
from contextlib import asynccontextmanager
from threading import get_ident

import pytest
from aiohttp import web

from paddleocr import AsyncPaddleOCRClient
from paddleocr._api_client import _async_http
from paddleocr._api_client._http import API_PATH
from paddleocr._api_client.errors import InvalidRequestError


@asynccontextmanager
async def _serve(handler):
    app = web.Application()
    app.router.add_post(API_PATH, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = runner.addresses[0][1]
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@pytest.fixture
def opened_files(monkeypatch):
    files = []

    class TrackedFile(io.BufferedReader):
        def __init__(self, path, mode):
            super().__init__(io.FileIO(path, mode))
            self.read_sizes = []
            self.read_threads = []

        def read(self, size=-1):
            self.read_sizes.append(size)
            self.read_threads.append(get_ident())
            return super().read(size)

    def track_open(path, mode):
        file = TrackedFile(path, mode)
        files.append(file)
        return file

    monkeypatch.setattr(_async_http, "open", track_open, raising=False)
    return files


@pytest.mark.parametrize("size", [0, 3, 8 * 1024 * 1024 + 13])
def test_async_file_upload_streams_multipart(tmp_path, opened_files, size):
    path = tmp_path / "document.pdf"
    contents = (b"abc123" * (size // 6 + 1))[:size]
    path.write_bytes(contents)
    expected_digest = hashlib.sha256(contents).hexdigest()
    received = {}

    async def handler(request):
        received["length"] = request.content_length
        reader = await request.multipart()
        async for field in reader:
            if field.name == "file":
                received["filename"] = field.filename
                received["mime_type"] = field.headers["Content-Type"]
                digest = hashlib.sha256()
                count = 0
                while True:
                    chunk = await field.read_chunk()
                    if not chunk:
                        break
                    count += len(chunk)
                    digest.update(chunk)
                received["size"] = count
                received["digest"] = digest.hexdigest()
            else:
                received[field.name] = await field.text()
        return web.json_response({"code": 0, "data": {"jobId": "job-1"}})

    async def upload():
        async with _serve(handler) as base_url:
            async with AsyncPaddleOCRClient(
                token="test-token", base_url=base_url, request_timeout=10
            ) as client:
                job = await client.submit_ocr(
                    file_path=str(path), page_ranges="1-3", batch_id="batch-1"
                )
                assert job.job_id == "job-1"
                assert received["model"] == job.model

    asyncio.run(upload())

    assert received["length"] > size
    assert received["filename"] == path.name
    assert received["mime_type"] == "application/octet-stream"
    assert received["size"] == size
    assert received["digest"] == expected_digest
    assert received["pageRanges"] == "1-3"
    assert received["batchId"] == "batch-1"
    assert isinstance(json.loads(received["optionalPayload"]), dict)
    assert len(opened_files) == 1
    assert opened_files[0].closed
    assert opened_files[0].read_sizes
    assert all(0 <= n <= 1024 * 1024 for n in opened_files[0].read_sizes)
    assert all(thread != get_ident() for thread in opened_files[0].read_threads)


def test_async_file_upload_closes_file_on_api_error(tmp_path, opened_files):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"pdf data")

    async def handler(request):
        await request.read()
        return web.json_response({"code": 400, "msg": "Bad request"}, status=400)

    async def upload():
        async with _serve(handler) as base_url:
            async with AsyncPaddleOCRClient(
                token="test-token", base_url=base_url, request_timeout=10
            ) as client:
                with pytest.raises(InvalidRequestError):
                    await client.submit_document_parsing(file_path=str(path))

    asyncio.run(upload())

    assert len(opened_files) == 1
    assert opened_files[0].closed


def test_async_file_upload_closes_file_on_cancellation(tmp_path, opened_files):
    path = tmp_path / "document.pdf"
    with path.open("wb") as file:
        file.truncate(32 * 1024 * 1024)

    async def upload():
        file_started = asyncio.Event()
        release_server = asyncio.Event()

        async def handler(request):
            reader = await request.multipart()
            async for field in reader:
                if field.name == "file":
                    await field.read_chunk()
                    file_started.set()
                    await release_server.wait()
                    break
            return web.json_response({"code": 0, "data": {"jobId": "job-1"}})

        async with _serve(handler) as base_url:
            async with AsyncPaddleOCRClient(
                token="test-token", base_url=base_url, request_timeout=10
            ) as client:
                task = asyncio.create_task(client.submit_ocr(file_path=str(path)))
                try:
                    await asyncio.wait_for(file_started.wait(), timeout=5)
                    assert not task.done()
                    assert len(opened_files) == 1
                    assert not opened_files[0].closed
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert len(opened_files) == 1
                    assert opened_files[0].closed
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    release_server.set()

    asyncio.run(upload())


def test_async_file_upload_missing_path(tmp_path, opened_files):
    async def upload():
        async with AsyncPaddleOCRClient(
            token="test-token", base_url="http://127.0.0.1:1"
        ) as client:
            with pytest.raises(FileNotFoundError):
                await client.submit_ocr(file_path=str(tmp_path / "missing.pdf"))

    asyncio.run(upload())
    assert not opened_files
