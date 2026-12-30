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
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import pytest

from paddleocr._api_client._async_http import AsyncHTTPClient
from paddleocr._api_client.errors import AuthError


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    paths = []

    def log_message(self, format, *args):
        pass

    def _send(self, status, body, content_type="application/json"):
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        self.__class__.paths.append(self.path)
        if self.path.endswith("/plain"):
            self._send(
                200,
                json.dumps({"code": 0, "data": {"state": "running"}}),
                content_type="text/plain; charset=utf-8",
            )
            return
        if self.path.endswith("/errplain"):
            self._send(
                401,
                json.dumps({"code": 401, "msg": "Unauthorized"}),
                content_type="text/plain",
            )
            return
        if self.path.startswith("/api/v2/ocr/jobs/batch/"):
            self._send(200, json.dumps({"code": 0, "data": {"extractResult": []}}))
            return
        if self.path.startswith("/api/v2/ocr/jobs/"):
            self._send(
                200,
                json.dumps({"code": 0, "data": {"jobId": "job-1", "state": "running"}}),
            )
            return
        self._send(404, json.dumps({"code": 404, "msg": "not found"}))


@pytest.fixture()
def server():
    _Handler.paths = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", _Handler
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_async_client_accepts_json_with_non_json_content_type(server):
    base_url, _ = server

    async def run():
        client = AsyncHTTPClient("token", base_url, timeout=2.0)
        try:
            data = await client.get_job_status("plain")
            assert data["state"] == "running"
            with pytest.raises(AuthError) as exc_info:
                await client.get_job_status("errplain")
            assert str(exc_info.value) == "Authentication failed: Unauthorized"
        finally:
            await client.close()

    asyncio.run(run())


def test_async_job_and_batch_ids_are_percent_encoded(server):
    base_url, handler = server

    async def run():
        client = AsyncHTTPClient("token", base_url, timeout=2.0)
        try:
            await client.get_job_status("job/1?x=2")
            await client.get_batch_status("batch/1?y=3")
        finally:
            await client.close()

    asyncio.run(run())
    job_path, batch_path = handler.paths
    job_id = job_path[len("/api/v2/ocr/jobs/") :]
    batch_id = batch_path[len("/api/v2/ocr/jobs/batch/") :]
    assert job_path.startswith("/api/v2/ocr/jobs/")
    assert batch_path.startswith("/api/v2/ocr/jobs/batch/")
    assert unquote(job_id) == "job/1?x=2"
    assert unquote(batch_id) == "batch/1?y=3"
    assert "/" not in job_id
    assert "/" not in batch_id
    assert "?" not in job_id
    assert "?" not in batch_id
