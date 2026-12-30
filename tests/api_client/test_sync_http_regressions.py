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

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from paddleocr._api_client._http import HTTPClient


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    paths = []

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.__class__.paths.append(self.path)
        if self.path.startswith("/api/v2/ocr/jobs/batch/"):
            body = json.dumps({"code": 0, "data": {"extractResult": []}}).encode()
            status = 200
        elif self.path.startswith("/api/v2/ocr/jobs/"):
            body = json.dumps(
                {"code": 0, "data": {"jobId": "job-1", "state": "running"}}
            ).encode()
            status = 200
        else:
            status = 404
            body = json.dumps({"code": 404, "msg": "not found"}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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


def test_job_and_batch_ids_are_percent_encoded(server):
    base_url, handler = server
    client = HTTPClient("token", base_url, timeout=5.0)

    client.get_job_status("job/1?x=2")
    client.get_batch_status("batch/1?y=3")

    assert handler.paths == [
        "/api/v2/ocr/jobs/job%2F1%3Fx%3D2",
        "/api/v2/ocr/jobs/batch/batch%2F1%3Fy%3D3",
    ]
