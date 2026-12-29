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
import base64
import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("fastmcp")
pytest.importorskip("puremagic")

import httpx
from fastmcp import Client, FastMCP
from PIL import Image

from paddleocr_mcp.inference.base import Inference
from paddleocr_mcp.inference.shared.input_adapters import AIStudioInputAdapter
from paddleocr_mcp.inference.types import DocParsingResult, OCRResult
from paddleocr_mcp.tasks import base
from paddleocr_mcp.tasks.doc_parsing import PPStructureV3Task
from paddleocr_mcp.tasks.ocr import OCRTask


class _FakeInference(Inference):
    def __init__(self, result):
        self._result = result

    @property
    def input_adapter(self):
        return AIStudioInputAdapter()

    async def start(self):
        pass

    async def stop(self):
        pass

    async def predict(self, request):
        return self._result

    def get_valid_params(self):
        return set()

    def get_default_params(self):
        return {}


class _Context:
    async def info(self, message):
        pass


@pytest.fixture
def png():
    image = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(image, format="PNG")
    return image.getvalue()


@pytest.fixture
def local_context(monkeypatch):
    monkeypatch.setattr(base, "get_context", lambda: _Context())


def _document(image_url):
    return DocParsingResult(
        markdown='before<img src="image.png">after',
        pages=1,
        images_mapping={"image.png": image_url},
    )


def test_remote_image_does_not_block_mcp_event_loop(monkeypatch, png):
    # The request can finish quickly only if the MCP event loop gets a chance
    # to run another coroutine while the image server is waiting.
    started = threading.Event()
    release = threading.Event()
    server_released = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            started.set()
            server_released.append(release.wait(timeout=3.0))
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)

        def log_message(self, format, *args):
            pass

    for variable in (
        "ALL_PROXY",
        "all_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
    ):
        monkeypatch.delenv(variable, raising=False)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/image.png"

    async def run():
        mcp = FastMCP("test")
        PPStructureV3Task(_FakeInference(_document(url))).register_tools(mcp)

        async def release_image():
            assert await asyncio.to_thread(started.wait, 5)
            release.set()

        async with Client(mcp) as client:
            release_task = asyncio.create_task(release_image())
            try:
                result = await client.call_tool(
                    "pp_structurev3",
                    {"input_data": "https://example.test/input.pdf"},
                )
                await release_task
            finally:
                release_task.cancel()
                await asyncio.gather(release_task, return_exceptions=True)
            assert not result.is_error
            assert [content.type for content in result.content] == [
                "text",
                "image",
                "text",
            ]
            assert result.content[0].text == "before"
            assert base64.b64decode(result.content[1].data) == png
            assert result.content[1].mimeType == "image/png"
            assert result.content[2].text == "after"

    try:
        asyncio.run(run())
        assert server_released == [True]
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_cancelling_image_download_propagates_and_closes_client(
    monkeypatch, local_context
):
    async def run():
        started = asyncio.Event()
        disconnected = asyncio.Event()
        clients = []

        async def wait_for_image(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                started.set()
                # Do not send a response. The client must close the socket
                # when its caller cancels the pending image download.
                await reader.read()
            except (ConnectionError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()
                await writer.wait_closed()
                disconnected.set()

        server = await asyncio.start_server(wait_for_image, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async_client = httpx.AsyncClient
        sync_client = httpx.Client

        def make_async_client(**kwargs):
            client = async_client(trust_env=False, **kwargs)
            clients.append(client)
            return client

        # A short timeout bounds the original sync implementation's wait
        # when this regression is run against the baseline.
        def make_sync_client(**kwargs):
            return sync_client(trust_env=False, timeout=0.25)

        monkeypatch.setattr(httpx, "AsyncClient", make_async_client)
        monkeypatch.setattr(httpx, "Client", make_sync_client)
        task = PPStructureV3Task(
            _FakeInference(_document(f"http://127.0.0.1:{port}/image.png"))
        )
        call = asyncio.create_task(task._invoke_tool("https://example.test/input.pdf"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await asyncio.wait_for(disconnected.wait(), timeout=2)
            assert len(clients) == 1
            assert clients[0].is_closed
        finally:
            if not call.done():
                call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            server.close()
            await server.wait_closed()
            if started.is_set():
                await asyncio.wait_for(disconnected.wait(), timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["http_status", "network"])
def test_failed_image_download_preserves_markup(monkeypatch, local_context, failure):
    async def run():
        clients = []

        def fail(request):
            if failure == "network":
                raise httpx.ConnectError("offline", request=request)
            return httpx.Response(404)

        async_client = httpx.AsyncClient
        sync_client = httpx.Client

        def make_async_client(**kwargs):
            client = async_client(
                transport=httpx.MockTransport(fail), trust_env=False, **kwargs
            )
            clients.append(client)
            return client

        def make_sync_client(**kwargs):
            client = sync_client(
                transport=httpx.MockTransport(fail), trust_env=False, **kwargs
            )
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", make_async_client)
        monkeypatch.setattr(httpx, "Client", make_sync_client)
        task = PPStructureV3Task(
            _FakeInference(_document("https://example.test/image.png"))
        )
        output = await task._invoke_tool("https://example.test/input.pdf")
        assert [item.type for item in output] == ["text", "text", "text"]
        assert [item.text for item in output] == [
            "before",
            '<img src="image.png">',
            "after",
        ]
        assert len(clients) == 1
        assert clients[0].is_closed

    asyncio.run(run())


def test_formatter_error_is_not_swallowed(local_context):
    task = PPStructureV3Task(_FakeInference(OCRResult("text", 1.0, [])))
    with pytest.raises(TypeError, match="DocParsingTask expected DocParsingResult"):
        asyncio.run(task._invoke_tool("https://example.test/input.pdf"))


def test_image_and_ocr_formatting_remain_compatible(local_context, png):
    async def run():
        document = _document(base64.b64encode(png).decode("ascii"))
        task = PPStructureV3Task(_FakeInference(document))
        image_result = await task._invoke_tool("https://example.test/input.pdf")
        assert [item.type for item in image_result] == ["text", "image", "text"]
        assert base64.b64decode(image_result[1].data) == png
        no_image_result = await task._invoke_tool(
            "https://example.test/input.pdf", return_images=False
        )
        assert no_image_result.text == document.markdown
        ocr = OCRTask(_FakeInference(OCRResult("hello", 0.0, [])))
        assert await ocr._invoke_tool("https://example.test/input.pdf") == "hello"

    asyncio.run(run())
