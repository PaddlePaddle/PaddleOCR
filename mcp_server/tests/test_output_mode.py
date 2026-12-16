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
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from fastmcp import Client, FastMCP

from paddleocr_mcp.inference import create_inference
from paddleocr_mcp.inference.types import DocParsingResult, OCRResult, TextLine
from paddleocr_mcp.tasks import create_task


class TestOutputMode(IsolatedAsyncioTestCase):
    async def test_output_mode(self):
        for model in ("PP-OCRv6", "PP-StructureV3", "PaddleOCR-VL"):
            with self.subTest(model=model):
                await self._check_tool(model)

    async def _check_tool(self, model):
        backend = create_inference(
            model, "self_hosted", base_url="https://example.invalid"
        )
        task = create_task(model, backend)
        is_ocr = task.tool_name == "ocr"
        backend.predict = AsyncMock(
            return_value=(
                OCRResult("Hello", 0.95, [TextLine("Hello", 0.95, [1, 2, 3, 4])])
                if is_ocr
                else DocParsingResult("# Report", 7, {})
            )
        )
        server = FastMCP("test", mask_error_details=True)
        task.register_tools(server)
        args = {"input_data": "https://example.invalid/page.png"}
        async with Client(server) as client:
            (tool,) = (await client.list_tools_mcp()).tools
            mode = tool.inputSchema["properties"]["output_mode"]
            self.assertCountEqual(mode.get("enum", []), ["simple", "detailed"])
            self.assertEqual(mode["default"], "simple")
            self.assertNotIn("output_mode", tool.inputSchema["required"])
            self.assertIn(
                "bounding boxes" if is_ocr else "page count", mode["description"]
            )

            for value in ("json", "invalid"):
                result = await client.call_tool_mcp(
                    tool.name, {**args, "output_mode": value}
                )
                self.assertTrue(result.isError)
                for choice in mode["enum"]:
                    self.assertIn(choice, result.content[0].text)
            backend.predict.assert_not_awaited()

            default = await client.call_tool_mcp(tool.name, args)
            simple = await client.call_tool_mcp(
                tool.name, {**args, "output_mode": "simple"}
            )
            detailed = await client.call_tool_mcp(
                tool.name, {**args, "output_mode": "detailed"}
            )
            for result in (default, simple, detailed):
                self.assertFalse(result.isError)
            self.assertEqual(default.content, simple.content)
            if is_ocr:
                self.assertTrue(simple.content[0].text.startswith("Hello"))
                line = json.loads(detailed.content[0].text)["text_lines"][0]
                self.assertEqual(line["bbox"], [1, 2, 3, 4])
                self.assertEqual(line["confidence"], 0.95)
            else:
                self.assertEqual([c.text for c in simple.content], ["# Report"])
                self.assertEqual(
                    [c.text for c in detailed.content], ["# Report", "Pages: 7"]
                )
