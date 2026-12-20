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
import runpy
import threading
import unittest
from pathlib import Path

# Load the standalone runner without importing the optional inference providers.
_RUNNER = (
    Path(__file__).resolve().parents[1]
    / "paddleocr_mcp/inference/shared/local_sync_runner.py"
)
LocalSyncRunner = runpy.run_path(str(_RUNNER))["LocalSyncRunner"]


class TestLocalSyncRunner(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runner = LocalSyncRunner(None)
        self.release = threading.Event()
        self.addAsyncCleanup(self.runner.close)
        self.addCleanup(self.release.set)

    async def test_close_rejects_new_calls_and_drains_accepted_work(self):
        first = asyncio.create_task(self.runner.call(self.release.wait, 5))
        queued = asyncio.create_task(self.runner.call(pow, 2, exp=3))
        closing = asyncio.create_task(self.runner.close())
        await asyncio.sleep(0)
        closing.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await closing

        with self.assertRaisesRegex(RuntimeError, "already been closed"):
            await asyncio.wait_for(self.runner.call(int), timeout=1)

        self.release.set()
        await asyncio.wait_for(self.runner.close(), timeout=5)
        self.assertTrue(await first)
        self.assertEqual(await queued, 8)

    async def test_failure_does_not_replace_the_worker(self):
        worker = await self.runner.call(threading.get_ident)
        with self.assertRaises(ValueError):
            await self.runner.call(int, "invalid")
        self.assertEqual(await self.runner.call(threading.get_ident), worker)

    async def test_cancelled_call_does_not_report_invalid_state(self):
        loop = asyncio.get_running_loop()
        errors = []
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _, context: errors.append(context))
        self.addCleanup(loop.set_exception_handler, previous)

        for fail in (False, True):
            started = asyncio.Event()
            self.release.clear()

            def predict(started=started, fail=fail):
                loop.call_soon_threadsafe(started.set)
                self.release.wait(5)
                if fail:
                    raise ValueError("prediction failed")
                return 1

            call = asyncio.create_task(self.runner.call(predict))
            await asyncio.wait_for(started.wait(), timeout=5)
            call.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await call
            self.release.set()
            self.assertEqual(await self.runner.call(int, "42"), 42)

        self.assertEqual(errors, [])
