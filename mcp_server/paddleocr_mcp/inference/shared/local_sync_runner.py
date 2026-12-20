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
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable


class LocalSyncRunner:
    def __init__(self, inference: Any) -> None:
        self._inference = inference
        self._loop = asyncio.get_running_loop()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._shutdown: asyncio.Future | None = None

    @property
    def inference(self) -> Any:
        return self._inference

    async def call(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        if self._shutdown is not None:
            raise RuntimeError("Local sync runner has already been closed")
        return await self._loop.run_in_executor(
            self._executor, partial(func, *args, **kwargs)
        )

    async def close(self) -> None:
        # Stop admission before yielding. All callers wait for the same drain,
        # even if the first caller is cancelled while inference is running.
        if self._shutdown is None:
            self._shutdown = self._loop.run_in_executor(None, self._executor.shutdown)
        await asyncio.shield(self._shutdown)
