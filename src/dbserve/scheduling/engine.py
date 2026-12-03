from __future__ import annotations

import asyncio
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol


class InferenceBackend(Protocol):
    def infer(
        self, tensors: list[Any]
    ) -> tuple[list[dict[str, Any]], float] | list[dict[str, Any]]: ...


@dataclass
class Request:
    tensor: Any
    future: asyncio.Future[dict[str, Any]]
    enqueued: float


class Scheduler:
    """Asynchronous Dynamic Batching Scheduler."""

    def __init__(
        self,
        model: Any,
        mode: str = "none",
        fixed_size: int = 8,
        max_batch: int = 16,
        max_wait_ms: float = 20.0,
        max_queue: int = 512,
    ) -> None:
        if mode not in ("none", "fixed", "adaptive", "slo_aware"):
            raise ValueError("mode must be one of: 'none', 'fixed', 'adaptive', 'slo_aware'")
        self.model = model
        self.mode = mode
        self.fixed_size = fixed_size
        self.max_batch = max_batch
        self.wait = max_wait_ms / 1000.0
        self.queue: asyncio.Queue[Request] = asyncio.Queue(maxsize=max_queue)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.task: asyncio.Task[None] | None = None
        self.total = 0
        self.batches = 0
        self.batch_hist: dict[int, int] = {}
        self.closed = False

    async def start(self) -> None:
        """Start the background batching worker."""
        self.task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        """Gracefully stop the worker, drain remaining futures, and shut down executor."""
        self.closed = True
        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        while not self.queue.empty():
            item = self.queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(RuntimeError("Server shutting down"))
        self.executor.shutdown(wait=True)

    async def submit(self, tensor: Any) -> dict[str, Any]:
        """Submit a preprocessed tensor to the inference queue."""
        if self.closed:
            raise RuntimeError("Server is shutting down")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        item = Request(tensor, fut, time.perf_counter())
        self.queue.put_nowait(item)
        return await fut

    def _target(self, pending: int) -> int:
        """Determine target batch size based on queue depth."""
        if self.mode == "none":
            return 1
        if self.mode == "fixed":
            return self.fixed_size
        if pending <= 2:
            return 1
        if pending <= 8:
            return min(8, self.max_batch)
        return self.max_batch

    async def _worker(self) -> None:
        """Core batch aggregation and dispatch loop."""
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            batch: list[Request] = [first]

            if self.mode == "none":
                target = 1
            elif self.mode == "fixed":
                target = self.fixed_size
            else:
                target = self._target(1 + self.queue.qsize())

            while len(batch) < target and not self.queue.empty():
                try:
                    nxt = self.queue.get_nowait()
                    batch.append(nxt)
                except asyncio.QueueEmpty:
                    break

            if self.mode != "none" and len(batch) < target:
                deadline = time.perf_counter() + self.wait
                while len(batch) < target:
                    try:
                        nxt = self.queue.get_nowait()
                        batch.append(nxt)
                        continue
                    except asyncio.QueueEmpty:
                        pass

                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                        batch.append(nxt)
                    except TimeoutError:
                        break

            start = time.perf_counter()
            try:
                infer_out = await loop.run_in_executor(
                    self.executor, self.model.infer, [r.tensor for r in batch]
                )
                end = time.perf_counter()
                server_batch_ms = round((end - start) * 1000.0, 3)

                if isinstance(infer_out, tuple) and len(infer_out) == 2:
                    results, gpu_time_ms = infer_out
                else:
                    results = infer_out
                    gpu_time_ms = server_batch_ms

                self.total += len(batch)
                self.batches += 1
                self.batch_hist[len(batch)] = self.batch_hist.get(len(batch), 0) + 1

                for r, pred in zip(batch, results, strict=True):
                    if not r.future.done():
                        r.future.set_result(
                            {
                                **pred,
                                "batch_size": len(batch),
                                "queue_ms": round((start - r.enqueued) * 1000.0, 3),
                                "gpu_batch_ms": gpu_time_ms,
                                "server_batch_ms": server_batch_ms,
                            }
                        )
            except Exception as exc:
                for r in batch:
                    if not r.future.done():
                        r.future.set_exception(exc)
