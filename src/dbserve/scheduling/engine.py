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
    preprocess_ms: float = 0.0
    request_id: str | None = None
    deadline_ms: float | None = None
    cancelled: bool = False


class Scheduler:
    """Asynchronous Dynamic Batching Scheduler with backpressure, timeouts, and cancellation."""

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
        self.shed_total = 0
        self.timeout_total = 0
        self.cancelled_total = 0
        self.closed = False
        self._in_flight: asyncio.Future[Any] | None = None

    async def start(self) -> None:
        """Start the background batching worker."""
        self.task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        """Gracefully stop the worker, drain in-flight batches, and reject pending requests."""
        self.closed = True
        if self._in_flight is not None and not self._in_flight.done():
            with contextlib.suppress(Exception):
                await self._in_flight

        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task

        while not self.queue.empty():
            item = self.queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(RuntimeError("Server shutting down"))
        self.executor.shutdown(wait=True)

    async def submit(
        self,
        tensor: Any,
        *,
        preprocess_ms: float = 0.0,
        request_id: str | None = None,
        timeout_ms: float | None = None,
        deadline_ms: float | None = None,
    ) -> dict[str, Any]:
        """Submit a preprocessed tensor to the inference queue with optional timeout."""
        if self.closed:
            raise RuntimeError("Server is shutting down")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        item = Request(
            tensor=tensor,
            future=fut,
            enqueued=time.perf_counter(),
            preprocess_ms=preprocess_ms,
            request_id=request_id,
            deadline_ms=deadline_ms,
        )
        self.queue.put_nowait(item)

        try:
            if timeout_ms is not None and timeout_ms > 0:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_ms / 1000.0)
            return await fut
        except TimeoutError:
            item.cancelled = True
            self.timeout_total += 1
            if not fut.done():
                fut.cancel()
            raise
        except asyncio.CancelledError:
            item.cancelled = True
            self.cancelled_total += 1
            if not fut.done():
                fut.cancel()
            raise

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

    async def _next_active(self, timeout: float | None = None) -> Request | None:
        """Pop the next non-cancelled request, optionally waiting up to `timeout` seconds."""
        while True:
            if timeout is None:
                item = await self.queue.get()
            else:
                if timeout <= 0:
                    return None
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                except TimeoutError:
                    return None
            if not item.cancelled and not item.future.done():
                return item

    def _pop_nowait_active(self) -> Request | None:
        while not self.queue.empty():
            try:
                item = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
            if not item.cancelled and not item.future.done():
                return item
        return None

    async def _worker(self) -> None:
        """Core batch aggregation and dispatch loop."""
        loop = asyncio.get_running_loop()
        while not self.closed:
            first = await self._next_active()
            if first is None:
                continue
            batch: list[Request] = [first]

            if self.mode == "none":
                target = 1
            elif self.mode == "fixed":
                target = self.fixed_size
            else:
                target = self._target(1 + self.queue.qsize())

            while len(batch) < target:
                nxt = self._pop_nowait_active()
                if nxt is None:
                    break
                batch.append(nxt)

            if self.mode != "none" and len(batch) < target:
                deadline = time.perf_counter() + self.wait
                while len(batch) < target:
                    nxt = self._pop_nowait_active()
                    if nxt is not None:
                        batch.append(nxt)
                        continue
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    nxt = await self._next_active(timeout=remaining)
                    if nxt is None:
                        break
                    batch.append(nxt)

            active_batch = [r for r in batch if not r.cancelled and not r.future.done()]
            if not active_batch:
                continue

            start = time.perf_counter()
            try:
                if hasattr(self.model, "infer_timed"):
                    exec_fut = loop.run_in_executor(
                        self.executor,
                        self.model.infer_timed,
                        [r.tensor for r in active_batch],
                    )
                    self._in_flight = exec_fut
                    results, timings = await exec_fut
                    self._in_flight = None
                    end = time.perf_counter()
                    server_batch_ms = timings.get(
                        "server_batch_ms", round((end - start) * 1000.0, 3)
                    )
                    gpu_time_ms = timings.get("gpu_ms", server_batch_ms)
                    h2d_ms = timings.get("h2d_ms", 0.0)
                    post_ms = timings.get("postprocess_ms", 0.0)
                else:
                    exec_fut = loop.run_in_executor(
                        self.executor,
                        self.model.infer,
                        [r.tensor for r in active_batch],
                    )
                    self._in_flight = exec_fut
                    infer_out = await exec_fut
                    self._in_flight = None
                    end = time.perf_counter()
                    server_batch_ms = round((end - start) * 1000.0, 3)
                    h2d_ms = 0.0
                    post_ms = 0.0
                    if isinstance(infer_out, tuple) and len(infer_out) == 2:
                        results, gpu_time_ms = infer_out
                    else:
                        results = infer_out
                        gpu_time_ms = server_batch_ms

                self.total += len(active_batch)
                self.batches += 1
                self.batch_hist[len(active_batch)] = self.batch_hist.get(len(active_batch), 0) + 1

                for r, pred in zip(active_batch, results, strict=True):
                    if not r.future.done() and not r.cancelled:
                        queue_ms = round((start - r.enqueued) * 1000.0, 3)
                        server_total_ms = round(r.preprocess_ms + queue_ms + server_batch_ms, 3)
                        r.future.set_result(
                            {
                                **pred,
                                "batch_size": len(active_batch),
                                "preprocess_ms": round(r.preprocess_ms, 3),
                                "queue_ms": queue_ms,
                                "h2d_ms": h2d_ms,
                                "gpu_batch_ms": gpu_time_ms,
                                "postprocess_ms": post_ms,
                                "server_batch_ms": server_batch_ms,
                                "server_total_ms": server_total_ms,
                                "request_id": r.request_id,
                            }
                        )
            except Exception as exc:
                self._in_flight = None
                for r in active_batch:
                    if not r.future.done():
                        r.future.set_exception(exc)
