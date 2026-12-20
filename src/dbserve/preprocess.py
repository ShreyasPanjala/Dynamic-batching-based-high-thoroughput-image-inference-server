from __future__ import annotations

import asyncio
import io
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps

DEFAULT_MAX_IMAGE_PIXELS = 40_000_000


class ImageTooLargeError(ValueError):
    """Raised when an image's decoded pixel count exceeds the configured safety limit."""


def decode_resize_uint8(
    content: bytes,
    resize_size: int = 256,
    crop_size: int = 224,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> NDArray[np.uint8]:
    """Decode JPEG/PNG bytes and apply aspect-preserving resize + center crop into CHW uint8 array.

    Designed as a top-level picklable function for ProcessPoolExecutor so CPU-heavy
    image decoding never blocks the asyncio event loop and IPC transfers stay compact (uint8).
    """
    if not content:
        raise ValueError("Empty image payload")

    with Image.open(io.BytesIO(content)) as im:
        w0, h0 = im.size
        if w0 <= 0 or h0 <= 0:
            raise ValueError("Invalid image dimensions")
        if max_pixels > 0 and (w0 * h0) > max_pixels:
            raise ImageTooLargeError(
                f"Image pixel count ({w0 * h0}) exceeds safety limit ({max_pixels})"
            )

        transposed = ImageOps.exif_transpose(im)
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        else:
            rgb = transposed.convert("RGB")

        w, h = rgb.size
        if w <= 0 or h <= 0:
            raise ValueError("Invalid image dimensions")

        # Match torchvision Resize(int) semantics: resize shorter edge to resize_size
        if (w <= h and w != resize_size) or (h < w and h != resize_size):
            if w < h:
                new_w = resize_size
                new_h = max(1, int(round(resize_size * (h / w))))
            else:
                new_h = resize_size
                new_w = max(1, int(round(resize_size * (w / h))))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        rw, rh = rgb.size
        left = max(0, (rw - crop_size) // 2)
        top = max(0, (rh - crop_size) // 2)
        cropped = rgb.crop((left, top, left + crop_size, top + crop_size))
        if cropped.size != (crop_size, crop_size):
            cropped = cropped.resize((crop_size, crop_size), Image.Resampling.BILINEAR)

        arr = np.asarray(cropped, dtype=np.uint8)
        chw: NDArray[np.uint8] = np.ascontiguousarray(arr.transpose(2, 0, 1))
        return chw


class Preprocessor:
    """Manages off-event-loop image preprocessing using a process or thread pool."""

    def __init__(
        self,
        workers: int = 2,
        resize_size: int = 256,
        crop_size: int = 224,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        max_concurrent: int | None = None,
    ) -> None:
        self.workers = workers
        self.resize_size = resize_size
        self.crop_size = crop_size
        self.max_pixels = max_pixels
        eff_conc = max_concurrent if max_concurrent is not None else max(4, (workers or 2) * 8)
        self._max_concurrent = max(1, eff_conc)
        self._semaphore: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self._executor: Executor | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._sem_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
            self._sem_loop = loop
        return self._semaphore

    def _get_executor(self) -> Executor:
        if self._executor is None:
            if self.workers > 0:
                self._executor = ProcessPoolExecutor(max_workers=self.workers)
            else:
                self._executor = ThreadPoolExecutor(max_workers=2)
        return self._executor

    def preprocess_sync(self, content: bytes) -> torch.Tensor:
        """Synchronously decode and return a CHW uint8 tensor."""
        arr = decode_resize_uint8(content, self.resize_size, self.crop_size, self.max_pixels)
        return torch.from_numpy(arr)

    async def preprocess(self, content: bytes) -> torch.Tensor:
        """Asynchronously decode image bytes in the worker pool with bounded concurrency."""
        loop = asyncio.get_running_loop()
        executor = self._get_executor()
        sem = self._get_semaphore()
        async with sem:
            arr = await loop.run_in_executor(
                executor,
                decode_resize_uint8,
                content,
                self.resize_size,
                self.crop_size,
                self.max_pixels,
            )
        return torch.from_numpy(arr)

    async def preprocess_many(self, contents: list[bytes]) -> list[torch.Tensor]:
        """Preprocess a list of raw image payloads concurrently in the worker pool."""
        return list(await asyncio.gather(*(self.preprocess(c) for c in contents)))

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
