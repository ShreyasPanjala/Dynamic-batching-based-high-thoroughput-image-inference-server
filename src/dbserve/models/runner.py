from __future__ import annotations

import contextlib
import io
import time
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from PIL import Image

from dbserve.models.registry import load_torchvision_model


class ImageModel:
    """Optimized PyTorch vision inference runner with pinned H2D staging and CUDA-event timing."""

    def __init__(
        self,
        model_name: str = "resnet18",
        device: str | None = None,
        precision: str = "fp32",
        channels_last: bool = True,
        pinned_memory: bool = True,
        torch_compile: bool = False,
        max_batch_size: int = 16,
        top_k: int = 1,
        warmup: bool = True,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable. Install CUDA-enabled PyTorch and drivers."
                )

        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"Unsupported precision '{precision}'. Expected fp32, fp16, or bf16.")

        self.model_name = model_name
        self.precision = precision if self.device.type == "cuda" else "fp32"
        self.max_batch_size = max(1, max_batch_size)
        self.top_k = max(1, top_k)

        net, transforms, spec, categories = load_torchvision_model(model_name)
        self.spec = spec
        self.transform = transforms
        self.categories = categories
        self.use_channels_last = (
            channels_last and self.device.type == "cuda" and spec.supports_channels_last
        )

        net = net.to(self.device).eval()
        if self.use_channels_last:
            # PyTorch <2.12 stubs omit the memory_format overload on nn.Module.to(),
            # while PyTorch 2.16+ includes it. Use cast so strict mypy passes on both
            # CUDA (2.11) and CPU CI (2.16+) without a version-fragile type: ignore.
            to_with_format = cast(Callable[..., torch.nn.Module], net.to)
            net = to_with_format(memory_format=torch.channels_last)

        if torch_compile:
            try:
                net = torch.compile(net)  # type: ignore[assignment]
            except Exception as exc:
                # Documented Windows caveat: Triton inductor backend is unavailable natively on Windows.
                print(f"Warning: torch.compile skipped ({exc}); using eager mode.")

        self.model = net

        # Normalization tensors kept on device so float conversion + normalization execute on GPU
        mean_t = torch.tensor(spec.mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std_t = torch.tensor(spec.std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._mean = mean_t
        self._std = std_t

        # Pre-allocated pinned CPU staging buffers avoid per-batch torch.stack allocations
        use_pin = pinned_memory and self.device.type == "cuda"
        self._pinned_u8 = torch.empty(
            (self.max_batch_size, 3, spec.crop_size, spec.crop_size),
            dtype=torch.uint8,
            pin_memory=use_pin,
        )
        self._pinned_f32 = torch.empty(
            (self.max_batch_size, 3, spec.crop_size, spec.crop_size),
            dtype=torch.float32,
            pin_memory=use_pin,
        )

        if warmup:
            self._run_warmup()

    def _run_warmup(self) -> None:
        """Warm up cuDNN autotuning across batch sizes up to max_batch_size."""
        crop = self.spec.crop_size
        with torch.inference_mode():
            for bs in range(1, self.max_batch_size + 1):
                dummy = torch.zeros((bs, 3, crop, crop), device=self.device)
                if self.use_channels_last:
                    dummy = dummy.to(memory_format=torch.channels_last)
                with self._autocast_ctx():
                    self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _autocast_ctx(self) -> contextlib.AbstractContextManager[Any]:
        if self.device.type == "cuda" and self.precision in ("fp16", "bf16"):
            dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
            return torch.amp.autocast_mode.autocast(device_type="cuda", dtype=dtype)
        return contextlib.nullcontext()

    def prepare(self, content: bytes) -> torch.Tensor:
        """Decode image bytes and apply canonical transforms returning a normalized float32 tensor."""
        with Image.open(io.BytesIO(content)) as im:
            tensor: torch.Tensor = self.transform(im.convert("RGB"))
            return tensor

    def _stage_to_device(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        """Copy CPU tensors into pre-allocated pinned staging buffer and transfer asynchronously."""
        bs = len(tensors)
        is_uint8 = tensors[0].dtype == torch.uint8

        if bs <= self.max_batch_size:
            buf = self._pinned_u8[:bs] if is_uint8 else self._pinned_f32[:bs]
            for idx, t in enumerate(tensors):
                buf[idx].copy_(t)
        else:
            buf = torch.stack(tensors)

        x = buf.to(self.device, non_blocking=(self.device.type == "cuda"))
        if is_uint8:
            x = x.to(dtype=torch.float32)
            x.div_(255.0)
            x.sub_(self._mean).div_(self._std)

        if self.use_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    @torch.inference_mode()
    def infer_timed(
        self, tensors: list[torch.Tensor]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Run batched inference and return predictions alongside granular stage timings (ms)."""
        t_start = time.perf_counter()

        t_h2d0 = time.perf_counter()
        x = self._stage_to_device(tensors)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

        if self.device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with self._autocast_ctx():
                logits = self.model(x)
            end_event.record()
            torch.cuda.synchronize()
            gpu_ms = float(start_event.elapsed_time(end_event))
        else:
            t_gpu0 = time.perf_counter()
            with self._autocast_ctx():
                logits = self.model(x)
            gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

        t_post0 = time.perf_counter()
        probs = F.softmax(logits.float(), dim=1)
        top_probs, top_indices = probs.topk(self.top_k, dim=1)
        top_probs_list: list[list[float]] = top_probs.cpu().tolist()
        top_idx_list: list[list[int]] = top_indices.cpu().tolist()

        predictions: list[dict[str, Any]] = []
        for idx_row, prob_row in zip(top_idx_list, top_probs_list, strict=True):
            primary_id = int(idx_row[0])
            top_k_items = [
                {
                    "class_id": int(cid),
                    "label": self.categories[int(cid)],
                    "probability": round(float(prob), 4),
                }
                for cid, prob in zip(idx_row, prob_row, strict=True)
            ]
            predictions.append(
                {
                    "class_id": primary_id,
                    "label": self.categories[primary_id],
                    "top_k": top_k_items,
                }
            )
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        server_batch_ms = (time.perf_counter() - t_start) * 1000.0

        timings = {
            "h2d_ms": round(h2d_ms, 3),
            "gpu_ms": round(gpu_ms, 3),
            "postprocess_ms": round(post_ms, 3),
            "server_batch_ms": round(server_batch_ms, 3),
        }
        return predictions, timings

    @torch.inference_mode()
    def infer(self, tensors: list[torch.Tensor]) -> tuple[list[dict[str, Any]], float]:
        """Run batched forward pass and return (predictions, gpu_ms)."""
        predictions, timings = self.infer_timed(tensors)
        return predictions, timings["gpu_ms"]
