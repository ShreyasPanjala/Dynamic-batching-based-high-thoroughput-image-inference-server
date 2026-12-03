from __future__ import annotations

import io
import time
from typing import Any

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


class ImageModel:
    """ResNet-18 Image Classification model for GPU/CPU inference."""

    def __init__(self, device: str | None = None, warmup: bool = True) -> None:
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable. Install CUDA-enabled PyTorch and drivers."
                )

        self.model_name = "resnet18"
        self.precision = "fp32"
        self.weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=self.weights).to(self.device).eval()
        self.transform = self.weights.transforms()
        self.categories: list[str] = list(self.weights.meta["categories"])

        if warmup:
            with torch.inference_mode():
                for _ in range(5):
                    self.model(torch.zeros((8, 3, 224, 224), device=self.device))
            if self.device.type == "cuda":
                torch.cuda.synchronize()

    def prepare(self, content: bytes) -> torch.Tensor:
        """Decode image bytes and apply canonical ResNet transformations on CPU."""
        with Image.open(io.BytesIO(content)) as im:
            tensor: torch.Tensor = self.transform(im.convert("RGB"))
            return tensor

    @torch.inference_mode()
    def infer(self, tensors: list[torch.Tensor]) -> tuple[list[dict[str, Any]], float]:
        """Run batched forward pass on the target device."""
        x = torch.stack(tensors).to(self.device)

        if self.device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            logits = self.model(x)
            end_event.record()
            torch.cuda.synchronize()
            gpu_time_ms = round(float(start_event.elapsed_time(end_event)), 3)
        else:
            t0 = time.perf_counter()
            logits = self.model(x)
            gpu_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        idx: list[int] = logits.argmax(dim=1).cpu().tolist()
        predictions: list[dict[str, Any]] = [
            {"class_id": int(i), "label": self.categories[i]} for i in idx
        ]
        return predictions, gpu_time_ms
