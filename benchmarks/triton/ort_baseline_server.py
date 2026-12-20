from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from dbserve.models.registry import MODEL_SPECS, load_imagenet_classes
from dbserve.preprocess import ImageTooLargeError, Preprocessor
from dbserve.scheduling.engine import Scheduler


class ONNXRuntimeBackend:
    """Fallback ONNX Runtime (CUDA/CPU) dynamic-batching baseline backend."""

    def __init__(self, model_name: str, onnx_path: Path) -> None:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
        import onnxruntime as ort

        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path}. Run benchmarks/triton/export_onnx.py first."
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.active_providers = self.session.get_providers()
        self.device = "cuda:0" if "CUDAExecutionProvider" in self.active_providers else "cpu"
        self.model_name = model_name
        self.precision = "fp32"
        self.spec = MODEL_SPECS[model_name]
        self.categories = load_imagenet_classes()
        self.input_name = self.session.get_inputs()[0].name
        self._mean = np.array(self.spec.mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array(self.spec.std, dtype=np.float32).reshape(1, 3, 1, 1)

        # Warm-up
        dummy = np.zeros((1, 3, self.spec.crop_size, self.spec.crop_size), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def infer_timed(
        self, tensors: list[torch.Tensor]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        t0 = time.perf_counter()
        arr = np.stack([t.numpy() for t in tensors], axis=0).astype(np.float32) / 255.0
        arr = (arr - self._mean) / self._std
        t_inf0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: arr})[0]
        gpu_ms = (time.perf_counter() - t_inf0) * 1000.0
        idx = np.argmax(logits, axis=1).tolist()
        preds = [{"class_id": int(i), "label": self.categories[int(i)]} for i in idx]
        total_ms = (time.perf_counter() - t0) * 1000.0
        return preds, {
            "h2d_ms": 0.0,
            "gpu_ms": round(gpu_ms, 3),
            "postprocess_ms": 0.0,
            "server_batch_ms": round(total_ms, 3),
        }


def create_ort_app() -> FastAPI:
    model_name = os.getenv("ORT_MODEL_NAME", "resnet50")
    max_batch = int(os.getenv("MAX_BATCH_SIZE", "16"))
    max_wait_ms = float(os.getenv("MAX_WAIT_MS", "20.0"))
    onnx_path = Path(
        os.getenv(
            "ORT_ONNX_PATH",
            str(
                Path(__file__).resolve().parent
                / "model_repository"
                / model_name
                / "1"
                / "model.onnx"
            ),
        )
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        backend = ONNXRuntimeBackend(model_name, onnx_path)
        prep = Preprocessor(
            workers=0,
            resize_size=backend.spec.resize_size,
            crop_size=backend.spec.crop_size,
        )
        sched = Scheduler(
            model=backend,
            mode="fixed",
            fixed_size=max_batch,
            max_batch=max_batch,
            max_wait_ms=max_wait_ms,
        )
        app.state.backend = backend
        app.state.prep = prep
        app.state.sched = sched
        await sched.start()
        try:
            yield
        finally:
            await sched.stop()
            prep.close()

    app = FastAPI(title="ONNX Runtime Baseline Server", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        b: ONNXRuntimeBackend = app.state.backend
        return {
            "status": "ok",
            "mode": "ort_fixed",
            "model_name": b.model_name,
            "device": b.device,
            "providers": b.active_providers,
        }

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        max_bytes = int(os.getenv("MAX_CONTENT_LENGTH_MB", "10")) * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail="Image too large")
        try:
            tensor = await app.state.prep.preprocess(content)
        except (ImageTooLargeError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image") from exc
        return await app.state.sched.submit(tensor)

    return app


app = create_ort_app()
