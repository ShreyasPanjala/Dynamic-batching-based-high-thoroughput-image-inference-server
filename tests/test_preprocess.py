from __future__ import annotations

import io
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from dbserve.app import create_app
from dbserve.config import load_settings
from dbserve.models.runner import ImageModel
from dbserve.preprocess import Preprocessor
from dbserve.scheduling.engine import Scheduler


def _make_jpeg_bytes(size: tuple[int, int] = (256, 256)) -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_preprocessor_thread_and_process_pool() -> None:
    img_bytes = _make_jpeg_bytes((320, 240))

    thread_prep = Preprocessor(workers=0, resize_size=256, crop_size=224)
    t_thread = await thread_prep.preprocess(img_bytes)
    thread_prep.close()
    assert t_thread.shape == (3, 224, 224)
    assert t_thread.dtype == torch.uint8

    proc_prep = Preprocessor(workers=2, resize_size=256, crop_size=224)
    try:
        t_proc = await proc_prep.preprocess(img_bytes)
        assert torch.equal(t_thread, t_proc)
    finally:
        proc_prep.close()


def test_uint8_gpu_norm_parity_with_float32() -> None:
    img_bytes = _make_jpeg_bytes((256, 256))
    model = ImageModel(model_name="resnet18", device="cpu", warmup=False)

    f32_tensor = model.prepare(img_bytes)
    prep = Preprocessor(
        workers=0, resize_size=model.spec.resize_size, crop_size=model.spec.crop_size
    )
    u8_tensor = prep.preprocess_sync(img_bytes)
    prep.close()

    preds_f32, _ = model.infer_timed([f32_tensor])
    preds_u8, timings_u8 = model.infer_timed([u8_tensor])

    assert preds_f32[0]["class_id"] == preds_u8[0]["class_id"]
    assert timings_u8["gpu_ms"] >= 0.0
    assert timings_u8["h2d_ms"] >= 0.0
    assert timings_u8["postprocess_ms"] >= 0.0


def test_predict_batch_and_content_type_validation() -> None:
    cfg = load_settings(
        mode="fixed",
        device="cpu",
        preprocess_workers=0,
        max_batch_size=4,
        warmup_batches=False,
    )
    app = create_app(cfg)
    img_bytes = _make_jpeg_bytes((128, 128))
    with TestClient(app) as client:
        # Invalid content-type
        bad = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
        assert bad.status_code == 400
        assert bad.json()["code"] == "HTTP_400"

        # Valid /predict/batch
        ok = client.post(
            "/predict/batch",
            files=[
                ("files", ("a.jpg", img_bytes, "image/jpeg")),
                ("files", ("b.jpg", img_bytes, "image/jpeg")),
            ],
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["count"] == 2
        assert body["batch_size"] == 2
        assert len(body["results"]) == 2

        # Exceeds max_batch_size=4
        too_many = client.post(
            "/predict/batch",
            files=[("files", (f"{i}.jpg", img_bytes, "image/jpeg")) for i in range(5)],
        )
        assert too_many.status_code == 400


@pytest.mark.asyncio
async def test_scheduler_backpressure_and_timeout() -> None:
    class SlowModel:
        def infer(self, tensors: list[object]) -> tuple[list[dict[str, object]], float]:
            time.sleep(0.08)
            return ([{"class_id": 0, "label": "slow"} for _ in tensors], 80.0)

    s = Scheduler(SlowModel(), mode="none", max_queue=1)
    await s.start()
    try:
        with pytest.raises(TimeoutError):
            await s.submit("t0", timeout_ms=10.0)
        assert s.timeout_total == 1
    finally:
        await s.stop()


def test_top_k_predictions() -> None:
    img_bytes = _make_jpeg_bytes((224, 224))
    model = ImageModel(model_name="resnet18", device="cpu", top_k=3, warmup=False)
    u8 = Preprocessor(workers=0).preprocess_sync(img_bytes)
    preds, _ = model.infer_timed([u8])
    assert len(preds[0]["top_k"]) == 3
    probs = [item["probability"] for item in preds[0]["top_k"]]
    assert probs == sorted(probs, reverse=True)
