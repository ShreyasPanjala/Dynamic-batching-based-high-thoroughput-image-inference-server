from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from dbserve.models.runner import ImageModel
from dbserve.preprocess import Preprocessor


def _make_sample(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_sequential_vs_batched_parity_cpu() -> None:
    """Sequential (batch=1) and batched predictions must agree on CPU."""
    model = ImageModel(model_name="resnet18", device="cpu", max_batch_size=4, top_k=5, warmup=False)
    prep = Preprocessor(
        workers=0, resize_size=model.spec.resize_size, crop_size=model.spec.crop_size
    )
    tensors = [prep.preprocess_sync(_make_sample(s)) for s in (10, 20, 30, 40)]
    prep.close()

    seq_ids = [model.infer_timed([t])[0][0]["class_id"] for t in tensors]
    batched_preds, _ = model.infer_timed(tensors)
    batched_ids = [p["class_id"] for p in batched_preds]
    assert seq_ids == batched_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_fp32_vs_fp16_parity_cuda() -> None:
    """Verify FP32 vs FP16 agreement on CUDA GPU when available."""
    m32 = ImageModel(
        model_name="resnet18", device="cuda:0", precision="fp32", max_batch_size=4, top_k=5
    )
    m16 = ImageModel(
        model_name="resnet18", device="cuda:0", precision="fp16", max_batch_size=4, top_k=5
    )
    prep = Preprocessor(workers=0, resize_size=m32.spec.resize_size, crop_size=m32.spec.crop_size)
    tensors = [prep.preprocess_sync(_make_sample(s)) for s in (1, 2, 3, 4)]
    prep.close()

    p32, _ = m32.infer_timed(tensors)
    p16, _ = m16.infer_timed(tensors)
    agree = sum(1 for a, b in zip(p32, p16, strict=True) if a["class_id"] == b["class_id"])
    assert agree >= 3
