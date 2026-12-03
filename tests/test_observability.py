from __future__ import annotations

import io
import json
import logging

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from dbserve.app import create_app
from dbserve.config import load_settings
from dbserve.logging import JsonFormatter


def test_metrics_endpoint_and_request_id_propagation() -> None:
    cfg = load_settings(
        mode="fixed",
        device="cpu",
        preprocess_workers=0,
        warmup_batches=False,
        enable_gpu_metrics=False,
    )
    app = create_app(cfg)

    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    with TestClient(app) as client:
        pred = client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            headers={"X-Request-ID": "trace-abc-123"},
        )
        assert pred.status_code == 200
        assert pred.headers.get("X-Request-ID") == "trace-abc-123"
        assert pred.json()["request_id"] == "trace-abc-123"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        body = metrics.text
        assert "dbserve_requests_total" in body
        assert "dbserve_request_latency_ms" in body
        assert "dbserve_batch_size" in body
        assert "dbserve_queue_depth" in body


def test_json_log_formatter() -> None:
    fmt = JsonFormatter()
    rec = logging.LogRecord(
        name="dbserve",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    rec.request_id = "req-99"
    rec.batch_size = 4
    parsed = json.loads(fmt.format(rec))
    assert parsed["message"] == "hello"
    assert parsed["request_id"] == "req-99"
    assert parsed["batch_size"] == 4
