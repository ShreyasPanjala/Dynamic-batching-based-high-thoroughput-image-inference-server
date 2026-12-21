from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from benchmarks.analyze import _csv_for_json, _join_gpu_telemetry, analyze_directory
from benchmarks.loadgen import run_load
from fastapi.testclient import TestClient
from PIL import Image

from dbserve.app import create_app
from dbserve.config import load_settings
from dbserve.scheduling.base import QueueState
from dbserve.scheduling.engine import Scheduler
from dbserve.scheduling.goodput_aware import GoodputAwarePolicy


def _tiny_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(120, 80, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_goodput_recovers_from_lockout_via_probe_and_decay() -> None:
    """H2 regression: sustained overload must not permanently lock out GoodputAwarePolicy."""
    p = GoodputAwarePolicy(
        max_batch=16,
        slo_ms=80.0,
        intercept_ms=20.0,
        slope_ms=0.5,
        stage_overhead_ms=3.0,
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
        ewma_alpha=0.5,
        probe_interval_ms=300.0,
        residual_decay_half_life_ms=1000.0,
    )
    t = 100.0
    for _ in range(10):
        p.observe_stages(
            1,
            h2d_ms=5.0,
            gpu_ms=80.0,
            postprocess_ms=2.0,
            server_batch_ms=87.0,
            e2e_ms=[92.0],
            now=t,
        )
        t += 0.05

    pred_during_lockout = p.predict_finish_ms(1)
    assert pred_during_lockout > 65.0  # genuinely elevated, NOT artificially lowered

    # Immediately after last observation, fresh request (age=15ms -> slack=65ms) is shed.
    st = QueueState(
        queue_len=1,
        oldest_age_ms=15.0,
        earliest_deadline_ms=80.0,
        ewma_arrival_rps=10.0,
        request_ages_ms=(15.0,),
        request_deadlines_ms=(80.0,),
    )
    d_shed = p.should_dispatch(st, now=t + 0.05)
    assert d_shed.reason == "goodput_shed_all"
    assert d_shed.shed_indices == (0,)

    # After probe_interval_ms, exactly one controlled probe is admitted (predicted cost intact).
    d_probe = p.should_dispatch(st, now=t + 0.35)
    assert d_probe.reason == "goodput_recovery_probe"
    assert d_probe.dispatch_now is True
    assert d_probe.target_batch_size == 1
    assert p.probe_total == 1

    # Once real measurements return to healthy latency, policy exits lockout naturally.
    for k in range(8):
        p.observe_stages(
            1,
            h2d_ms=1.0,
            gpu_ms=18.0,
            postprocess_ms=1.0,
            server_batch_ms=20.0,
            e2e_ms=[24.0],
            now=t + 0.4 + k * 0.05,
        )
    d_ok = p.should_dispatch(st, now=t + 0.85)
    assert not d_ok.shed_indices

    # Verify prolonged idle decays residual toward 0 cleanly.
    p.observe_stages(
        1,
        h2d_ms=5.0,
        gpu_ms=60.0,
        postprocess_ms=2.0,
        server_batch_ms=67.0,
        e2e_ms=[72.0],
        now=200.0,
    )
    res_before = p.residual_ewma_ms
    p._apply_idle_decay(206.0)
    assert p.residual_ewma_ms < res_before * 0.1


def test_goodput_strict_profile_mismatch_refuses_stale_curves(tmp_path: Path) -> None:
    """H4 regression: incompatible profiles must never be silently applied."""
    pf = tmp_path / "stale.json"
    pf.write_text(
        json.dumps(
            {
                "model_name": "resnet18",
                "precision": "fp32",
                "device": "cpu",
                "driver_version": "500.00",
                "torch_version": "2.0.0",
                "measurements": [
                    {"batch_size": 1, "mean_gpu_ms": 5.0, "mean_server_batch_ms": 6.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    # Non-strict: warns & refuses to load mismatched curves.
    p_warn = GoodputAwarePolicy(
        profile_path=str(pf),
        intercept_ms=12.0,
        slope_ms=0.5,
        stage_overhead_ms=2.0,
        expected_model="resnet50",
        expected_precision="fp16",
        expected_device="cuda:0",
        expected_driver="621.40",
        expected_torch="2.11.0+cu128",
        strict_profile=False,
    )
    assert p_warn.profile_matched is False
    assert len(p_warn.profile_mismatch_reasons) >= 5
    # Must NOT have loaded stale resnet18 6.0ms value!
    assert p_warn.predict_batch_ms(1) == pytest.approx(14.5, abs=0.01)

    with pytest.raises(ValueError, match="Incompatible latency profile"):
        GoodputAwarePolicy(
            profile_path=str(pf),
            expected_model="resnet50",
            strict_profile=True,
        )


def test_goodput_nan_deadline_sanitized() -> None:
    """M1 regression (policy defense-in-depth): NaN/negative deadlines fall back to slo_ms."""
    p = GoodputAwarePolicy(max_batch=8, max_wait_ms=20.0, slo_ms=80.0, intercept_ms=10.0)
    st = QueueState(
        queue_len=1,
        oldest_age_ms=1.0,
        earliest_deadline_ms=float("nan"),
        ewma_arrival_rps=10.0,
        request_ages_ms=(1.0,),
        request_deadlines_ms=(float("nan"),),
    )
    d = p.should_dispatch(st, now=1.0)
    assert d.reason != "goodput_shed_all"
    assert d.wait_timeout_ms <= 20.0


@pytest.mark.parametrize("bad_header", ["nan", "NaN", "inf", "-inf", "-10", "0", "0.5", "abc"])
def test_api_rejects_invalid_deadline_header(bad_header: str) -> None:
    """M1 regression: /predict rejects invalid X-Deadline-Ms with HTTP 400."""
    cfg = load_settings(mode="none", device="cpu", preprocess_workers=0, warmup_batches=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("a.jpg", _tiny_jpeg(), "image/jpeg")},
            headers={"X-Deadline-Ms": bad_header},
        )
        assert resp.status_code == 400


def test_predict_batch_enforces_admission_and_releases_resources() -> None:
    """M2 regression: /predict/batch enforces AdmissionController and never leaks slots."""
    cfg = load_settings(
        mode="none",
        device="cpu",
        preprocess_workers=0,
        max_outstanding_requests=1,
        warmup_batches=False,
    )
    app = create_app(cfg)
    jpg = _tiny_jpeg()
    with TestClient(app) as client:
        # Saturate single admission slot
        assert app.state.admission.try_acquire() is True
        try:
            r_batch = client.post("/predict/batch", files=[("files", ("a.jpg", jpg, "image/jpeg"))])
            assert r_batch.status_code == 503
        finally:
            app.state.admission.release()

        # Valid call succeeds and releases
        r_ok = client.post("/predict/batch", files=[("files", ("a.jpg", jpg, "image/jpeg"))])
        assert r_ok.status_code == 200
        assert app.state.admission.inflight == 0
        assert app.state.admission.preprocess_inflight == 0

        # Invalid image fails 400 and releases
        r_bad = client.post("/predict/batch", files=[("files", ("bad.jpg", b"nope", "image/jpeg"))])
        assert r_bad.status_code == 400
        assert app.state.admission.inflight == 0
        assert app.state.admission.preprocess_inflight == 0


@pytest.mark.asyncio
async def test_goodput_edf_prevents_hol_blocking_and_preserves_mapping() -> None:
    """Mixed-deadline EDF dispatches tighter-slack req1 ahead of req0 with exact mapping."""
    dispatched_order: list[int] = []

    class RecordingModel:
        def infer_timed(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
            dispatched_order.extend(int(t) for t in tensors)
            return (
                [{"class_id": int(t), "label": f"c_{t}"} for t in tensors],
                {"h2d_ms": 0.5, "gpu_ms": 15.0, "postprocess_ms": 0.5, "server_batch_ms": 16.0},
            )

    policy = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=80.0,
        intercept_ms=10.0,
        slope_ms=6.0,
        stage_overhead_ms=1.0,
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
        use_edf=True,
    )
    # predict_finish_ms(1) = 16 + 1 + 2 + 2 = 21ms; predict_finish_ms(2) = 22 + 1 + 2 + 2 = 27ms
    s = Scheduler(RecordingModel(), mode="goodput_aware", policy=policy, slo_ms=80.0)
    await s.start()
    try:
        t0 = asyncio.create_task(s.submit(10, deadline_ms=70.0))
        t1 = asyncio.create_task(s.submit(20, deadline_ms=25.0))
        r0, r1 = await asyncio.gather(t0, t1)
        assert r0["class_id"] == 10
        assert r1["class_id"] == 20
        assert dispatched_order[0] == 20  # tighter deadline went first!
    finally:
        await s.stop()


def test_loadgen_actual_arrival_rps_ignores_drain_time(tmp_path: Path) -> None:
    """H1 regression: actual_arrival_rps uses arrival span, NOT post-window drain duration."""

    class SlowHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = b'{"status":"ok","mode":"slow_stub","model_name":"stub"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                _ = self.rfile.read(length)
            time.sleep(0.35)  # force drain tail beyond arrival window
            body = (
                b'{"class_id":0,"label":"ok","batch_size":1,"preprocess_ms":0.0,'
                b'"queue_ms":0.0,"h2d_ms":0.0,"gpu_batch_ms":350.0,"postprocess_ms":0.0,'
                b'"server_batch_ms":350.0,"server_total_ms":350.0}'
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    img_p = tmp_path / "img.jpg"
    img_p.write_bytes(_tiny_jpeg())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        offsets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # 6 reqs over 0.5s -> 12 req/s true arrival
        summary = run_load(
            url=f"http://127.0.0.1:{port}",
            image_path=img_p,
            out_stem=tmp_path / "out",
            workload="poisson",
            duration_sec=0.5,
            warmup=0,
            slo_ms=100.0,
            arrival_offsets=offsets,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert summary["unaccounted_requests"] == 0
    assert summary["planned_requests"] == 6
    assert summary["past_window_requests"] >= 1
    assert summary["duration_sec"] > 0.75  # includes 0.35s tail drain
    assert summary["arrival_window_sec"] == pytest.approx(0.5, abs=0.05)
    assert summary["actual_arrival_rps"] > 10.0  # NOT diluted by drain (~7 req/s)!
    assert summary["p99_arrival_lag_ms"] is not None
    assert summary["p99_pacing_lag_ms"] is not None


def test_analyze_fixes_dots_ablation_invalid_and_gpu_window(tmp_path: Path) -> None:
    """H3 regression: safe dot-filename mapping, policy_label grouping, invalid filter, active GPU."""
    p_json = tmp_path / "rtx4060_d621.40_resnet50_gp_full_poisson_60_r1.json"
    assert _csv_for_json(p_json).name == "rtx4060_d621.40_resnet50_gp_full_poisson_60_r1.csv"

    for lbl, lat, inv in [
        ("gp_full", 20.0, False),
        ("gp_no_adm", 120.0, False),
        ("bad", 999.0, True),
    ]:
        stem = f"rtx4060_d621.40_resnet50_{lbl}_poisson_60_r1"
        (tmp_path / f"{stem}.json").write_text(
            json.dumps(
                {
                    "system": "rtx4060_d621.40",
                    "mode": "goodput_aware",
                    "policy_label": lbl,
                    "model_name": "resnet50",
                    "workload": "poisson",
                    "offered_rate_rps": 60.0,
                    "requests": 10,
                    "successes": 10,
                    "shed_503": 0,
                    "timeouts": 0,
                    "throughput_success_rps": 50.0,
                    "goodput_rps": 50.0 if lat <= 80.0 else 0.0,
                    "slo_ms": 80.0,
                    "t_wall_start": 100.0,
                    "t_wall_end": 105.0,
                    "invalid_for_comparison": inv,
                }
            ),
            encoding="utf-8",
        )
        pd.DataFrame(
            {"id": range(10), "success": [1] * 10, "latency_ms": [lat] * 10, "batch_size": [2] * 10}
        ).to_csv(tmp_path / f"{stem}.csv", index=False)
        pd.DataFrame(
            {
                "timestamp": [90.0, 101.0, 104.0, 120.0],
                "utilization.gpu": [0, 80, 90, 0],
                "memory.used": [500, 1500, 1500, 500],
                "power.draw": [2.0, 60.0, 70.0, 2.0],
                "temperature.gpu": [35, 55, 56, 35],
                "clocks.sm": [210, 1890, 1890, 210],
            }
        ).to_csv(tmp_path / f"{stem}_gpu.csv", index=False)

    # Confirm active-window slice excludes 90.0 and 120.0 idle rows
    gstat = _join_gpu_telemetry(
        tmp_path / "rtx4060_d621.40_resnet50_gp_full_poisson_60_r1_gpu.csv", 100.0, 105.0
    )
    assert gstat["gpu_active_samples"] == 2
    assert gstat["gpu_util_mean"] == 85.0
    assert gstat["gpu_sm_clock_med"] == 1890.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = analyze_directory(tmp_path, slo_ms=80.0)

    assert any("invalid_for_comparison" in str(w.message) for w in caught)
    assert len(summary) == 2
    assert set(summary["policy_label"]) == {"gp_full", "gp_no_adm"}
    r_full = summary[summary["policy_label"] == "gp_full"].iloc[0]
    r_noadm = summary[summary["policy_label"] == "gp_no_adm"].iloc[0]
    assert r_full["pooled_p50_ms"] == 20.0
    assert r_noadm["pooled_p50_ms"] == 120.0
    assert r_full["gpu_util_mean"] == 85.0


def test_goodput_v2_escapes_stale_low_clock_bs2_trap(tmp_path: Path) -> None:
    """Task 2 regression: v2 learns true bs=2 latency via bounded probe instead of pinning bs=1."""
    pf = tmp_path / "noisy_resnet50.json"
    pf.write_text(
        json.dumps(
            {
                "model_name": "resnet50",
                "precision": "fp16",
                "device": "cuda:0",
                "measurements": [
                    {"batch_size": 1, "mean_gpu_ms": 24.0, "mean_server_batch_ms": 26.0},
                    {"batch_size": 2, "mean_gpu_ms": 28.0, "mean_server_batch_ms": 57.4},
                    {"batch_size": 4, "mean_gpu_ms": 24.0, "mean_server_batch_ms": 49.5},
                ],
            }
        ),
        encoding="utf-8",
    )
    # v1 baseline stays pinned at bs=1 because bs=2 profile is 57.4ms (+ 8.7 = 66.1ms > slack 60ms)
    v1 = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=80.0,
        response_overhead_ms=6.7,
        safety_margin_ms=2.0,
        profile_path=str(pf),
    )
    st = QueueState(
        queue_len=2,
        oldest_age_ms=20.0,
        earliest_deadline_ms=80.0,
        ewma_arrival_rps=60.0,
        request_ages_ms=(20.0, 18.0),
        request_deadlines_ms=(80.0, 80.0),
    )
    d1 = v1.should_dispatch(st, now=10.0)
    assert d1.target_batch_size == 1
    assert d1.reason == "goodput_deadline_shrink"

    # v2 probes bs=2 when slack safely exceeds bs=1 + headroom, then learns true 24.0ms cost!
    clock_val = [720.0]
    v2 = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=80.0,
        response_overhead_ms=6.7,
        safety_margin_ms=2.0,
        profile_path=str(pf),
        use_online_curve=True,
        use_clock_regime=True,
        use_exploration=True,
        uncertainty_z=0.5,
        explore_min_samples=3,
        explore_interval_ms=50.0,
        explore_headroom_ms=6.0,
        clock_mhz_fn=lambda: clock_val[0],
    )
    d_exp = v2.should_dispatch(st, now=10.0)
    assert d_exp.reason == "goodput_explore_batch"
    assert d_exp.target_batch_size == 2
    assert v2.explore_total == 1

    # Feed 3 real completed bs=2 batches at 24.0ms in 'low' clock regime
    for k in range(3):
        v2.observe_stages(
            2,
            h2d_ms=1.0,
            gpu_ms=22.0,
            postprocess_ms=1.0,
            server_batch_ms=24.0,
            e2e_ms=[32.0],
            now=10.05 + k * 0.05,
        )
    # Now v2 naturally accepts both items (selected_indices=(0, 1)) and waits safely for bs=3!
    d_learned = v2.should_dispatch(st, now=10.3)
    assert d_learned.selected_indices == (0, 1)
    assert d_learned.target_batch_size >= 2
    assert d_learned.reason != "goodput_explore_batch"
    assert v2.predict_batch_ms(2, regime="low") < 30.0
    # Boost regime with zero samples falls back gracefully to global learned bs=2 (~24ms)
    assert v2.predict_batch_ms(2, regime="boost") < 30.0


def test_goodput_v2_config_loads() -> None:
    cfg = load_settings(config_path="configs/goodput_aware_v2.yaml")
    assert cfg.mode == "goodput_aware"
    assert cfg.response_overhead_ms == pytest.approx(6.7)
    assert cfg.goodput_use_online_curve is True
    assert cfg.goodput_use_clock_regime is True
    assert cfg.goodput_use_exploration is True
    assert cfg.strict_profile is True


def test_goodput_v2_recovers_from_cold_bs1_lockout() -> None:
    """Regression for bug caught in exp_compare_v2_heldout (v2 bs=1 75ms cold spike lockout)."""
    v2 = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=80.0,
        intercept_ms=22.0,
        slope_ms=0.5,
        stage_overhead_ms=2.0,
        response_overhead_ms=6.7,
        safety_margin_ms=2.0,
        use_online_curve=True,
        use_clock_regime=True,
        use_exploration=True,
        uncertainty_z=0.5,
        probe_interval_ms=300.0,
        residual_decay_half_life_ms=1000.0,
        clock_mhz_fn=lambda: 210.0,
    )
    # Single cold 210MHz warmup batch takes 75ms -> pushes predict_finish_ms(1) > 80ms!
    v2.observe_stages(
        1,
        h2d_ms=3.0,
        gpu_ms=70.0,
        postprocess_ms=2.0,
        server_batch_ms=75.0,
        e2e_ms=[85.0],
        now=10.0,
    )
    assert v2.predict_finish_ms(1, regime="low") > 80.0

    st = QueueState(
        queue_len=1,
        oldest_age_ms=10.0,
        earliest_deadline_ms=80.0,
        ewma_arrival_rps=60.0,
        request_ages_ms=(10.0,),
        request_deadlines_ms=(80.0,),
    )
    d_shed = v2.should_dispatch(st, now=10.05)
    assert d_shed.reason == "goodput_shed_all"

    # Must emit a controlled recovery probe after probe_interval_ms even though residual_ewma_ms==0
    d_probe = v2.should_dispatch(st, now=10.35)
    assert d_probe.reason == "goodput_recovery_probe"
    assert d_probe.target_batch_size == 1
    assert v2.probe_total == 1

    # Once real batches return to healthy 24ms, v2 exits lockout completely.
    for k in range(8):
        v2.observe_stages(
            1,
            h2d_ms=1.0,
            gpu_ms=22.0,
            postprocess_ms=1.0,
            server_batch_ms=24.0,
            e2e_ms=[32.0],
            now=10.4 + k * 0.05,
        )
    d_ok = v2.should_dispatch(st, now=10.85)
    assert d_ok.reason != "goodput_shed_all"
    assert not d_ok.shed_indices
