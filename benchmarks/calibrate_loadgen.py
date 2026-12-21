from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import psutil

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.loadgen import run_load  # noqa: E402


class _NoOpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        body = b'{"status":"ok","mode":"noop_calibration","model_name":"none"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 0:
            _ = self.rfile.read(length)
        body = (
            b'{"class_id":0,"label":"noop","batch_size":1,"preprocess_ms":0.0,'
            b'"queue_ms":0.0,"h2d_ms":0.0,"gpu_batch_ms":0.0,"postprocess_ms":0.0,'
            b'"server_batch_ms":0.0,"server_total_ms":0.1}'
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_calibration(
    rates: list[float] | None = None,
    duration_sec: float = 5.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run load-generator-only calibration against a loopback no-op HTTP server."""
    rates_list = rates or [10.0, 30.0, 60.0, 100.0]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out_dir or (_ROOT / "results" / f"exp_loadgen_calib_{stamp}")
    dest.mkdir(parents=True, exist_ok=True)
    img = _ROOT / "test_images" / "synthetic.jpg"

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _NoOpHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"

    results: list[dict[str, Any]] = []
    try:
        for rate in rates_list:
            cpu_samples: list[float] = []
            stop = threading.Event()

            def _cpu(stop_ev: threading.Event = stop, out: list[float] = cpu_samples) -> None:
                psutil.cpu_percent(interval=None)
                while not stop_ev.is_set():
                    out.append(float(psutil.cpu_percent(interval=0.25)))

            ct = threading.Thread(target=_cpu, daemon=True)
            ct.start()
            try:
                summary = run_load(
                    url=url,
                    image_path=img,
                    out_stem=dest / f"calib_poisson_{int(rate)}",
                    workload="poisson",
                    rate_rps=rate,
                    duration_sec=duration_sec,
                    warmup=10,
                    seed=42 + int(rate),
                    slo_ms=50.0,
                )
            finally:
                stop.set()
                ct.join(timeout=2)
            summary["cpu_util_mean_pct"] = (
                round(float(np.mean(cpu_samples)), 2) if cpu_samples else None
            )
            results.append(summary)
            print(
                f"  rate={rate:5.1f} | arr={summary['actual_arrival_rps']:6.2f} "
                f"(sched={summary['scheduled_arrival_rps']:6.2f}) | "
                f"lag p50={summary['p50_arrival_lag_ms']} p95={summary['p95_arrival_lag_ms']} "
                f"p99={summary['p99_arrival_lag_ms']} max={summary['max_arrival_lag_ms']} ms | "
                f"unacct={summary['unaccounted_requests']} | cpu={summary['cpu_util_mean_pct']}%"
            )
    finally:
        srv.shutdown()
        srv.server_close()

    report = {"calibrated_at": datetime.now().isoformat(), "results": results}
    (dest / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Load-generator-only pacing calibration")
    parser.add_argument("--rates", nargs="+", type=float, default=[10.0, 30.0, 60.0, 100.0])
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    run_calibration(
        rates=args.rates,
        duration_sec=args.duration,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )


if __name__ == "__main__":
    main()
