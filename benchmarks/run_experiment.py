from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import mlflow
import numpy as np
import psutil
import torch
import torchvision

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torchvision.models import (  # noqa: E402
    ResNet18_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
)

from benchmarks.loadgen import (  # noqa: E402
    WorkloadType,
    discover_images,
    generate_mmpp_offsets,
    generate_poisson_offsets,
    run_load,
)


def _weights_name(model_name: str) -> str:
    if model_name == "resnet18":
        return str(ResNet18_Weights.DEFAULT.name)
    if model_name == "resnet50":
        return str(ResNet50_Weights.DEFAULT.name)
    if model_name == "vit_b_16":
        return str(ViT_B_16_Weights.DEFAULT.name)
    return "DEFAULT"


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=5).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True, timeout=5).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", False


def _gpu_info_str() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "none"


def _kill_process_tree(proc: subprocess.Popen[bytes], timeout: float = 10.0) -> None:
    """Terminate a subprocess and all recursive children (e.g., ProcessPoolExecutor workers)."""
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for child in children:
        with contextlib.suppress(psutil.NoSuchProcess):
            child.terminate()
    with contextlib.suppress(psutil.NoSuchProcess):
        parent.terminate()
    _, alive = psutil.wait_procs(children + [parent], timeout=timeout)
    for p in alive:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.kill()
    psutil.wait_procs(alive, timeout=3.0)


def _sample_cpu_loop(stop_event: threading.Event, out: list[float]) -> None:
    psutil.cpu_percent(interval=None)
    while not stop_event.is_set():
        out.append(float(psutil.cpu_percent(interval=0.5)))


def _start_dbserve(
    *,
    mode: str,
    model_name: str,
    precision: str,
    port: int,
    max_batch: int,
    max_wait_ms: float,
    max_queue: int,
    slo_ms: float,
    response_overhead_ms: float,
    preprocess_workers: int,
    enable_admission: bool,
    use_e2e: bool,
    use_adaptive: bool,
    use_online_corr: bool,
    use_edf: bool,
    use_online_curve: bool,
    use_clock_regime: bool,
    use_exploration: bool,
    uncertainty_z: float,
    strict_profile: bool,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["DBSERVE_MODE"] = mode
    env["DBSERVE_MODEL_NAME"] = model_name
    env["DBSERVE_PRECISION"] = precision
    env["DBSERVE_DEVICE"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    env["DBSERVE_MAX_BATCH_SIZE"] = str(max_batch)
    env["DBSERVE_MAX_WAIT_MS"] = str(max_wait_ms)
    env["DBSERVE_MAX_QUEUE_SIZE"] = str(max_queue)
    env["DBSERVE_SLO_MS"] = str(slo_ms)
    env["DBSERVE_RESPONSE_OVERHEAD_MS"] = str(response_overhead_ms)
    env["DBSERVE_PREPROCESS_WORKERS"] = str(preprocess_workers)
    env["DBSERVE_ENABLE_ADMISSION_CONTROL"] = "true" if enable_admission else "false"
    env["DBSERVE_GOODPUT_USE_E2E_ESTIMATE"] = "true" if use_e2e else "false"
    env["DBSERVE_GOODPUT_USE_ADAPTIVE_BATCH"] = "true" if use_adaptive else "false"
    env["DBSERVE_GOODPUT_USE_ONLINE_CORRECTION"] = "true" if use_online_corr else "false"
    env["DBSERVE_GOODPUT_USE_EDF"] = "true" if use_edf else "false"
    env["DBSERVE_GOODPUT_USE_ONLINE_CURVE"] = "true" if use_online_curve else "false"
    env["DBSERVE_GOODPUT_USE_CLOCK_REGIME"] = "true" if use_clock_regime else "false"
    env["DBSERVE_GOODPUT_USE_EXPLORATION"] = "true" if use_exploration else "false"
    env["DBSERVE_GOODPUT_UNCERTAINTY_Z"] = str(uncertainty_z)
    env["DBSERVE_STRICT_PROFILE"] = "true" if strict_profile else "false"
    env["DBSERVE_LOG_LEVEL"] = "WARNING"
    env["DBSERVE_JSON_LOGS"] = "false"

    prof_path = _ROOT / "configs" / "profiles" / f"{model_name}.json"
    if prof_path.exists():
        env["DBSERVE_PROFILE_PATH"] = str(prof_path)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "dbserve.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "warning",
        ],
        env=env,
    )
    url = f"http://127.0.0.1:{port}"
    with httpx.Client(timeout=10, trust_env=False) as client:
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited prematurely (code {proc.returncode})")
            try:
                h = client.get(f"{url}/health")
                if h.status_code == 200 and h.json().get("mode") == mode:
                    return proc
            except httpx.HTTPError:
                time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Server at {url} failed health check")


def _summarize_gpu_csv(
    gpu_csv: Path,
    *,
    t_wall_start: float | None = None,
    t_wall_end: float | None = None,
    active_out_csv: Path | None = None,
) -> dict[str, float | int | None]:
    """Summarize GPU telemetry strictly inside [t_wall_start, t_wall_end] (no warmup/teardown)."""
    if not gpu_csv.exists():
        return {"gpu_raw_samples": 0, "gpu_active_samples": 0}
    import pandas as pd

    df_raw = pd.read_csv(gpu_csv)
    raw_count = int(len(df_raw))
    if df_raw.empty:
        return {"gpu_raw_samples": 0, "gpu_active_samples": 0}

    df = df_raw
    if t_wall_start is not None and t_wall_end is not None and "timestamp" in df_raw.columns:
        df = df_raw[(df_raw["timestamp"] >= t_wall_start) & (df_raw["timestamp"] <= t_wall_end)]

    if active_out_csv is not None:
        df.to_csv(active_out_csv, index=False)

    if df.empty:
        return {"gpu_raw_samples": raw_count, "gpu_active_samples": 0}

    def _agg(col: str, kind: str) -> float | None:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return None
        if kind == "mean":
            return round(float(s.mean()), 2)
        if kind == "max":
            return round(float(s.max()), 2)
        if kind == "min":
            return round(float(s.min()), 2)
        return round(float(s.median()), 1)

    return {
        "gpu_raw_samples": raw_count,
        "gpu_active_samples": int(len(df)),
        "gpu_util_mean_pct": _agg("utilization.gpu", "mean"),
        "gpu_mem_used_mean_mb": _agg("memory.used", "mean"),
        "gpu_mem_used_max_mb": _agg("memory.used", "max"),
        "gpu_temp_mean_c": _agg("temperature.gpu", "mean"),
        "gpu_power_mean_w": _agg("power.draw", "mean"),
        "sm_clock_min_mhz": _agg("clocks.sm", "min"),
        "sm_clock_median_mhz": _agg("clocks.sm", "median"),
        "sm_clock_max_mhz": _agg("clocks.sm", "max"),
    }


def _file_sha256_short(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_matrix(
    *,
    experiment_name: str,
    run_dir: Path,
    model_name: str,
    precision: str,
    policies: list[dict[str, Any]],
    rates: list[float],
    workload: WorkloadType,
    duration_sec: float,
    warmup: int,
    repeats: int,
    slo_ms: float,
    max_batch: int,
    max_wait_ms: float,
    max_queue: int,
    preprocess_workers: int,
    image_dir: Path,
    manifest_path: Path | None,
    max_images: int,
    port: int,
    system_tag: str,
    seed_base: int = 100,
    response_overhead_ms: float = 2.0,
    strict_profile: bool = True,
    cooldown_sec: float = 2.0,
    gpu_interval_sec: float = 0.25,
    balance_order: bool = False,
    resume: bool = False,
    frozen_manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(experiment_name)

    git_sha, git_dirty = _git_info()
    gpu_str = _gpu_info_str()
    manifest_hash = (
        _file_sha256_short(manifest_path) if manifest_path and manifest_path.exists() else "none"
    )
    prof_path = _ROOT / "configs" / "profiles" / f"{model_name}.json"
    prof_sha = _file_sha256_short(prof_path) if prof_path.exists() else "none"
    frozen_sha = (
        _file_sha256_short(frozen_manifest_path)
        if frozen_manifest_path and frozen_manifest_path.exists()
        else "none"
    )
    weights_name = _weights_name(model_name)

    # Record system snapshot alongside this experiment directory.
    sys_snapshot = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_info": gpu_str,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "recorded_at": datetime.now().isoformat(),
    }
    (run_dir / "system_info.json").write_text(json.dumps(sys_snapshot, indent=2), encoding="utf-8")

    pool = discover_images(
        image_dir=image_dir, manifest_path=manifest_path, max_images=max_images, seed=seed_base
    )
    pool_size = len(pool)

    # Pre-generate identical (offsets, img_indices) per (rate, repeat)
    schedules: dict[tuple[float, int], tuple[list[float], list[int]]] = {}
    for rate in rates:
        for rep in range(1, repeats + 1):
            sched_seed = seed_base + int(rate) * 100 + rep
            if workload == "poisson":
                offs = generate_poisson_offsets(rate, duration_sec, seed=sched_seed)
            elif workload == "mmpp":
                offs = generate_mmpp_offsets(
                    low_rate_rps=rate,
                    high_rate_rps=rate * 2.5,
                    mean_low_sec=2.0,
                    mean_high_sec=1.0,
                    duration_sec=duration_sec,
                    seed=sched_seed,
                )
            else:
                offs = []
            rng = np.random.default_rng(sched_seed)
            n_req = len(offs) if offs else max(60, int(rate * duration_sec))
            idxs = [int(i) for i in rng.integers(0, pool_size, size=n_req)]
            schedules[(rate, rep)] = (offs, idxs)

    exp_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_summaries: list[dict[str, Any]] = []

    if balance_order:
        blocks: list[tuple[int, list[dict[str, Any]]]] = [
            (
                rep,
                policies[(rep - 1) % len(policies) :] + policies[: (rep - 1) % len(policies)],
            )
            for rep in range(1, repeats + 1)
        ]
    else:
        blocks = [(0, policies)]

    for block_rep, block_policies in blocks:
        rep_iter = [block_rep] if block_rep > 0 else list(range(1, repeats + 1))
        for p_ord_idx, pspec in enumerate(block_policies):
            label = str(pspec["label"])
            mode = str(pspec["mode"])
            enable_adm = bool(pspec.get("enable_admission_control", True))
            use_e2e = bool(pspec.get("goodput_use_e2e_estimate", True))
            use_adp = bool(pspec.get("goodput_use_adaptive_batch", True))
            use_corr = bool(pspec.get("goodput_use_online_correction", True))
            use_edf = bool(pspec.get("goodput_use_edf", True))
            use_curve = bool(pspec.get("goodput_use_online_curve", False))
            use_regime = bool(pspec.get("goodput_use_clock_regime", False))
            use_explore = bool(pspec.get("goodput_use_exploration", False))
            unc_z = float(pspec.get("goodput_uncertainty_z", 0.0))
            pol_resp_oh = float(pspec.get("response_overhead_ms", response_overhead_ms))

            pending_pairs: list[tuple[float, int]] = []
            for rate in rates:
                for rep in rep_iter:
                    stem = (
                        run_dir / f"{system_tag}_{model_name}_{label}_{workload}_{int(rate)}_r{rep}"
                    )
                    jp = stem.with_name(stem.name + ".json")
                    if resume and jp.exists():
                        existing = json.loads(jp.read_text(encoding="utf-8"))
                        if existing.get("unaccounted_requests", -1) == 0 and not existing.get(
                            "invalid_for_comparison"
                        ):
                            all_summaries.append(existing)
                            print(
                                f"  [RESUME SKIP] {label} rate={rate:5.1f} r={rep}",
                                flush=True,
                            )
                            continue
                    pending_pairs.append((rate, rep))

            if not pending_pairs:
                continue

            # Only enforce strict profile check for policies that load latency curves.
            eff_strict = strict_profile and mode in ("slo_aware", "goodput_aware")
            block_tag = f"rep={block_rep} " if block_rep > 0 else ""
            print(
                f"\n=== {block_tag}Policy={label} (mode={mode}, order={p_ord_idx}) "
                f"model={model_name} ({precision}) ===",
                flush=True,
            )
            srv = _start_dbserve(
                mode=mode,
                model_name=model_name,
                precision=precision,
                port=port,
                max_batch=max_batch,
                max_wait_ms=max_wait_ms,
                max_queue=max_queue,
                slo_ms=slo_ms,
                response_overhead_ms=pol_resp_oh,
                preprocess_workers=preprocess_workers,
                enable_admission=enable_adm,
                use_e2e=use_e2e,
                use_adaptive=use_adp,
                use_online_corr=use_corr,
                use_edf=use_edf,
                use_online_curve=use_curve,
                use_clock_regime=use_regime,
                use_exploration=use_explore,
                uncertainty_z=unc_z,
                strict_profile=eff_strict,
            )
            url = f"http://127.0.0.1:{port}"
            try:
                for rate, rep in pending_pairs:
                    offs, idxs = schedules[(rate, rep)]
                    sched_seed = seed_base + int(rate) * 100 + rep
                    run_uid = f"{system_tag}_{model_name}_{label}_{workload}_{int(rate)}_r{rep}_{exp_stamp}"
                    stem = (
                        run_dir / f"{system_tag}_{model_name}_{label}_{workload}_{int(rate)}_r{rep}"
                    )
                    json_path = stem.with_name(stem.name + ".json")
                    csv_path = stem.with_name(stem.name + ".csv")
                    gpu_raw_csv = stem.with_name(stem.name + "_gpu_raw.csv")
                    gpu_active_csv = stem.with_name(stem.name + "_gpu.csv")

                    gpu_proc = subprocess.Popen(
                        [
                            sys.executable,
                            str(_ROOT / "benchmarks" / "monitor_gpu.py"),
                            "--out",
                            str(gpu_raw_csv),
                            "--interval",
                            str(gpu_interval_sec),
                        ]
                    )
                    cpu_samples: list[float] = []
                    stop_cpu = threading.Event()
                    cpu_thread = threading.Thread(
                        target=_sample_cpu_loop, args=(stop_cpu, cpu_samples), daemon=True
                    )
                    cpu_thread.start()
                    try:
                        summary = run_load(
                            url=url,
                            out_stem=stem,
                            workload=workload,
                            concurrency=int(rate) if workload == "closed" else 16,
                            requests=len(idxs),
                            rate_rps=rate,
                            high_rate_rps=rate * 2.5,
                            duration_sec=duration_sec,
                            warmup=warmup,
                            seed=sched_seed,
                            slo_ms=slo_ms,
                            image_dir=image_dir,
                            manifest_path=manifest_path,
                            max_images=max_images,
                            arrival_offsets=offs if offs else None,
                            image_indices=idxs,
                        )
                    finally:
                        stop_cpu.set()
                        cpu_thread.join(timeout=2)
                        gpu_proc.terminate()
                        gpu_proc.wait(timeout=5)

                    # Slice GPU telemetry STRICTLY to [t_wall_start, t_wall_end] (active window only)
                    gpu_stats = _summarize_gpu_csv(
                        gpu_raw_csv,
                        t_wall_start=summary.get("t_wall_start"),
                        t_wall_end=summary.get("t_wall_end"),
                        active_out_csv=gpu_active_csv,
                    )
                    cpu_mean = round(float(np.mean(cpu_samples)), 2) if cpu_samples else None

                    import pandas as pd

                    df_raw = pd.read_csv(csv_path)
                    ok_raw = df_raw[df_raw["success"] == 1]
                    prep_mean = (
                        round(
                            float(pd.to_numeric(ok_raw["preprocess_ms"], errors="coerce").mean()), 3
                        )
                        if not ok_raw.empty and "preprocess_ms" in ok_raw.columns
                        else None
                    )

                    meta = {
                        **summary,
                        "experiment_run_id": run_uid,
                        "invalid_for_comparison": False,
                        "policy_label": label,
                        "policy_order_index": p_ord_idx,
                        "balanced_order": balance_order,
                        "frozen_manifest_sha16": frozen_sha,
                        "system": system_tag,
                        "git_sha": git_sha,
                        "git_dirty": git_dirty,
                        "gpu_info": gpu_str,
                        "model_weights": weights_name,
                        "precision": precision,
                        "dataset_manifest_sha16": manifest_hash,
                        "profile_path": str(prof_path) if prof_path.exists() else "none",
                        "profile_sha16": prof_sha,
                        "strict_profile": eff_strict,
                        "response_overhead_ms": pol_resp_oh,
                        "max_batch_size": max_batch,
                        "max_wait_ms": max_wait_ms,
                        "max_queue_size": max_queue,
                        "preprocess_workers": preprocess_workers,
                        "enable_admission_control": enable_adm,
                        "goodput_use_e2e_estimate": use_e2e,
                        "goodput_use_adaptive_batch": use_adp,
                        "goodput_use_online_correction": use_corr,
                        "goodput_use_edf": use_edf,
                        "goodput_use_online_curve": use_curve,
                        "goodput_use_clock_regime": use_regime,
                        "goodput_use_exploration": use_explore,
                        "goodput_uncertainty_z": unc_z,
                        "mean_preprocess_ms": prep_mean,
                        "cpu_util_mean_pct": cpu_mean,
                        "repeat": rep,
                        **gpu_stats,
                    }
                    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                    with mlflow.start_run(run_name=run_uid):
                        mlflow.log_params(
                            {
                                "experiment_run_id": run_uid,
                                "system_tag": system_tag,
                                "git_sha": git_sha,
                                "git_dirty": git_dirty,
                                "frozen_manifest_sha16": frozen_sha,
                                "balanced_order": balance_order,
                                "policy_order_index": p_ord_idx,
                                "os": platform.platform(),
                                "python": platform.python_version(),
                                "torch": torch.__version__,
                                "torchvision": torchvision.__version__,
                                "gpu": gpu_str,
                                "model_name": model_name,
                                "model_weights": weights_name,
                                "precision": precision,
                                "dataset": str(image_dir),
                                "dataset_manifest_sha16": manifest_hash,
                                "profile_path": str(prof_path) if prof_path.exists() else "none",
                                "profile_sha16": prof_sha,
                                "strict_profile": eff_strict,
                                "response_overhead_ms": pol_resp_oh,
                                "preprocess_workers": preprocess_workers,
                                "policy_label": label,
                                "mode": mode,
                                "workload": workload,
                                "offered_rate_rps": rate,
                                "slo_ms": slo_ms,
                                "max_batch_size": max_batch,
                                "max_wait_ms": max_wait_ms,
                                "max_queue_size": max_queue,
                                "duration_sec": duration_sec,
                                "warmup": warmup,
                                "seed": sched_seed,
                                "repeat": rep,
                                "enable_admission_control": enable_adm,
                                "goodput_use_e2e_estimate": use_e2e,
                                "goodput_use_adaptive_batch": use_adp,
                                "goodput_use_online_correction": use_corr,
                                "goodput_use_edf": use_edf,
                                "goodput_use_online_curve": use_curve,
                                "goodput_use_clock_regime": use_regime,
                                "goodput_use_exploration": use_explore,
                                "goodput_uncertainty_z": unc_z,
                                "invalid_for_comparison": False,
                            }
                        )
                        metric_keys = [
                            "scheduled_arrival_rps",
                            "actual_arrival_rps",
                            "completion_rate_rps",
                            "planned_requests",
                            "requests",
                            "unsent_requests",
                            "successes",
                            "failures",
                            "shed_503",
                            "timeouts",
                            "other_failures",
                            "unaccounted_requests",
                            "max_client_inflight",
                            "client_saturated_count",
                            "late_arrivals",
                            "late_arrival_rate",
                            "past_window_requests",
                            "past_window_rate",
                            "rejection_rate",
                            "timeout_rate",
                            "arrival_window_sec",
                            "duration_sec",
                            "throughput_success_rps",
                            "in_window_throughput_rps",
                            "goodput_rps",
                            "in_window_goodput_rps",
                            "deadline_compliance_all",
                            "slo_attainment_ok_only",
                            "mean_latency_ms",
                            "p50_latency_ms",
                            "p95_latency_ms",
                            "p99_latency_ms",
                            "p50_pacing_lag_ms",
                            "p95_pacing_lag_ms",
                            "p99_pacing_lag_ms",
                            "max_pacing_lag_ms",
                            "p50_pool_wait_ms",
                            "p95_pool_wait_ms",
                            "max_pool_wait_ms",
                            "p50_arrival_lag_ms",
                            "p95_arrival_lag_ms",
                            "p99_arrival_lag_ms",
                            "max_arrival_lag_ms",
                            "client_server_gap_mean_ms",
                            "client_server_gap_p50_ms",
                            "client_server_gap_p95_ms",
                            "mean_batch_size_observed",
                            "mean_preprocess_ms",
                            "mean_queue_ms",
                            "mean_gpu_ms",
                            "cpu_util_mean_pct",
                            "gpu_raw_samples",
                            "gpu_active_samples",
                            "gpu_util_mean_pct",
                            "gpu_mem_used_mean_mb",
                            "gpu_mem_used_max_mb",
                            "gpu_temp_mean_c",
                            "gpu_power_mean_w",
                            "sm_clock_min_mhz",
                            "sm_clock_median_mhz",
                            "sm_clock_max_mhz",
                        ]
                        mlflow.log_metrics(
                            {k: float(meta[k]) for k in metric_keys if meta.get(k) is not None}
                        )

                    all_summaries.append(meta)
                    (run_dir / "experiment_summaries.json").write_text(
                        json.dumps(all_summaries, indent=2), encoding="utf-8"
                    )
                    print(
                        f"  [{workload} rate={rate:5.1f} r={rep}] "
                        f"arr={meta['actual_arrival_rps']} "
                        f"tput={meta['throughput_success_rps']:6.2f} "
                        f"gp={meta['goodput_rps']:5.2f} "
                        f"dc={meta['deadline_compliance_all']} "
                        f"rej={meta['rejection_rate']} to={meta['timeout_rate']} "
                        f"p95={meta['p95_latency_ms']}ms "
                        f"bs={meta['mean_batch_size_observed']} "
                        f"lag95={meta['p95_arrival_lag_ms']}ms "
                        f"sm={meta.get('sm_clock_median_mhz')}MHz "
                        f"cpu={meta['cpu_util_mean_pct']}%",
                        flush=True,
                    )
                    if int(meta.get("planned_requests", 0)) > 0 and (
                        int(meta.get("other_failures", 0)) / int(meta["planned_requests"]) > 0.5
                    ):
                        meta["invalid_for_comparison"] = True
                        (run_dir / "experiment_summaries.json").write_text(
                            json.dumps(all_summaries, indent=2), encoding="utf-8"
                        )
                        raise RuntimeError(
                            f"Aborting: {label} rate={rate} r={rep} suffered "
                            f"{meta['other_failures']}/{meta['planned_requests']} non-SLO failures "
                            f"(likely server/worker pool crash)."
                        )
                    if cooldown_sec > 0:
                        time.sleep(cooldown_sec)
            finally:
                _kill_process_tree(srv, timeout=10.0)
            if cooldown_sec > 0:
                time.sleep(cooldown_sec)

    (run_dir / "experiment_summaries.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    return all_summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MLflow-tracked controlled experiments for dbserve"
    )
    parser.add_argument(
        "--preset",
        choices=["smoke", "pilot", "compare_v2", "ablation", "full"],
        default="smoke",
    )
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--slo-ms", type=float, default=80.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--system", default="rtx4060_d621_40")
    parser.add_argument("--preprocess-workers", type=int, default=4)
    parser.add_argument("--response-overhead-ms", type=float, default=2.0)
    parser.add_argument("--cooldown-sec", type=float, default=2.0)
    parser.add_argument("--no-strict-profile", action="store_true")
    parser.add_argument("--workload", choices=["poisson", "mmpp", "closed"], default="poisson")
    parser.add_argument("--seed-base", type=int, default=100)
    parser.add_argument("--balance-order", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--frozen-manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        Path(args.out_dir) if args.out_dir else (_ROOT / "results" / f"exp_{args.preset}_{stamp}")
    )
    coco_dir = _ROOT / "data" / "coco" / "val2017"
    coco_manifest = _ROOT / "data" / "manifests" / "coco_val2017.json"

    all_five = [
        {"label": "none", "mode": "none"},
        {"label": "fixed", "mode": "fixed"},
        {"label": "adaptive", "mode": "adaptive"},
        {"label": "slo_aware", "mode": "slo_aware"},
        {"label": "goodput_aware", "mode": "goodput_aware"},
    ]

    if args.preset == "smoke":
        policies = all_five
        rates = [30.0, 60.0]
        duration = args.duration or 5.0
        repeats = args.repeats or 1
        warmup = 10
        max_images = 100
        exp_name = "dbserve-smoke-v2"
    elif args.preset == "pilot":
        policies = all_five
        rates = [10.0, 30.0, 60.0]
        duration = args.duration or 15.0
        repeats = args.repeats or 1
        warmup = 15
        max_images = 200
        exp_name = "dbserve-pilot"
    elif args.preset == "compare_v2":
        # Held-out independent-seed comparison: original goodput_aware (v1) vs v2 vs fixed/adaptive
        policies = [
            {"label": "fixed", "mode": "fixed"},
            {"label": "adaptive", "mode": "adaptive"},
            {
                "label": "goodput_v1",
                "mode": "goodput_aware",
                "response_overhead_ms": 2.0,
                "goodput_use_online_curve": False,
                "goodput_use_clock_regime": False,
                "goodput_use_exploration": False,
                "goodput_uncertainty_z": 0.0,
            },
            {
                "label": "goodput_v2",
                "mode": "goodput_aware",
                "response_overhead_ms": 6.7,
                "goodput_use_online_curve": True,
                "goodput_use_clock_regime": True,
                "goodput_use_exploration": True,
                "goodput_uncertainty_z": 0.5,
            },
        ]
        rates = [30.0, 60.0, 100.0]
        duration = args.duration or 15.0
        repeats = args.repeats or 3
        warmup = 15
        max_images = 300
        exp_name = "dbserve-compare-v2"
    elif args.preset == "ablation":
        policies = [
            {"label": "gp_full", "mode": "goodput_aware"},
            {"label": "gp_no_adm", "mode": "goodput_aware", "enable_admission_control": False},
            {"label": "gp_gpu_only", "mode": "goodput_aware", "goodput_use_e2e_estimate": False},
            {"label": "gp_no_adapt", "mode": "goodput_aware", "goodput_use_adaptive_batch": False},
            {
                "label": "gp_no_corr",
                "mode": "goodput_aware",
                "goodput_use_online_correction": False,
            },
            {"label": "gp_no_edf", "mode": "goodput_aware", "goodput_use_edf": False},
        ]
        rates = [60.0, 100.0]
        duration = args.duration or 8.0
        repeats = args.repeats or 2
        warmup = 15
        max_images = 200
        exp_name = "dbserve-ablation"
    else:
        policies = all_five
        rates = [10.0, 30.0, 60.0, 100.0, 140.0]
        duration = args.duration or 60.0
        repeats = args.repeats or 3
        warmup = 30
        max_images = 500
        exp_name = "dbserve-full-matrix"

    run_matrix(
        experiment_name=exp_name,
        run_dir=run_dir,
        model_name=args.model,
        precision=args.precision,
        policies=policies,
        rates=rates,
        workload=args.workload,
        duration_sec=duration,
        warmup=warmup,
        repeats=repeats,
        slo_ms=args.slo_ms,
        max_batch=32,
        max_wait_ms=20.0,
        max_queue=256,
        preprocess_workers=args.preprocess_workers,
        image_dir=coco_dir,
        manifest_path=coco_manifest,
        max_images=max_images,
        port=args.port,
        system_tag=args.system,
        seed_base=args.seed_base,
        response_overhead_ms=args.response_overhead_ms,
        strict_profile=not args.no_strict_profile,
        cooldown_sec=args.cooldown_sec,
        balance_order=args.balance_order,
        resume=args.resume,
        frozen_manifest_path=Path(args.frozen_manifest) if args.frozen_manifest else None,
    )
    print(f"\nSaved experiment artifacts to {run_dir}")


if __name__ == "__main__":
    main()
