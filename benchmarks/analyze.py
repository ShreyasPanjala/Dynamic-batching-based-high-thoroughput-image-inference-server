from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_pooled_percentiles(
    values: list[float] | np.ndarray[Any, Any],
) -> dict[str, float | None]:
    """Compute pooled p50/p95/p99 from raw per-request latencies (never averaging percentiles)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"p50": None, "p95": None, "p99": None, "mean": None}
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
    }


def mean_ci95(values: list[float]) -> tuple[float, float]:
    """Return (mean, half_width_95_ci) across trials using t-approximation (z=1.96 for n>=2)."""
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if arr.size < 2:
        return round(mean, 3), 0.0
    se = float(np.std(arr, ddof=1)) / math.sqrt(arr.size)
    # Use t-critical values for small trial counts (2..5)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(int(arr.size), 1.96)
    return round(mean, 3), round(t_crit * se, 3)


def _join_gpu_telemetry(
    gpu_csv: Path | None, t_start: float | None, t_end: float | None
) -> dict[str, float | None]:
    if gpu_csv is None or not gpu_csv.exists():
        return {
            "gpu_util_mean": None,
            "gpu_mem_mb_mean": None,
            "gpu_power_w_mean": None,
            "gpu_temp_c_mean": None,
        }
    gdf = pd.read_csv(gpu_csv)
    if gdf.empty:
        return {
            "gpu_util_mean": None,
            "gpu_mem_mb_mean": None,
            "gpu_power_w_mean": None,
            "gpu_temp_c_mean": None,
        }
    if t_start is not None and t_end is not None and "timestamp" in gdf.columns:
        sub = gdf[(gdf["timestamp"] >= t_start) & (gdf["timestamp"] <= t_end)]
        if not sub.empty:
            gdf = sub

    def _col(name: str) -> float | None:
        if name not in gdf.columns:
            return None
        s = pd.to_numeric(gdf[name], errors="coerce").dropna()
        return round(float(s.mean()), 2) if not s.empty else None

    return {
        "gpu_util_mean": _col("utilization.gpu"),
        "gpu_mem_mb_mean": _col("memory.used"),
        "gpu_power_w_mean": _col("power.draw"),
        "gpu_temp_c_mean": _col("temperature.gpu"),
    }


def analyze_directory(
    results_dir: Path,
    slo_ms: float = 50.0,
    out_prefix: Path | None = None,
) -> pd.DataFrame:
    """Pool raw CSV latencies per condition, compute CIs/goodput, join GPU telemetry, and plot."""
    json_files = sorted(glob.glob(str(results_dir / "**" / "*.json"), recursive=True))
    trial_metas: list[dict[str, Any]] = []
    raw_frames: list[pd.DataFrame] = []

    for jf in json_files:
        p = Path(jf)
        if p.name in ("system_info.json", "summary.json"):
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        if "mode" not in meta or "requests" not in meta:
            continue
        csv_path = p.with_suffix(".csv")
        meta["_csv_path"] = str(csv_path)
        meta["_dir"] = str(p.parent)
        trial_metas.append(meta)

        if csv_path.exists():
            df_raw = pd.read_csv(csv_path)
            df_raw["mode"] = meta.get("mode", "unknown")
            df_raw["model_name"] = meta.get("model_name", "unknown")
            df_raw["workload"] = meta.get("workload", "closed")
            df_raw["load_level"] = meta.get("concurrency") or meta.get("offered_rate_rps") or 0
            df_raw["system"] = meta.get("system", "local")
            raw_frames.append(df_raw)

    if not trial_metas:
        raise SystemExit(f"No benchmark JSON files found under {results_dir}")

    trials_df = pd.DataFrame(trial_metas)
    for col, default in [
        ("system", "local"),
        ("model_name", "resnet18"),
        ("workload", "closed"),
        ("concurrency", None),
        ("offered_rate_rps", None),
    ]:
        if col not in trials_df.columns:
            trials_df[col] = default

    trials_df["load_level"] = (
        trials_df["concurrency"].fillna(trials_df["offered_rate_rps"]).fillna(0)
    )
    raw_all = pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    group_cols = ["system", "model_name", "workload", "mode", "load_level"]

    for keys, grp in trials_df.groupby(group_cols, dropna=False):
        sys_id, model_name, workload, mode, load_lvl = keys
        tput_mean, tput_ci95 = mean_ci95([float(x) for x in grp["throughput_success_rps"].dropna()])
        total_reqs = int(grp["requests"].sum())
        total_ok = int(grp["successes"].sum())
        total_shed = int(grp["shed_503"].sum()) if "shed_503" in grp.columns else 0

        if not raw_all.empty:
            sub = raw_all[
                (raw_all["model_name"] == model_name)
                & (raw_all["workload"] == workload)
                & (raw_all["mode"] == mode)
                & (raw_all["load_level"] == load_lvl)
            ]
            ok_sub = sub[sub["success"] == 1]
            lats = ok_sub["latency_ms"].astype(float).tolist()
            pooled = compute_pooled_percentiles(lats)
            batch_mean = (
                round(float(ok_sub["batch_size"].astype(float).mean()), 2)
                if not ok_sub.empty and "batch_size" in ok_sub.columns
                else None
            )
            eff_slo = (
                float(grp["slo_ms"].dropna().iloc[0])
                if "slo_ms" in grp.columns and not grp["slo_ms"].dropna().empty
                else slo_ms
            )
            under_slo = sum(1 for x in lats if x <= eff_slo)
            slo_viol_rate = round(1.0 - (under_slo / len(lats)), 4) if lats else None
            goodput_mean = round(tput_mean * (under_slo / len(lats)), 3) if lats else 0.0
        else:
            pooled = {"mean": None, "p50": None, "p95": None, "p99": None}
            batch_mean = None
            slo_viol_rate = None
            goodput_mean = tput_mean

        # Join optional GPU log matching this model & policy if present in trial dir
        trial_dir = Path(str(grp["_dir"].iloc[0]))
        gpu_candidates = list(trial_dir.glob(f"*{model_name}_{mode}_gpu.csv")) or list(
            trial_dir.glob(f"*{mode}_gpu.csv")
        )
        gpu_stats = _join_gpu_telemetry(gpu_candidates[0] if gpu_candidates else None, None, None)

        summary_rows.append(
            {
                "system": sys_id,
                "model_name": model_name,
                "workload": workload,
                "mode": mode,
                "load_level": load_lvl,
                "trials": len(grp),
                "requests_total": total_reqs,
                "successes_total": total_ok,
                "shed_rate": round(total_shed / total_reqs, 4) if total_reqs > 0 else 0.0,
                "throughput_mean_rps": tput_mean,
                "throughput_ci95_rps": tput_ci95,
                "goodput_rps": goodput_mean,
                "slo_violation_rate": slo_viol_rate,
                "pooled_mean_ms": pooled["mean"],
                "pooled_p50_ms": pooled["p50"],
                "pooled_p95_ms": pooled["p95"],
                "pooled_p99_ms": pooled["p99"],
                "batch_size_mean": batch_mean,
                **gpu_stats,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["model_name", "workload", "mode", "load_level"]
    )
    target_prefix = out_prefix or (results_dir / "summary")
    target_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(f"{target_prefix}.csv", index=False)

    # Markdown table ready for README
    md_lines = [
        "| Model | Workload | Mode | Load | Throughput (RPS) | Goodput (RPS) | Pooled p50 (ms) | Pooled p95 (ms) | Pooled p99 (ms) | Avg Batch | GPU Util (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        tput_str = f"{r['throughput_mean_rps']:.2f} +/- {r['throughput_ci95_rps']:.2f}"
        gpu_str = f"{r['gpu_util_mean']:.1f}" if pd.notna(r["gpu_util_mean"]) else "N/A"
        md_lines.append(
            f"| {r['model_name']} | {r['workload']} | {r['mode']} | {r['load_level']} | "
            f"{tput_str} | {r['goodput_rps']:.2f} | {r['pooled_p50_ms']} | {r['pooled_p95_ms']} | "
            f"{r['pooled_p99_ms']} | {r['batch_size_mean']} | {gpu_str} |"
        )
    Path(f"{target_prefix}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate figures
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generate_plots(summary_df, raw_all, fig_dir)
    return summary_df


def generate_plots(summary_df: pd.DataFrame, raw_all: pd.DataFrame, fig_dir: Path) -> None:
    """Generate publication-style matplotlib figures from pooled summary and raw traces."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Headline Trade-off Plot: Throughput vs Pooled p95 Latency per policy
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for (model_name, mode), part in summary_df.groupby(["model_name", "mode"]):
        p = part.dropna(subset=["pooled_p95_ms"]).sort_values("throughput_mean_rps")
        if p.empty:
            continue
        ax.plot(
            p["pooled_p95_ms"],
            p["throughput_mean_rps"],
            marker="o",
            linewidth=2,
            label=f"{model_name} | {mode}",
        )
    ax.set_xlabel("Pooled p95 Latency (ms)", fontsize=11)
    ax.set_ylabel("Throughput (Successful req/s)", fontsize=11)
    ax.set_title(
        "Throughput vs. p95 Latency Trade-off by Scheduling Policy", fontsize=12, fontweight="bold"
    )
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "throughput_vs_p95.png", dpi=180)
    plt.close(fig)

    # 2. Goodput vs Offered Load
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for (model_name, mode), part in summary_df.groupby(["model_name", "mode"]):
        p = part.sort_values("load_level")
        ax.plot(
            p["load_level"],
            p["goodput_rps"],
            marker="s",
            linewidth=2,
            label=f"{model_name} | {mode}",
        )
    ax.set_xlabel("Load Level (Concurrency or Offered req/s)", fontsize=11)
    ax.set_ylabel("Goodput Under SLO (req/s)", fontsize=11)
    ax.set_title("Goodput vs. Offered Load", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "goodput_vs_load.png", dpi=180)
    plt.close(fig)

    if not raw_all.empty:
        ok = raw_all[raw_all["success"] == 1].copy()
        if not ok.empty:
            # 3. Latency CDF per mode
            fig, ax = plt.subplots(figsize=(8.5, 5.0))
            for mode, part in ok.groupby("mode"):
                vals = np.sort(part["latency_ms"].astype(float).to_numpy())
                cdf = np.arange(1, len(vals) + 1) / len(vals)
                ax.plot(vals, cdf, linewidth=2, label=str(mode))
            ax.set_xlabel("Client Latency (ms)", fontsize=11)
            ax.set_ylabel("Empirical CDF", fontsize=11)
            ax.set_title("Client Latency CDF by Policy", fontsize=12, fontweight="bold")
            ax.legend(frameon=True)
            fig.tight_layout()
            fig.savefig(fig_dir / "latency_cdf.png", dpi=180)
            plt.close(fig)

            # 4. Batch-size distribution per mode
            if "batch_size" in ok.columns:
                fig, ax = plt.subplots(figsize=(8.5, 5.0))
                modes = sorted(ok["mode"].unique())
                data = [ok[ok["mode"] == m]["batch_size"].astype(float).to_numpy() for m in modes]
                ax.boxplot(data, tick_labels=modes)
                ax.set_ylabel("Observed Batch Size", fontsize=11)
                ax.set_title(
                    "Observed Batch Size Distribution by Policy", fontsize=12, fontweight="bold"
                )
                fig.tight_layout()
                fig.savefig(fig_dir / "batch_size_distribution.png", dpi=180)
                plt.close(fig)

            # 6. Latency breakdown stacked bar (queue, preprocess, h2d, gpu, other)
            stage_cols = [
                c for c in ("queue_wait_ms", "preprocess_ms", "h2d_ms", "gpu_ms") if c in ok.columns
            ]
            if stage_cols:
                fig, ax = plt.subplots(figsize=(8.5, 5.0))
                grouped = ok.groupby("mode")[stage_cols].mean(numeric_only=True)
                bottom = np.zeros(len(grouped))
                x_labels = [str(m) for m in grouped.index]
                for col in stage_cols:
                    vals = grouped[col].fillna(0).to_numpy()
                    ax.bar(x_labels, vals, bottom=bottom, label=col)
                    bottom += vals
                ax.set_ylabel("Mean Stage Time (ms)", fontsize=11)
                ax.set_title(
                    "Mean Server Latency Breakdown by Policy", fontsize=12, fontweight="bold"
                )
                ax.legend(frameon=True)
                fig.tight_layout()
                fig.savefig(fig_dir / "latency_breakdown.png", dpi=180)
                plt.close(fig)

    # 5. GPU Utilization per policy
    gpu_df = summary_df.dropna(subset=["gpu_util_mean"])
    if not gpu_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        means = gpu_df.groupby("mode")["gpu_util_mean"].mean()
        ax.bar([str(m) for m in means.index], means.to_numpy())
        ax.set_ylabel("Mean GPU Utilization (%)", fontsize=11)
        ax.set_title("GPU Compute Utilization by Policy", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "gpu_utilization.png", dpi=180)
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Analyze pooled benchmark traces and GPU logs")
    parser.add_argument(
        "--results-dir", default=str(root / "results"), help="Directory containing trial outputs"
    )
    parser.add_argument(
        "--slo-ms", type=float, default=50.0, help="SLO latency threshold in ms for goodput"
    )
    args = parser.parse_args()

    df = analyze_directory(Path(args.results_dir), slo_ms=args.slo_ms)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
