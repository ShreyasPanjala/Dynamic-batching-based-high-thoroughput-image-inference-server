from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito colorblind-safe palette
POLICY_COLORS = {
    "none": "#7f7f7f",
    "fixed": "#0072B2",
    "adaptive": "#E69F00",
    "slo_aware": "#CC79A7",
    "goodput_aware": "#009E73",
    "goodput_v1": "#009E73",
    "goodput_v2": "#D55E00",
    "gp_full": "#009E73",
    "gp_no_adm": "#D55E00",
    "gp_gpu_only": "#CC79A7",
    "gp_no_adapt": "#E69F00",
    "gp_no_corr": "#56B4E9",
}


def _ci95_half(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    se = float(np.std(vals, ddof=1)) / math.sqrt(len(vals))
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(vals), 1.96)
    return t_crit * se


def generate_experiment_figures(
    run_dir: Path,
    out_dir: Path | None = None,
    *,
    accuracy_json: Path | None = None,
    ort_json: Path | None = None,
) -> list[Path]:
    """Generate evidence-based publication figures strictly from recorded run artifacts."""
    summaries_path = run_dir / "experiment_summaries.json"
    if not summaries_path.exists():
        raise FileNotFoundError(f"Missing {summaries_path}")
    items: list[dict[str, Any]] = json.loads(summaries_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(items)
    if df.empty:
        raise ValueError("experiment_summaries.json is empty")

    # Never mix distinct hardware systems in one plot
    if "system" in df.columns and df["system"].nunique() > 1:
        raise ValueError(
            f"Refusing to plot mixed hardware systems together: {sorted(df['system'].unique())}"
        )

    fig_dir = out_dir or (run_dir / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    label_col = "policy_label" if "policy_label" in df.columns else "mode"
    created: list[Path] = []
    n_reps = int(df.groupby([label_col, "offered_rate_rps"]).size().min())
    subtitle_note = (
        f"({df['model_name'].iloc[0]} {df['precision'].iloc[0]}, COCO val2017, "
        f"SLO={df['slo_ms'].iloc[0]} ms, n={n_reps} rep{'s' if n_reps != 1 else ''}/pt)"
    )

    def _line_plot(
        metric: str,
        ylabel: str,
        title: str,
        fname: str,
        *,
        ylim: tuple[float, float] | None = None,
    ) -> None:
        if metric not in df.columns:
            return
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        for pol, grp in df.groupby(label_col):
            color = POLICY_COLORS.get(str(pol), "#333333")
            xs, ys, errs = [], [], []
            for rate, rgrp in grp.groupby("offered_rate_rps"):
                vals = pd.to_numeric(rgrp[metric], errors="coerce").dropna().tolist()
                if not vals:
                    continue
                xs.append(float(rate))
                ys.append(float(np.mean(vals)))
                errs.append(_ci95_half(vals))
            if not xs:
                continue
            if any(e > 0 for e in errs):
                ax.errorbar(
                    xs,
                    ys,
                    yerr=errs,
                    marker="o",
                    linewidth=2,
                    capsize=3,
                    color=color,
                    label=str(pol),
                )
            else:
                ax.plot(xs, ys, marker="o", linewidth=2, color=color, label=str(pol))
        ax.set_xlabel("Offered Arrival Rate (req/s)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\n{subtitle_note}", fontsize=11, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        dest = fig_dir / fname
        fig.savefig(dest, dpi=180)
        plt.close(fig)
        created.append(dest)

    _line_plot(
        "throughput_success_rps",
        "Successful Throughput (req/s)",
        "Throughput vs Offered Load",
        "throughput_vs_load.png",
    )
    _line_plot(
        "goodput_rps",
        "Goodput Within SLO (req/s)",
        "Goodput vs Offered Load",
        "goodput_vs_load.png",
    )
    _line_plot(
        "p95_latency_ms",
        "p95 Client Latency (ms, OK requests)",
        "p95 Latency vs Offered Load",
        "p95_latency_vs_load.png",
    )
    _line_plot(
        "p99_latency_ms",
        "p99 Client Latency (ms, OK requests)",
        "p99 Latency vs Offered Load",
        "p99_latency_vs_load.png",
    )
    _line_plot(
        "gpu_power_mean_w",
        "Mean Active GPU Power (W)",
        "Active-Window GPU Power vs Offered Load",
        "gpu_power_vs_load.png",
    )
    _line_plot(
        "sm_clock_median_mhz",
        "Median Active SM Clock (MHz)",
        "Active-Window GPU SM Clock vs Offered Load",
        "gpu_clock_vs_load.png",
    )
    _line_plot(
        "deadline_compliance_all",
        "Deadline Compliance (All Offered Requests)",
        "End-to-End Deadline Compliance",
        "deadline_compliance.png",
        ylim=(0.0, 1.05),
    )
    _line_plot(
        "rejection_rate",
        "Rejection Rate (HTTP 503 / Offered)",
        "Rejection Rate vs Offered Load",
        "rejection_rate.png",
        ylim=(0.0, 1.05),
    )
    _line_plot(
        "timeout_rate",
        "Timeout Rate (504/Timeout / Offered)",
        "Timeout Rate vs Offered Load",
        "timeout_rate.png",
        ylim=(0.0, 1.05),
    )
    _line_plot(
        "gpu_util_mean_pct",
        "Mean GPU Utilization (%)",
        "GPU Utilization vs Offered Load",
        "gpu_utilization.png",
        ylim=(0.0, 105.0),
    )

    # Batch-size distribution & stage breakdown from raw CSVs (STRATIFIED by offered rate!)
    csv_frames: list[pd.DataFrame] = []
    for item in items:
        pol = str(item.get(label_col, "unknown"))
        rate = int(item.get("offered_rate_rps") or 0)
        rep = int(item.get("repeat") or 1)
        sys_tag = str(item.get("system", ""))
        mname = str(item.get("model_name", ""))
        wl = str(item.get("workload", "poisson"))
        cand = run_dir / f"{sys_tag}_{mname}_{pol}_{wl}_{rate}_r{rep}.csv"
        if cand.exists():
            sub = pd.read_csv(cand)
            sub["policy_label"] = pol
            sub["offered_rate_rps"] = rate
            csv_frames.append(sub)
    if csv_frames:
        raw = pd.concat(csv_frames, ignore_index=True)
        ok = raw[raw["success"] == 1].copy()
        if not ok.empty:
            rates_sorted = sorted(int(r) for r in ok["offered_rate_rps"].unique())
            n_panels = max(1, len(rates_sorted))
            fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.6), sharey=True)
            ax_list = list(axes) if hasattr(axes, "__iter__") else [axes]
            for ax, r_val in zip(ax_list, rates_sorted, strict=True):
                r_ok = ok[ok["offered_rate_rps"] == r_val]
                pols = sorted(r_ok["policy_label"].unique())
                data = [
                    pd.to_numeric(r_ok[r_ok["policy_label"] == p]["batch_size"], errors="coerce")
                    .dropna()
                    .to_numpy()
                    for p in pols
                ]
                ax.boxplot(data, tick_labels=pols)
                ax.tick_params(axis="x", rotation=20)
                ax.set_title(f"Rate = {r_val} req/s", fontsize=10, fontweight="bold")
                if ax is ax_list[0]:
                    ax.set_ylabel("Observed Batch Size")
            fig.suptitle(
                f"Batch Size Distribution by Policy (Stratified by Load)\n{subtitle_note}",
                fontsize=11,
                fontweight="bold",
            )
            fig.tight_layout()
            dest = fig_dir / "batch_size_distribution.png"
            fig.savefig(dest, dpi=180)
            plt.close(fig)
            created.append(dest)

            stage_cols = [
                c
                for c in ("preprocess_ms", "queue_wait_ms", "h2d_ms", "gpu_ms", "postprocess_ms")
                if c in ok.columns
            ]
            if stage_cols:
                fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.6), sharey=False)
                ax_list = list(axes) if hasattr(axes, "__iter__") else [axes]
                stage_colors = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73", "#7f7f7f"]
                for ax, r_val in zip(ax_list, rates_sorted, strict=True):
                    r_ok = ok[ok["offered_rate_rps"] == r_val]
                    grp = r_ok.groupby("policy_label")[stage_cols].mean(numeric_only=True)
                    bottom = np.zeros(len(grp))
                    for idx, col in enumerate(stage_cols):
                        vals = grp[col].fillna(0).to_numpy()
                        ax.bar(
                            list(grp.index),
                            vals,
                            bottom=bottom,
                            label=col,
                            color=stage_colors[idx % len(stage_colors)],
                        )
                        bottom += vals
                    ax.tick_params(axis="x", rotation=20)
                    ax.set_title(f"Rate = {r_val} req/s (OK reqs)", fontsize=10, fontweight="bold")
                    if ax is ax_list[0]:
                        ax.set_ylabel("Mean Stage Time (ms)")
                    ax.legend(frameon=True, fontsize=8)
                fig.suptitle(
                    f"Mean Server Latency Breakdown (Stratified by Load)\n{subtitle_note}",
                    fontsize=11,
                    fontweight="bold",
                )
                fig.tight_layout()
                dest = fig_dir / "latency_breakdown.png"
                fig.savefig(dest, dpi=180)
                plt.close(fig)
                created.append(dest)

    if ort_json and ort_json.exists():
        ort_data = json.loads(ort_json.read_text(encoding="utf-8"))
        rows = ort_data.get("results", [])
        if rows:
            odf = pd.DataFrame(rows)
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
            for backend, bgrp in odf.groupby("backend"):
                bgrp = bgrp.sort_values("batch_size")
                axes[0].plot(
                    bgrp["batch_size"],
                    bgrp["mean_compute_ms"],
                    marker="o",
                    linewidth=2,
                    label=str(backend),
                )
                axes[1].plot(
                    bgrp["batch_size"],
                    bgrp["mean_full_batch_ms"],
                    marker="s",
                    linewidth=2,
                    label=str(backend),
                )
            axes[0].set_title("Matched Compute-Only Latency (ms)")
            axes[0].set_xlabel("Batch Size")
            axes[0].set_ylabel("Mean Latency (ms)")
            axes[0].legend(fontsize=8)
            axes[1].set_title("Matched Full Batch Execution (ms)")
            axes[1].set_xlabel("Batch Size")
            axes[1].set_ylabel("Mean Latency (ms)")
            axes[1].legend(fontsize=8)
            fig.suptitle(
                f"PyTorch vs ONNX Runtime CUDA Parity ({ort_data.get('model_name')}, "
                f"{ort_data.get('precision')})",
                fontsize=11,
                fontweight="bold",
            )
            fig.tight_layout()
            dest = fig_dir / "runtime_parity_ort_vs_pytorch.png"
            fig.savefig(dest, dpi=180)
            plt.close(fig)
            created.append(dest)

    if accuracy_json and accuracy_json.exists():
        acc = json.loads(accuracy_json.read_text(encoding="utf-8"))
        labels = ["FP32 Top-1", "FP16 Top-1", "FP32 Top-5"]
        vals = [acc.get("fp32_top1"), acc.get("fp16_top1"), acc.get("fp32_top5")]
        plot_pairs = [(lbl, v) for lbl, v in zip(labels, vals, strict=True) if v is not None]
        if plot_pairs:
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            ax.bar(
                [p[0] for p in plot_pairs],
                [p[1] for p in plot_pairs],
                color=["#0072B2", "#009E73", "#56B4E9"][: len(plot_pairs)],
            )
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Accuracy")
            ax.set_title(
                f"ImageNet-V2 Accuracy ({acc.get('model_name')}, n={acc.get('samples')})",
                fontsize=11,
                fontweight="bold",
            )
            for idx, (_, v) in enumerate(plot_pairs):
                ax.text(idx, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
            fig.tight_layout()
            dest = fig_dir / "model_accuracy.png"
            fig.savefig(dest, dpi=180)
            plt.close(fig)
            created.append(dest)

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from real experiment results")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--accuracy-json", default=None)
    parser.add_argument("--ort-json", default=None)
    args = parser.parse_args()

    out = generate_experiment_figures(
        Path(args.run_dir),
        Path(args.out_dir) if args.out_dir else None,
        accuracy_json=Path(args.accuracy_json) if args.accuracy_json else None,
        ort_json=Path(args.ort_json) if args.ort_json else None,
    )
    print(f"Generated {len(out)} figures:")
    for p in out:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
