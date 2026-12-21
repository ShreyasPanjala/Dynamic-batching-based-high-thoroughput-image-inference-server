from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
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


def _csv_for_json(json_path: Path) -> Path:
    """Safely map '<stem>.json' to '<stem>.csv' even when <stem> contains dots."""
    if json_path.name.endswith(".json"):
        return json_path.with_name(json_path.name[:-5] + ".csv")
    return json_path.with_name(json_path.name + ".csv")


def _gpu_csv_for_trial(meta: dict[str, Any], json_path: Path) -> Path | None:
    """Find the GPU telemetry CSV matching a specific trial, falling back to policy-level log."""
    exact_gpu = json_path.with_name(json_path.name[:-5] + "_gpu.csv")
    if exact_gpu.exists():
        return exact_gpu
    trial_dir = json_path.parent
    model_name = meta.get("model_name", "")
    pol = meta.get("policy_label") or meta.get("mode", "")
    mode = meta.get("mode", "")
    for pat in (
        f"*{model_name}_{pol}_gpu.csv",
        f"*{model_name}_{mode}_gpu.csv",
        f"*{mode}_gpu.csv",
    ):
        matches = sorted(trial_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def _join_gpu_telemetry(
    gpu_csv: Path | None, t_start: float | None, t_end: float | None
) -> dict[str, float | int | None]:
    empty: dict[str, float | int | None] = {
        "gpu_util_mean": None,
        "gpu_mem_mb_mean": None,
        "gpu_power_w_mean": None,
        "gpu_temp_c_mean": None,
        "gpu_sm_clock_med": None,
        "gpu_active_samples": 0,
    }
    if gpu_csv is None or not gpu_csv.exists():
        return empty
    gdf = pd.read_csv(gpu_csv)
    if gdf.empty:
        return empty
    if t_start is not None and t_end is not None and "timestamp" in gdf.columns:
        sub = gdf[(gdf["timestamp"] >= t_start) & (gdf["timestamp"] <= t_end)]
        if sub.empty:
            # Do not leak warmup/idle rows if active-window bounds matched nothing.
            return empty
        gdf = sub

    def _col(name: str) -> float | None:
        if name not in gdf.columns:
            return None
        s = pd.to_numeric(gdf[name], errors="coerce").dropna()
        return round(float(s.mean()), 2) if not s.empty else None

    def _med(name: str) -> float | None:
        if name not in gdf.columns:
            return None
        s = pd.to_numeric(gdf[name], errors="coerce").dropna()
        return round(float(s.median()), 1) if not s.empty else None

    return {
        "gpu_util_mean": _col("utilization.gpu"),
        "gpu_mem_mb_mean": _col("memory.used"),
        "gpu_power_w_mean": _col("power.draw"),
        "gpu_temp_c_mean": _col("temperature.gpu"),
        "gpu_sm_clock_med": _med("clocks.sm"),
        "gpu_active_samples": int(len(gdf)),
    }


def analyze_directory(
    results_dir: Path,
    slo_ms: float = 50.0,
    out_prefix: Path | None = None,
    *,
    include_invalid: bool = False,
) -> pd.DataFrame:
    """Pool raw CSV latencies per condition, compute CIs/goodput, join GPU telemetry, and plot."""
    json_files = sorted(glob.glob(str(results_dir / "**" / "*.json"), recursive=True))
    trial_metas: list[dict[str, Any]] = []
    raw_frames: list[pd.DataFrame] = []
    skipped_invalid = 0

    for jf in json_files:
        p = Path(jf)
        if p.name in ("system_info.json", "summary.json", "experiment_summaries.json"):
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or "mode" not in meta or "requests" not in meta:
            continue
        if meta.get("invalid_for_comparison") and not include_invalid:
            skipped_invalid += 1
            continue
        csv_path = _csv_for_json(p)
        pol_label = str(meta.get("policy_label") or meta.get("mode", "unknown"))
        sys_id = str(meta.get("system", "local"))
        workload = str(meta.get("workload", "closed"))
        model_name = str(meta.get("model_name", "unknown"))
        load_lvl = meta.get("concurrency")
        if load_lvl is None:
            load_lvl = meta.get("offered_rate_rps")
        if load_lvl is None:
            load_lvl = 0
        load_lvl_f = float(load_lvl)

        meta["_json_path"] = str(p)
        meta["_csv_path"] = str(csv_path)
        meta["_dir"] = str(p.parent)
        meta["policy_label"] = pol_label
        meta["system"] = sys_id
        meta["workload"] = workload
        meta["model_name"] = model_name
        meta["load_level"] = load_lvl_f
        trial_metas.append(meta)

        if csv_path.exists():
            df_raw = pd.read_csv(csv_path)
            df_raw["mode"] = str(meta.get("mode", "unknown"))
            df_raw["policy_label"] = pol_label
            df_raw["model_name"] = model_name
            df_raw["workload"] = workload
            df_raw["load_level"] = load_lvl_f
            df_raw["system"] = sys_id
            raw_frames.append(df_raw)

    if skipped_invalid:
        import warnings

        warnings.warn(
            f"Excluded {skipped_invalid} trial(s) flagged invalid_for_comparison=True.",
            UserWarning,
            stacklevel=2,
        )

    if not trial_metas:
        raise SystemExit(f"No valid benchmark JSON files found under {results_dir}")

    trials_df = pd.DataFrame(trial_metas)
    raw_all = pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()

    if trials_df["system"].nunique() > 1:
        import warnings

        sys_list = sorted(str(s) for s in trials_df["system"].unique())
        warnings.warn(
            f"Multiple hardware systems detected in {results_dir}: {sys_list}. "
            "Results will remain strictly stratified by 'system' and never pooled across machines.",
            UserWarning,
            stacklevel=2,
        )

    summary_rows: list[dict[str, Any]] = []
    group_cols = ["system", "model_name", "workload", "policy_label", "load_level"]

    for keys, grp in trials_df.groupby(group_cols, dropna=False):
        sys_id, model_name, workload, pol_label, load_lvl = keys
        mode_val = str(grp["mode"].iloc[0])
        tput_vals = [
            float(x) for x in pd.to_numeric(grp["throughput_success_rps"], errors="coerce").dropna()
        ]
        tput_mean, tput_ci95 = mean_ci95(tput_vals)

        total_reqs = int(grp["requests"].sum())
        total_ok = int(grp["successes"].sum())
        total_fail = int(total_reqs - total_ok)
        total_shed = int(grp["shed_503"].sum()) if "shed_503" in grp.columns else 0
        total_timeout = int(grp["timeouts"].sum()) if "timeouts" in grp.columns else 0

        if not raw_all.empty:
            sub = raw_all[
                (raw_all["system"] == sys_id)
                & (raw_all["model_name"] == model_name)
                & (raw_all["workload"] == workload)
                & (raw_all["policy_label"] == pol_label)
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
            deadline_compliance_all = round(under_slo / total_reqs, 4) if total_reqs > 0 else None
            if "goodput_rps" in grp.columns and not grp["goodput_rps"].dropna().empty:
                gp_vals = [
                    float(x) for x in pd.to_numeric(grp["goodput_rps"], errors="coerce").dropna()
                ]
                goodput_mean, goodput_ci95 = mean_ci95(gp_vals)
            elif "duration_sec" in grp.columns and float(grp["duration_sec"].sum()) > 0:
                goodput_mean = round(under_slo / float(grp["duration_sec"].sum()), 3)
                goodput_ci95 = 0.0
            else:
                goodput_mean, goodput_ci95 = 0.0, 0.0
        else:
            pooled = {"mean": None, "p50": None, "p95": None, "p99": None}
            batch_mean = None
            slo_viol_rate = None
            deadline_compliance_all = None
            if "goodput_rps" in grp.columns and not grp["goodput_rps"].dropna().empty:
                gp_vals = [
                    float(x) for x in pd.to_numeric(grp["goodput_rps"], errors="coerce").dropna()
                ]
                goodput_mean, goodput_ci95 = mean_ci95(gp_vals)
            else:
                goodput_mean, goodput_ci95 = tput_mean, tput_ci95

        # Join exact per-trial GPU telemetry sliced strictly to [t_wall_start, t_wall_end]
        gpu_records: list[dict[str, float | int | None]] = []
        for _, trow in grp.iterrows():
            jp = Path(str(trow["_json_path"]))
            gcsv = _gpu_csv_for_trial(trow.to_dict(), jp)
            t0 = float(trow["t_wall_start"]) if pd.notna(trow.get("t_wall_start")) else None
            t1 = float(trow["t_wall_end"]) if pd.notna(trow.get("t_wall_end")) else None
            gstat = _join_gpu_telemetry(gcsv, t0, t1)
            if gstat["gpu_active_samples"]:
                gpu_records.append(gstat)

        if gpu_records:

            def _agg_mean(
                k: str, recs: list[dict[str, float | int | None]] = gpu_records
            ) -> float | None:
                vs = [float(r[k]) for r in recs if r[k] is not None]
                return round(float(np.mean(vs)), 2) if vs else None

            gpu_stats: dict[str, float | int | None] = {
                "gpu_util_mean": _agg_mean("gpu_util_mean"),
                "gpu_mem_mb_mean": _agg_mean("gpu_mem_mb_mean"),
                "gpu_power_w_mean": _agg_mean("gpu_power_w_mean"),
                "gpu_temp_c_mean": _agg_mean("gpu_temp_c_mean"),
                "gpu_sm_clock_med": _agg_mean("gpu_sm_clock_med"),
                "gpu_active_samples": sum(int(r["gpu_active_samples"] or 0) for r in gpu_records),
            }
        else:
            gpu_stats = {
                "gpu_util_mean": None,
                "gpu_mem_mb_mean": None,
                "gpu_power_w_mean": None,
                "gpu_temp_c_mean": None,
                "gpu_sm_clock_med": None,
                "gpu_active_samples": 0,
            }

        summary_rows.append(
            {
                "system": sys_id,
                "model_name": model_name,
                "workload": workload,
                "mode": mode_val,
                "policy_label": pol_label,
                "load_level": load_lvl,
                "trials": len(grp),
                "requests_total": total_reqs,
                "successes_total": total_ok,
                "failures_total": total_fail,
                "error_rate": round(total_fail / total_reqs, 4) if total_reqs > 0 else 0.0,
                "shed_rate": round(total_shed / total_reqs, 4) if total_reqs > 0 else 0.0,
                "timeout_rate": round(total_timeout / total_reqs, 4) if total_reqs > 0 else 0.0,
                "throughput_mean_rps": tput_mean,
                "throughput_ci95_rps": tput_ci95,
                "goodput_rps": goodput_mean,
                "goodput_ci95_rps": goodput_ci95,
                "slo_violation_rate": slo_viol_rate,
                "deadline_compliance_all": deadline_compliance_all,
                "pooled_mean_ms": pooled["mean"],
                "pooled_p50_ms": pooled["p50"],
                "pooled_p95_ms": pooled["p95"],
                "pooled_p99_ms": pooled["p99"],
                "batch_size_mean": batch_mean,
                **gpu_stats,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["system", "model_name", "workload", "policy_label", "load_level"]
    )
    target_prefix = out_prefix or (results_dir / "summary")
    target_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(f"{target_prefix}.csv", index=False)

    # Markdown table ready for reports
    md_lines = [
        "| System | Model | Workload | Policy | Load | Throughput (RPS) | Goodput (RPS) | DC (All) | Shed (%) | Pooled p50 | Pooled p95 | Pooled p99 | Avg Batch | GPU Util (%) | SM MHz |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        tput_str = f"{r['throughput_mean_rps']:.2f} +/- {r['throughput_ci95_rps']:.2f}"
        gpu_str = f"{r['gpu_util_mean']:.1f}" if pd.notna(r["gpu_util_mean"]) else "N/A"
        sm_str = f"{r['gpu_sm_clock_med']:.0f}" if pd.notna(r["gpu_sm_clock_med"]) else "N/A"
        dc_str = (
            f"{r['deadline_compliance_all']:.4f}"
            if pd.notna(r["deadline_compliance_all"])
            else "N/A"
        )
        md_lines.append(
            f"| {r['system']} | {r['model_name']} | {r['workload']} | {r['policy_label']} | "
            f"{r['load_level']} | {tput_str} | {r['goodput_rps']:.2f} | {dc_str} | "
            f"{r['shed_rate'] * 100:.1f} | {r['pooled_p50_ms']} | {r['pooled_p95_ms']} | "
            f"{r['pooled_p99_ms']} | {r['batch_size_mean']} | {gpu_str} | {sm_str} |"
        )
    Path(f"{target_prefix}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate figures
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generate_plots(summary_df, raw_all, fig_dir)
    return summary_df


def generate_plots(summary_df: pd.DataFrame, raw_all: pd.DataFrame, fig_dir: Path) -> None:
    """Generate stratified matplotlib figures from pooled summary and raw traces."""
    plt.style.use("seaborn-v0_8-whitegrid")
    multi_sys = "system" in summary_df.columns and summary_df["system"].nunique() > 1
    pol_col = "policy_label" if "policy_label" in summary_df.columns else "mode"
    wl_col = "workload" if "workload" in summary_df.columns else None

    def _series_label(keys: tuple[Any, ...], cols: list[str]) -> str:
        return " | ".join(
            str(k) for k, c in zip(keys, cols, strict=True) if c != "system" or multi_sys
        )

    gcols = ["system", "model_name"] + ([wl_col] if wl_col else []) + [pol_col]

    # 1. Headline Trade-off Plot: Throughput vs Pooled p95 Latency
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for keys, part in summary_df.groupby(gcols):
        kt = keys if isinstance(keys, tuple) else (keys,)
        p = part.dropna(subset=["pooled_p95_ms"]).sort_values("throughput_mean_rps")
        if p.empty:
            continue
        ax.plot(
            p["pooled_p95_ms"],
            p["throughput_mean_rps"],
            marker="o",
            linewidth=2,
            label=_series_label(kt, gcols),
        )
    ax.set_xlabel("Pooled p95 Latency (ms)", fontsize=11)
    ax.set_ylabel("Throughput (Successful req/s)", fontsize=11)
    ax.set_title(
        "Throughput vs. p95 Latency Trade-off (Stratified)", fontsize=12, fontweight="bold"
    )
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "throughput_vs_p95.png", dpi=180)
    plt.close(fig)

    # 2. Goodput vs Offered Load (stratified by system, model, workload, policy)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for keys, part in summary_df.groupby(gcols):
        kt = keys if isinstance(keys, tuple) else (keys,)
        p = part.sort_values("load_level")
        ax.plot(
            p["load_level"],
            p["goodput_rps"],
            marker="s",
            linewidth=2,
            label=_series_label(kt, gcols),
        )
    ax.set_xlabel("Load Level (Concurrency or Offered req/s)", fontsize=11)
    ax.set_ylabel("Goodput Under SLO (req/s)", fontsize=11)
    ax.set_title("Goodput vs. Offered Load (Stratified)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "goodput_vs_load.png", dpi=180)
    plt.close(fig)

    if not raw_all.empty:
        ok = raw_all[raw_all["success"] == 1].copy()
        r_pol = "policy_label" if "policy_label" in ok.columns else "mode"
        r_gcols = ["system", "workload", r_pol] if multi_sys else ["workload", r_pol]
        if not ok.empty:
            # 3. Latency CDF stratified by (system, workload, policy)
            fig, ax = plt.subplots(figsize=(8.8, 5.0))
            for keys, part in ok.groupby(r_gcols):
                kt = keys if isinstance(keys, tuple) else (keys,)
                vals = np.sort(part["latency_ms"].astype(float).to_numpy())
                cdf = np.arange(1, len(vals) + 1) / len(vals)
                ax.plot(vals, cdf, linewidth=2, label=" | ".join(str(k) for k in kt))
            ax.set_xlabel("Client Latency (ms)", fontsize=11)
            ax.set_ylabel("Empirical CDF", fontsize=11)
            ax.set_title("Client Latency CDF (Stratified)", fontsize=12, fontweight="bold")
            ax.legend(frameon=True, fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / "latency_cdf.png", dpi=180)
            plt.close(fig)

            # 4. Batch-size distribution stratified by (system, workload, policy)
            if "batch_size" in ok.columns:
                fig, ax = plt.subplots(figsize=(9.2, 5.0))
                grp_labels: list[str] = []
                data: list[np.ndarray[Any, Any]] = []
                for keys, part in ok.groupby(r_gcols):
                    kt = keys if isinstance(keys, tuple) else (keys,)
                    vals = pd.to_numeric(part["batch_size"], errors="coerce").dropna().to_numpy()
                    if vals.size:
                        grp_labels.append(" | ".join(str(k) for k in kt))
                        data.append(vals)
                if data:
                    ax.boxplot(data, tick_labels=grp_labels)
                    ax.tick_params(axis="x", rotation=20)
                    ax.set_ylabel("Observed Batch Size", fontsize=11)
                    ax.set_title(
                        "Observed Batch Size Distribution (Stratified)",
                        fontsize=12,
                        fontweight="bold",
                    )
                    fig.tight_layout()
                    fig.savefig(fig_dir / "batch_size_distribution.png", dpi=180)
                plt.close(fig)

            # 6. Latency breakdown stacked bar (stratified by system, workload, policy)
            stage_cols = [
                c
                for c in ("preprocess_ms", "queue_wait_ms", "h2d_ms", "gpu_ms", "postprocess_ms")
                if c in ok.columns
            ]
            if stage_cols:
                fig, ax = plt.subplots(figsize=(9.2, 5.0))
                grouped = ok.groupby(r_gcols)[stage_cols].mean(numeric_only=True)
                bottom = np.zeros(len(grouped))
                x_labels = [
                    " | ".join(str(k) for k in (idx if isinstance(idx, tuple) else (idx,)))
                    for idx in grouped.index
                ]
                for col in stage_cols:
                    vals = grouped[col].fillna(0).to_numpy()
                    ax.bar(x_labels, vals, bottom=bottom, label=col)
                    bottom += vals
                ax.tick_params(axis="x", rotation=20)
                ax.set_ylabel("Mean Stage Time (ms)", fontsize=11)
                ax.set_title(
                    "Mean Server Latency Breakdown (Stratified)", fontsize=12, fontweight="bold"
                )
                ax.legend(frameon=True, fontsize=9)
                fig.tight_layout()
                fig.savefig(fig_dir / "latency_breakdown.png", dpi=180)
                plt.close(fig)

    # 5. GPU Utilization per (system, workload, policy)
    gpu_df = summary_df.dropna(subset=["gpu_util_mean"])
    if not gpu_df.empty:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        u_cols = ["system", "workload", pol_col] if multi_sys else ["workload", pol_col]
        means = gpu_df.groupby(u_cols)["gpu_util_mean"].mean()
        x_lbls = [
            " | ".join(str(k) for k in (idx if isinstance(idx, tuple) else (idx,)))
            for idx in means.index
        ]
        ax.bar(x_lbls, means.to_numpy())
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Mean GPU Utilization (%)", fontsize=11)
        ax.set_title(
            "Active-Window GPU Compute Utilization (Stratified)", fontsize=12, fontweight="bold"
        )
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
