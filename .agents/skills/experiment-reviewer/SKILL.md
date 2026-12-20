---
name: experiment-reviewer
description: Specializes in fair comparisons, controlled experiments, statistical validity, dataset selection, confidence intervals, and reproducibility for dbserve benchmarks.
---

# Experiment Reviewer Skill (`dbserve`)

Use this skill when designing, executing, aggregating, or interpreting experiments comparing `dbserve` scheduling policies, precisions, models, or external baselines.

## Review Checklist

1. **Fair Comparisons & Controlled Variables**
   - Hold hardware, power mode, driver/CUDA/PyTorch versions, model weights, precision, input dataset, random seed, concurrency/arrival rate, warmup, and duration constant when comparing policies (`none`, `fixed`, `adaptive`, `slo_aware`).
   - Refuse to merge or average benchmark results from different hardware systems (check `system_info` / `gpu_name` / `host` metadata before aggregation).

2. **Statistical Validity**
   - Prefer multiple independent repeats (`>=3` for final claims; mark single-run smoke tests explicitly).
   - Report dispersion (std, IQR, or 95% confidence intervals via bootstrap or t-interval) alongside point estimates.
   - Use appropriate non-parametric or paired tests when latency distributions are skewed or heavy-tailed.

3. **Dataset Selection & Stratification**
   - ImageNet-V2 Matched Frequency for classification accuracy & numerical parity.
   - COCO 2017 `val2017` for realistic heterogeneous serving throughput/latency/CPU preprocessing.
   - Custom robustness corpus for boundary/corrupted/rejected input behavior.
   - Synthetic single-image baseline only for isolated kernel/batching microbenchmarks and regression comparison with legacy runs.

4. **Reproducibility & Traceability**
   - Log full config YAML/CLI flags, git commit SHA (and dirty flag), dataset manifest checksum, random seed, and MLflow run parameters/metrics where configured.
   - Never cherry-pick favorable runs or omit failed/rejected requests from summaries.
