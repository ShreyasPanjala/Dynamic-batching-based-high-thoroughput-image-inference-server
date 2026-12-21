$ErrorActionPreference = "Stop"
.\.venv\Scripts\python -m benchmarks.run_experiment --preset smoke --policies none,fixed,adaptive,slo_aware,goodput_aware
