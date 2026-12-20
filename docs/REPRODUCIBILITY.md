# Reproducibility Guide

## 1. Python Environment
Always use the repository virtual environment `.venv` (Python 3.11.9 on Windows):
```powershell
.\.venv\Scripts\python.exe --version
```
Do **not** overwrite CUDA-enabled PyTorch (`torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`) with CPU-only wheels.

### CPU CI vs. GPU Execution
- **CPU CI (`.github/workflows/ci.yml`)**: Installs CPU-only PyTorch wheels on Ubuntu Python 3.11 plus `pip install -e ".[dev,bench]"`.
- **GPU Local (Windows)**: Uses `.venv` with CUDA 12.8 wheels (`+cu128`) plus `dev`, `bench`, and research tools (`hypothesis`, `mlflow`).

## 2. Quality Checks
```powershell
.\.venv\Scripts\ruff.exe check src tests benchmarks
.\.venv\Scripts\ruff.exe format --check src tests benchmarks
.\.venv\Scripts\mypy.exe --strict src/dbserve
.\.venv\Scripts\pytest.exe --cov=dbserve --cov-report=term-missing
```

## 2b. Running Benchmark Scripts
Always invoke benchmark scripts as Python modules from the repository root (e.g., `.\.venv\Scripts\python.exe -m benchmarks.evaluate_robustness ...` rather than `python benchmarks\evaluate_robustness.py`), because running a script inside `benchmarks/` directly places `benchmarks/` on `sys.path[0]`, causing the local `benchmarks/triton/` folder to shadow PyTorch's `triton` import check.

## 3. Dataset Reproducibility
- Raw downloaded datasets (`data/raw/`, `data/imagenetv2/`, `data/coco/`, `data/robustness/`) and model weights are excluded from git via `.gitignore`.
- Dataset manifests (relative path, class ID where applicable, width, height, file size, MIME type, SHA-256) and transformation seeds are stored under `data/manifests/`.
- ImageNet-V2 class IDs are parsed numerically (`int(dir_name)`), matching `torchvision` ImageNet indices.

## 4. Benchmark Reproducibility
- Record `system_info.json`, git SHA, config YAML, CLI flags, and random seed with every run.
- Use `benchmarks/loadgen.py` with explicit `--seed` when sampling from `--image-dir`.
- Keep raw run JSON/CSV outputs under `results/` (ignored by git except `results/.gitkeep` and `results/README.md`).
