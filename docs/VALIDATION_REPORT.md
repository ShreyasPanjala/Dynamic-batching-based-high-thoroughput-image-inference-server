# Validation Report

> Recorded with actual measured outputs only on the target machine. Zero fabricated metrics.

## Environment Snapshot
- **OS**: Windows
- **Python (`.venv`)**: `3.11.9`
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`, driver `621.40`)
- **PyTorch**: `2.11.0+cu128` (`torch.cuda.is_available() == True`)
- **torchvision**: `0.26.0+cu128`
- **Branch**: `research/robust-inference`
- **Free Disk Space**: `434.27 GiB` on `C:`

## Phase 2 — Research Skills Selection
- 6 vetted external skills installed under `.agents/skills/` (`mlflow`, `optimize-for-gpu`, `experimental-design`, `statistical-analysis`, `scientific-visualization`, `rigor-reviewer`).
- Documented in `docs/SKILLS_INVENTORY.md`.
- Note: GitHub, Hugging Face, and Context7 MCP servers were not configured in this session; public GitHub REST API was used safely instead.

## Phase 3 — Supervision & Docs
- Created `AGENTS.md`, `.agents/skills/{ml-supervisor,performance-reviewer,experiment-reviewer}/SKILL.md`, and `docs/{ROADMAP,EXPERIMENT_PROTOCOL,DATASET_CARD,VALIDATION_REPORT,REPRODUCIBILITY}.md`.

## Phase 4 — Tooling Verification
- Installed `hypothesis==6.177.1` and `mlflow==3.18.2` into `.venv`.
- Preserved CUDA-enabled `torch==2.11.0+cu128` and `torchvision==0.26.0+cu128`.
- Verified `onnx==1.23.2` and `onnxruntime-gpu==1.21.1` (providers: `TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`).
- Deferred `optuna` and `dvc` (not justified yet; SHA-256 JSON manifests cover dataset integrity without extra overhead).
- `pip check`: `No broken requirements found.`

## Phase 5 — Code Audit & Quality Gate
### Confirmed Defects Fixed
1. `benchmarks/analyze.py`: Raw CSV pooling filtered by `(model_name, workload, mode, load_level)` without filtering by `system`, silently mixing latencies from different hardware platforms. Added strict `system` filter, multi-system warning, system-aware plot labels, and `failures_total`/`error_rate` columns.
2. `src/dbserve/preprocess.py`: Added `max_pixels` safety check (`DEFAULT_MAX_IMAGE_PIXELS = 40_000_000`, raising `ImageTooLargeError`), empty-payload check, EXIF orientation handling (`ImageOps.exif_transpose`), alpha compositing for `RGBA`/`LA`/transparent `P`, and bounded async concurrency semaphore.
3. `src/dbserve/app.py`: Added bounded `file.read(max_bytes + 1)` to protect memory on oversized uploads, fast-fail HTTP 503 when `scheduler.closed` or `scheduler.queue.full()` before preprocessing, and HTTP 413 mapping for `ImageTooLargeError`.
4. `src/dbserve/scheduling/engine.py`: Promoted worker `pending` deque to `self._pending` so `stop()` drains both `self._pending` and `self.queue`, resolving pending futures cleanly with `RuntimeError("Server shutting down")`.
5. `benchmarks/loadgen.py`: Added `t_scheduled`/`arrival_lag_ms` logging and lag percentiles (`p50`/`p95`/`max`), proper MIME detection, image dimension/size logging, `--image-dir`/`--manifest`/`--max-images` support while preserving `--image`, and `httpx.Client` cleanup.
6. `runner.py` unused `type: ignore` check: Locally on `torch==2.11.0+cu128` and `mypy==2.4.1`, `mypy --strict src/dbserve` passes with 0 errors (the ignores in `runner.py` are active on this torch version; CPU CI with a different torch wheel version may differ).
7. Import shadowing note: Running scripts inside `benchmarks/` directly puts `benchmarks/` on `sys.path[0]`, causing `benchmarks/triton/` to shadow PyTorch's `triton` import check. Always invoke as `python -m benchmarks.<module>`.

### Quality Gate Results
- `ruff check src tests benchmarks`: **All checks passed!**
- `ruff format --check src tests benchmarks`: **44 files already formatted**
- `mypy --strict src/dbserve`: **Success: no issues found in 18 source files**
- `pytest --cov=dbserve --cov-report=term-missing`: **49 passed, 4 warnings, 85% coverage** (65.24s)
  - Note: Includes GPU-executed `test_fp32_vs_fp16_parity_cuda` on RTX 4060 Laptop GPU.
  - Warnings: 2 deprecation warnings (`fastapi`/`opentelemetry`, `starlette.testclient`/`httpx`) and 2 `tkinter` GC thread warnings during `test_api_rejects_oversized_pixel_bomb_cleanly`.

## Phase 6 — Dataset Integration & Verification
### Dataset A: ImageNet-V2 Matched Frequency (`data/imagenetv2/`, `data/manifests/imagenetv2.json`)
- Downloaded `imagenetv2-matched-frequency.tar.gz` (`1,264,079,360` bytes; uncompressed tar archive auto-detected with `tarfile.open(..., "r:*")`).
- Extracted `10,000` images across `1,000` numeric classes (`0`–`999`).
- GPU Evaluation (`resnet18`, `cuda:0`, `batch_size=32`, `max_samples=500`, `seed=42`):
  - `fp32_top1`: **`0.5900`**
  - `fp32_top5`: **`0.8220`**
  - `fp16_top1`: **`0.5900`**
  - `fp32_vs_fp16_top1_agreement`: **`1.0000`**
  - `seq_vs_batch_top1_agreement` (`n=32`): **`1.0000`**

### Dataset B: COCO 2017 `val2017` (`data/coco/val2017/`, `data/manifests/coco_val2017.json`)
- Downloaded `val2017.zip` (`815,585,330` bytes, SHA-256 `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05`) via official `http://images.cocodataset.org/zips/val2017.zip` (`https://` returned a hostname-mismatch TLS certificate error for `images.cocodataset.org`).
- Extracted `5,000` images and generated `data/manifests/coco_val2017.json`.
- Live GPU smoke benchmark (`resnet18`, `adaptive`, `cuda:0`, `--image-dir data/coco/val2017 --manifest data/manifests/coco_val2017.json --max-images 50`, `c=8`, `n=80`, `warmup=10`, `seed=42`): `80/80` succeeded, `60.499 req/s`, p50 `65.548 ms`, p95 `97.861 ms`, p99 `116.814 ms`, avg batch `3.65`.

### Dataset C: Custom Robustness Corpus (`data/robustness/`, `data/manifests/robustness.json`)
- Seed: `2026`, partitions: `valid=10`, `corrupted=4`, `rejected=1`.
- `python -m benchmarks.evaluate_robustness --manifest data/manifests/robustness.json --device cpu`: **15/15 passed, 0 failed**.

### Live GPU Smoke Benchmarks (`resnet18`, `adaptive`, `cuda:0`, `preprocess_workers=0`)
- `--image-dir data/robustness/valid` (`closed`, `c=4`, `n=40`, `warmup=8`): `40/40` succeeded, `37.854 req/s`, p50 `40.123 ms`, p95 `142.424 ms`, avg batch `1.8`.
- `--image-dir data/robustness/valid` (`poisson`, `rate=20 rps`, `duration=3s`, `slo_ms=50`): `64/64` succeeded, `13.133 req/s`, goodput `1.847 req/s`, p50 `64.233 ms`, p95 `176.272 ms`, `p50_arrival_lag_ms=2131.584 ms` (new lag metric caught client-side `httpx.Client` thread initialization overhead!).
- `--image test_images/synthetic.jpg` (`closed`, `c=4`, `n=20`, `warmup=4`, backward compat): `20/20` succeeded, `25.666 req/s`, p50 `51.508 ms`, p95 `65.162 ms`, avg batch `2.5`.
