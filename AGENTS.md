# AGENTS.md — Mandatory Engineering Rules for `dbserve`

This repository implements `dbserve`, a dynamic-batching image inference server evaluated across scheduling policies (`none`, `fixed`, `adaptive`, `slo_aware`). All human and AI contributors MUST follow these rules.

## 1. Incremental Development
- Preserve existing architecture, public APIs, CLI flags (e.g. `--image` in `benchmarks/loadgen.py`), and scheduling modes (`none`, `fixed`, `adaptive`, `slo_aware`).
- Do **not** rewrite the entire project or introduce new abstractions/scheduling algorithms unless explicitly requested for the current phase.
- Work on a dedicated development branch (currently `research/robust-inference`). Never push, merge, force-push, or overwrite team history without explicit approval.

## 2. Scientific Integrity
- **Never fabricate** metrics, latency numbers, throughput, accuracy values, GPU utilization, citations, or test results.
- Always distinguish between:
  - CPU-only tests vs. GPU-accelerated validation
  - Measured results vs. estimates/hypotheses
  - Synthetic baseline workloads vs. real image datasets (ImageNet-V2, COCO 2017 val, robustness corpus)
- Report skipped, xfailed, or failed checks explicitly with the exact reason.

## 3. Reproducibility
- Fix and record random seeds for dataset sampling, synthetic corruption transforms, load generation, and model evaluation.
- Record hardware metadata (`system_info.json` / hostname / GPU name / driver / CUDA / PyTorch / torchvision versions) with every benchmark artifact.
- Never aggregate or compare benchmark outputs from different hardware platforms without explicit stratification and disclosure.
- Preserve dataset manifests and SHA-256 checksums in version control while excluding raw datasets and weights via `.gitignore`.

## 4. Dependency Management
- Reuse the project `.venv` (Python 3.11.9, CUDA-enabled PyTorch).
- **Never** replace CUDA-enabled `torch`/`torchvision` with CPU-only wheels.
- Run `pip check` after any package change and verify `torch.cuda.is_available()` on GPU machines.
- Separate CPU CI dependencies from GPU/research dependencies clearly. Only install optional packages (e.g., Optuna, DVC, ONNX Runtime) when justified and compatible.

## 5. Automated Testing & Quality Gate
Before completing any code change phase, run and verify:
- `ruff check src tests benchmarks`
- `ruff format --check src tests benchmarks`
- `mypy --strict src/dbserve`
- `pytest --cov=dbserve --cov-report=term-missing`
- Add regression tests for every confirmed bug fix. Use Hypothesis property-based tests for scheduling invariants and edge cases where appropriate.
- Never disable tests, silence genuine type errors, or weaken assertions solely to turn CI green.

## 6. GPU Performance Validation
- Warm up models and CUDA kernels before timing.
- Use `torch.cuda.synchronize()` (or CUDA events) for accurate kernel timing.
- Track both throughput (req/s) and tail latency (p50/p95/p99), SLO attainment / goodput, queue wait vs. preprocessing vs. inference breakdown, and GPU memory headroom.
- Test on the target hardware (NVIDIA GeForce RTX 4060 Laptop GPU, 8 GiB VRAM) and note laptop thermal/power variability when interpreting runs.

## 7. Dataset Integrity
- Use ImageNet-V2 Matched Frequency **only** for ImageNet classification accuracy, FP32/FP16 parity, and sequential-vs-batched parity. Verify numeric class IDs against `torchvision` ImageNet indices (do **not** rely on alphabetical directory sorting).
- Use COCO 2017 `val2017` **only** for realistic end-to-end serving workloads, preprocessing cost, HTTP overhead, and throughput/latency measurements — never for ImageNet classification accuracy.
- Keep the custom robustness corpus strictly partitioned into `valid/`, `corrupted/`, and `rejected/` with deterministic seeds and transformation manifests.

## 8. Secure Credential Management
- Never commit API keys, tokens, `.env` files, or credentials to git.
- Never bypass access controls, CAPTCHAs, or authentication prompts.

## 9. Accurate Reporting of Benchmark Results
- Always log scheduled vs. actual arrival timestamps for open-loop workloads so coordinated omission or pacing drift is visible.
- Report sample counts (`n`), error rates, dropped/rejected counts, and confidence intervals or multi-run dispersion when making comparative claims.
- Use the project supervision skills in `.agents/skills/`:
  - `ml-supervisor` for correctness & claims review
  - `performance-reviewer` for GPU/CPU/latency/batching review
  - `experiment-reviewer` for experimental fairness & statistical validity
