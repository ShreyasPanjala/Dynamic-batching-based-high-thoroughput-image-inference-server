# Research Skills Inventory

This document lists the external agent skills vetted and installed under `.agents/skills/` for the `dbserve` project, plus the project-specific supervision skills authored in Phase 3.

## MCP Server Availability Note

During Phase 2 execution, the GitHub, Hugging Face, and Context7 MCP servers were **not installed/connected** in this Antigravity environment. Repository inspection and skill staging were therefore performed safely using the public GitHub REST API (`api.github.com`) and raw file downloads into a scratch staging directory before copying into `.agents/skills/`.

## External Skills Installed

Every external skill below was inspected prior to installation:
- Verified MIT license and author metadata.
- Reviewed `SKILL.md` YAML frontmatter (`name`, `description`).
- Scanned all bundled `.py`/`.sh`/`.ps1` scripts for dangerous patterns (`subprocess.`, `os.system`, `eval(`, `exec(`, `urllib.`, `requests.`, `shutil.rmtree`, `socket.`, `ctypes.`, `winreg`). Zero suspicious hits were found.

| Skill | Source Repository | Source Path | Local Path | Reason for Selection |
|---|---|---|---|---|
| `mlflow` | `Orchestra-Research/AI-Research-SKILLs` | `13-mlops/mlflow` | `.agents/skills/mlflow/` | Experiment tracking, run parameterization, artifact logging, and reproducibility alongside MLflow installed in Phase 4. |
| `optimize-for-gpu` | `K-Dense-AI/scientific-agent-skills` | `skills/optimize-for-gpu` | `.agents/skills/optimize-for-gpu/` | GPU profiling, CUDA/PyTorch optimization patterns, memory transfer analysis, and verifying correctness alongside speedups. |
| `experimental-design` | `K-Dense-AI/scientific-agent-skills` | `skills/experimental-design` | `.agents/skills/experimental-design/` | Controlled experiment design, randomization, blocking, factorial evaluation, and avoiding confounding/pseudoreplication. |
| `statistical-analysis` | `K-Dense-AI/scientific-agent-skills` | `skills/statistical-analysis` | `.agents/skills/statistical-analysis/` | Statistical test selection, assumption checks, confidence intervals, non-parametric tests, effect sizes, and rigorous reporting. |
| `scientific-visualization` | `K-Dense-AI/scientific-agent-skills` | `skills/scientific-visualization` | `.agents/skills/scientific-visualization/` | Truthful, accessible, publication-ready matplotlib/seaborn figures (latency CDFs, Pareto curves, uncertainty displays). |
| `rigor-reviewer` (`ara-rigor-reviewer`) | `Orchestra-Research/AI-Research-SKILLs` | `22-agent-native-research-artifact/rigor-reviewer` | `.agents/skills/rigor-reviewer/` | Epistemic rigor review covering evidence relevance, falsifiability, scope calibration, and methodological rigor. |

## Project-Specific Supervision Skills (Phase 3)

| Skill | Local Path | Focus |
|---|---|---|
| `ml-supervisor` | `.agents/skills/ml-supervisor/SKILL.md` | Model correctness, preprocessing parity, prediction accuracy, scheduler correctness, and research claim integrity. |
| `performance-reviewer` | `.agents/skills/performance-reviewer/SKILL.md` | GPU profiling, CPU bottlenecks, latency breakdown, batching efficiency, memory utilization, and workload generation. |
| `experiment-reviewer` | `.agents/skills/experiment-reviewer/SKILL.md` | Fair comparisons, controlled experiments, statistical validity, dataset selection, confidence intervals, and reproducibility. |

## Explicitly Excluded / Deduplicated

- `academic-plotting` (`Orchestra-Research/AI-Research-SKILLs`): Excluded to avoid duplication with `scientific-visualization`.
- `scientific-critical-thinking` (`K-Dense-AI/scientific-agent-skills`): Excluded to avoid duplication with `rigor-reviewer` and the custom `ml-supervisor` / `experiment-reviewer` skills.
- LLM/post-training/RAG/bio/chemistry/domain-specific skills: Excluded as unrelated to dynamic-batching image inference serving.

## Compatibility Notes

- `experimental-design` and `statistical-analysis` metadata specify Python `>=3.12` for certain optional bundled helper scripts (e.g., `pydoe`); the project `.venv` runs Python `3.11.9`. Their Markdown guidance and methodologies remain directly applicable without installing extra dependencies.
- `optimize-for-gpu` includes Linux/WSL2 RAPIDS references; PyTorch/CUDA and `nvidia-ml-py` guidance applies directly to Windows + NVIDIA RTX 4060 Laptop GPU.
