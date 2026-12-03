# Changelog

All notable changes and phase completions for the **Dynamic Batching-Based High-Throughput Image Inference Server** are documented in this file.

## [Phase 1] - Foundations and Hygiene (2026-12-03)
- Restructured codebase into `src/dbserve/` package with `pyproject.toml` entry points (`dbserve-server`, `dbserve-bench`) and backward-compatible import shims in `src/`.
- Replaced ad-hoc dictionary config loading with `pydantic-settings` (`src/dbserve/config.py`) supporting defaults -> YAML (`CONFIG_PATH`) -> environment variable precedence and range validation.
- Added `GET /config` endpoint and typed Pydantic response schemas (`src/dbserve/schemas.py`).
- Configured `ruff` (lint + format), `mypy --strict`, `pytest` + `pytest-cov`, `.pre-commit-config.yaml`, `Makefile`, Windows PowerShell helper scripts (`scripts/*.ps1`), and GitHub Actions CPU CI (`.github/workflows/ci.yml`).
- Added `tests/test_config.py`; verified existing 14 tests plus new config tests pass on CPU/GPU.
