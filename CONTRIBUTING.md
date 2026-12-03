# Contributing to dbserve

Thank you for your interest in contributing to **Dynamic Batching-Based High-Throughput Image Inference Server** (`dbserve`).

## Local Development Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,bench]"
pre-commit install
```

## Quality Gates

Before opening a pull request, ensure all checks pass on CPU:

```powershell
ruff check src tests benchmarks
ruff format --check src tests benchmarks
mypy --strict src/dbserve
pytest --cov=dbserve --cov-report=term-missing
```

## Guidelines

- All public functions in `src/dbserve/` require strict type annotations.
- Never commit raw benchmark CSV/JSON traces or fabricated metrics.
- New scheduling policies must implement `BatchPolicy` (`src/dbserve/scheduling/base.py`) and include property/regression tests in `tests/test_policies.py`.
