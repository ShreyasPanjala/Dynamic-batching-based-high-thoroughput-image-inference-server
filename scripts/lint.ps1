$ErrorActionPreference = "Stop"
.\.venv\Scripts\ruff check src tests benchmarks
.\.venv\Scripts\ruff format --check src tests benchmarks
