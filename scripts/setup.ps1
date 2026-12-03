$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
}

.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -e ".[dev,bench]"
.\.venv\Scripts\python benchmarks/make_test_image.py
.\.venv\Scripts\python benchmarks/system_info.py
Write-Host "Setup complete. Activate with .\.venv\Scripts\Activate.ps1"
