$ErrorActionPreference = "Stop"
.\.venv\Scripts\python -m pytest --cov=dbserve --cov-report=term-missing
