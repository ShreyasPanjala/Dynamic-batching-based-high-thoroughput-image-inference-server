param(
    [string]$ConfigPath = "configs/example.yaml",
    [string]$Mode = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
if ($ConfigPath) { $env:CONFIG_PATH = $ConfigPath }
if ($Mode) { $env:BATCH_MODE = $Mode }

.\.venv\Scripts\python -m uvicorn dbserve.app:app --host $HostAddr --port $Port --workers 1
