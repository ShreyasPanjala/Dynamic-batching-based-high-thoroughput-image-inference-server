param(
    [int]$Port = 5500,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$WebRoot = (Resolve-Path (Join-Path (Split-Path -Parent $PSScriptRoot) "web")).Path

if (-not (Test-Path $WebRoot)) {
    throw "web directory not found at $WebRoot"
}

Write-Host "Serving dbserve website from $WebRoot" -ForegroundColor Green
Write-Host "Static UI:    http://${BindHost}:${Port}/index.html" -ForegroundColor Cyan
Write-Host "Live Backend: After installing Python 3.11 & running .\scripts\setup.ps1, run .\scripts\run.ps1 and open http://127.0.0.1:8000/ui/" -ForegroundColor DarkGray

# 1. Prefer project virtualenv Python if available
$venvPy = Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    & $venvPy -m http.server $Port --bind $BindHost --directory $WebRoot
    exit $LASTEXITCODE
}

# 2. Fall back to system Python if it's real (not the Microsoft Store stub)
$sysPy = Get-Command python -ErrorAction SilentlyContinue
if ($sysPy -and ($sysPy.Source -notmatch "WindowsApps\\python\.exe")) {
    & $sysPy.Source -m http.server $Port --bind $BindHost --directory $WebRoot
    exit $LASTEXITCODE
}

# 3. Zero-dependency built-in Windows PowerShell HTTP server (works without Python/Node)
$mimeMap = @{
    ".html" = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".mjs"  = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".png"  = "image/png"
    ".jpg"  = "image/jpeg"
    ".jpeg" = "image/jpeg"
    ".svg"  = "image/svg+xml"
    ".webp" = "image/webp"
    ".ico"  = "image/x-icon"
    ".woff2"= "font/woff2"
}

$prefix = "http://${BindHost}:${Port}/"
$listener = [System.Net.HttpListener]::new()
$listener.Prefixes.Add($prefix)
$listener.Start()
Write-Host "Listening on $prefix (built-in PowerShell server; press Ctrl+C to stop)" -ForegroundColor Green

try {
    while ($listener.IsListening) {
        $ctx = $listener.GetContext()
        $req = $ctx.Request
        $res = $ctx.Response
        try {
            $rel = [Uri]::UnescapeDataString($req.Url.AbsolutePath.TrimStart('/'))
            if ([string]::IsNullOrWhiteSpace($rel)) { $rel = "index.html" }
            $full = [System.IO.Path]::GetFullPath((Join-Path $WebRoot $rel))

            # Prevent directory traversal outside web/
            if (-not $full.StartsWith($WebRoot, [System.StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path $full -PathType Leaf)) {
                $res.StatusCode = 404
                $msg = [System.Text.Encoding]::UTF8.GetBytes("404 Not Found: $rel")
                $res.ContentType = "text/plain; charset=utf-8"
                $res.ContentLength64 = $msg.Length
                $res.OutputStream.Write($msg, 0, $msg.Length)
            } else {
                $ext = [System.IO.Path]::GetExtension($full).ToLowerInvariant()
                $res.ContentType = if ($mimeMap.ContainsKey($ext)) { $mimeMap[$ext] } else { "application/octet-stream" }
                $res.Headers.Add("Cache-Control", "no-store")
                $bytes = [System.IO.File]::ReadAllBytes($full)
                $res.StatusCode = 200
                $res.ContentLength64 = $bytes.Length
                $res.OutputStream.Write($bytes, 0, $bytes.Length)
            }
        } catch {
            $res.StatusCode = 500
        } finally {
            $res.OutputStream.Close()
        }
    }
} finally {
    $listener.Stop()
    $listener.Close()
}
