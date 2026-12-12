# Start the local TrainWebsite server.
#
#   .\start.ps1              # http://127.0.0.1:8765
#   .\start.ps1 -Port 8787
#
# Local-only: binds 127.0.0.1, never 0.0.0.0.
[CmdletBinding()]
param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Project = Split-Path -Parent $Root

# The site needs the web app (fastapi).  The project .venv is the torch-free
# serving environment and may hold only pytest; trainer_python holds the web app
# and torch together.  Pick the first interpreter that can import fastapi.
function Test-WebPython([string]$Path) {
    if (-not $Path -or -not (Test-Path $Path)) { return $false }
    $Saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Path -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('fastapi') else 1)" *> $null
        $ok = $LASTEXITCODE -eq 0
    }
    catch {
        $ok = $false
    }
    finally {
        $ErrorActionPreference = $Saved
    }
    return $ok
}

$Trainer = $null
$PathsFile = Join-Path $Project "configs\paths.json"
if (Test-Path $PathsFile) {
    try { $Trainer = (Get-Content $PathsFile -Raw | ConvertFrom-Json).trainer_python } catch { $Trainer = $null }
}

$Python = $null
foreach ($Candidate in @((Join-Path $Project ".venv\Scripts\python.exe"), $Trainer)) {
    if (Test-WebPython $Candidate) { $Python = $Candidate; break }
}
if (-not $Python) { $Python = "python" }

$App = Join-Path $Root "app\main.py"
if (-not (Test-Path $App)) {
    throw "app/main.py is missing. The backend has not been built yet."
}

Set-Location $Root
Write-Host ""
Write-Host "TrainWebsite -> http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop. Training runs keep their own console window." -ForegroundColor DarkGray
Write-Host ""

& $Python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
