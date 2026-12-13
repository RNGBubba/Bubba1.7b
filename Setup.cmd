@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Thin Windows shell. The checks, prompts and install decisions live in
rem TrainWebsite\setup_one_stop.py. This file only finds Python and runs it.

set "ROOT=%~dp0"
set "SHARED=%ROOT%TrainWebsite\setup_one_stop.py"
set "PY="

if exist "%ROOT%.venv\Scripts\python.exe" (
  "%ROOT%.venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=%ROOT%.venv\Scripts\python.exe"
)
if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY=py -3.12"
  )
)
if not defined PY (
  where python >nul 2>&1
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY=python"
  )
)

if defined PY (
  %PY% "%SHARED%" %*
  exit /b %errorlevel%
)

rem Python is the first requirement. Keep this fallback short and explicit.
echo.
echo Python 3.12 or newer is missing.
echo Exact install command:
echo   winget install -e --id Python.Python.3.12
echo This may ask for administrator rights. It is not run silently.
choice /c YN /m "Run the Python install command now"
if errorlevel 2 goto :link
where winget >nul 2>&1
if errorlevel 1 (
  echo winget is not available. Use the link below.
  goto :link
)
winget install -e --id Python.Python.3.12
if errorlevel 1 (
  echo Python install failed. Read the reason above.
  exit /b 1
)
rem Continue the same setup when the new interpreter is already visible.
where py >nul 2>&1
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>&1
  if not errorlevel 1 (
    echo Python install finished; continuing without a restart.
    py -3.12 "%SHARED%" %*
    exit /b %errorlevel%
  )
)
where python >nul 2>&1
if not errorlevel 1 (
  python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
  if not errorlevel 1 (
    echo Python install finished; continuing without a restart.
    python "%SHARED%" %*
    exit /b %errorlevel%
  )
)
echo Python install finished. Close this window and run Setup.cmd again.
exit /b 0

:link
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$u='https://www.python.org/downloads/'; try { $r=Invoke-WebRequest -Uri $u -Method Head -UseBasicParsing -TimeoutSec 10; if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 400) { Write-Host ('Vendor link checked: HTTP ' + $r.StatusCode); Write-Host $u; exit 0 } } catch {}; Write-Host 'The vendor link could not be checked. No link was printed.'; exit 1"
if errorlevel 1 exit /b 1
choice /c YN /m "Open the Python download page in your browser"
if errorlevel 1 start "" "https://www.python.org/downloads/"
echo If a reboot is needed after the install, restart and run Setup.cmd again.
exit /b 1
