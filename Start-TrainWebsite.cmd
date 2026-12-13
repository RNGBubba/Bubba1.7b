@echo off
setlocal
cd /d "%~dp0"

rem The one local entry point. The first run creates .venv through the existing
rem setup.ps1; every run then uses start.ps1. No account or cloud step.
set "NEED_SETUP="
if not exist ".venv\Scripts\python.exe" set "NEED_SETUP=1"
if not exist ".venv\.bubba-ready" set "NEED_SETUP=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys, fastapi, uvicorn; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
  if errorlevel 1 set "NEED_SETUP=1"
)
if defined NEED_SETUP (
  echo First run: preparing the local Python environment...
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0TrainWebsite\setup.ps1"
  if errorlevel 1 (
    echo Setup did not finish. Read the reason above.
    pause
    exit /b 1
  )
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0TrainWebsite\start.ps1" %*
