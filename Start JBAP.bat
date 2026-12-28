@echo off
rem Starts the application. The first run on a new computer installs what it needs (internet required once).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "tools\setup.ps1"
  if errorlevel 1 (
    echo.
    echo Setup did not finish. The message above says why.
    pause
    exit /b 1
  )
)
set "PYTHONPATH=%~dp0src"
start "" ".venv\Scripts\pythonw.exe" -m jbvbs
