@echo off
setlocal enabledelayedexpansion

REM ===== NewsAI Analyzer One-Click Start (Windows) =====
REM Purpose: install deps, set config, start API, open browser

REM Change to script directory (project root)
cd /d "%~dp0"

REM Choose Python launcher: prefer `py`, fallback to `python`
set "PY_CMD=python"
py -V >nul 2>nul && set "PY_CMD=py"

REM Ensure pip exists
%PY_CMD% -m ensurepip --default-pip >nul 2>nul

REM Install dependencies (first run may take a while)
set "SKIP_FULL=0"
echo [Info] Installing dependencies (lightweight) from NewsAI_Analyzer\requirements_api_only.txt ...
if exist "NewsAI_Analyzer\requirements_api_only.txt" (
  %PY_CMD% -m pip install -r "NewsAI_Analyzer\requirements_api_only.txt" --disable-pip-version-check
  if %errorlevel%==0 (
    set "SKIP_FULL=1"
    echo [Info] Lightweight deps installed successfully. Skipping full deps.
  ) else (
    echo [Warn] Lightweight deps installation failed. Will try full deps next.
  )
) else (
  echo [Info] Lightweight deps file not found, will try full deps.
)

if "%SKIP_FULL%"=="0" (
  echo [Info] Installing full dependencies from NewsAI_Analyzer\requirements.txt ...
  %PY_CMD% -m pip install -r "NewsAI_Analyzer\requirements.txt" --disable-pip-version-check
  if errorlevel 1 (
    echo [Warn] Failed to install full dependencies. Attempting to start API with available packages...
  )
)

REM Set preview config (port 5010) and keep working dir at project root to reuse /data
set "NEWSAI_CONFIG_PATH=%cd%\NewsAI_Analyzer\preview.config.json"
echo [Info] Using config: %NEWSAI_CONFIG_PATH%

REM Switch console to UTF-8 to avoid garbled logs
chcp 65001 >nul

REM Open browser after 3 seconds
start "" cmd /c "timeout /t 3 >nul & start "" http://localhost:5010/"

REM Start API service
echo [Info] Starting NewsAI Analyzer at http://localhost:5010 ...
%PY_CMD% "NewsAI_Analyzer\main.py" api

endlocal