@echo off
setlocal EnableExtensions EnableDelayedExpansion
rem Double-click launcher for the G1 visual demo on Windows.
rem Creates .venv next to the repo root on first run and installs .[demo] when needed.

cd /d "%~dp0.."
set "REPO_ROOT=%CD%"
set "VENV_DIR=%REPO_ROOT%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

echo [g1-demo] Repo: %REPO_ROOT%

if exist "%VENV_PY%" goto :have_venv

echo [g1-demo] Creating virtualenv at .venv ...
call :find_python
if errorlevel 1 goto :fail
"%BOOTSTRAP_PY%" -m venv "%VENV_DIR%"
if errorlevel 1 (
  echo [g1-demo] ERROR: failed to create .venv
  goto :fail
)

:have_venv
if not exist "%VENV_PY%" (
  echo [g1-demo] ERROR: missing %VENV_PY%
  goto :fail
)

echo [g1-demo] Checking package install ...
"%VENV_PY%" -c "import g1_demo, dearpygui" 1>nul 2>nul
if errorlevel 1 (
  echo [g1-demo] Installing editable package with demo extras ...
  "%VENV_PY%" -m pip install -U pip
  if errorlevel 1 goto :fail
  "%VENV_PY%" -m pip install -e ".[demo]"
  if errorlevel 1 (
    echo [g1-demo] ERROR: pip install -e ".[demo]" failed
    goto :fail
  )
)

echo [g1-demo] Starting demo ...
"%VENV_PY%" -m g1_demo %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo [g1-demo] Demo exited with code %EXIT_CODE%
  goto :fail_with_code
)
exit /b 0

:find_python
set "BOOTSTRAP_PY="
where py >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do set "BOOTSTRAP_PY=%%I"
)
if defined BOOTSTRAP_PY goto :found_py
where python >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%I in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "BOOTSTRAP_PY=%%I"
)
if defined BOOTSTRAP_PY goto :found_py
where python3 >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%I in ('python3 -c "import sys; print(sys.executable)" 2^>nul') do set "BOOTSTRAP_PY=%%I"
)
if defined BOOTSTRAP_PY goto :found_py
echo [g1-demo] ERROR: Python 3.10+ not found. Install from https://www.python.org/downloads/
echo          and enable "Add python.exe to PATH", then re-run this script.
exit /b 1
:found_py
echo [g1-demo] Using Python: %BOOTSTRAP_PY%
exit /b 0

:fail
set "EXIT_CODE=1"
:fail_with_code
echo.
echo Press any key to close...
pause >nul
exit /b %EXIT_CODE%
