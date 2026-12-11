@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: --index-url https://pypi.org/simple -r requirements.lock || exit /b 1
".venv\Scripts\python.exe" -m pip check

