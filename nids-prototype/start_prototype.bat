@echo off
REM One-click launcher: picks a Python, builds the React app if needed, starts the Flask server and opens the browser.
cd /d "%~dp0"

REM Prefer the project virtual environment created by setup.bat at the repository root.
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
)

if not exist "frontend\dist\index.html" (
  echo Building the frontend ...
  pushd frontend
  if not exist node_modules call npm install
  call npm run build
  popd
)

start "" http://127.0.0.1:5050
%PY% backend\app.py
pause
