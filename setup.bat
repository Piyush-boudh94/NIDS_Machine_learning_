@echo off
REM Creates .venv in the repository root and installs everything needed to run the project.
REM Needs Python 3.10 - 3.13 (the pinned numpy / scikit-learn versions have no wheels for 3.14+).
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :install

set "BASEPY="
for %%V in (3.12 3.13 3.11 3.10) do (
  if not defined BASEPY (
    py -%%V -c "import sys" >nul 2>nul && set "BASEPY=py -%%V"
  )
)
if not defined BASEPY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "BASEPY=python"
)
if not defined BASEPY (
  echo No supported Python found. Install Python 3.12 from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^) and run setup.bat again.
  goto :fail
)
echo Creating virtual environment .venv with %BASEPY% ...
%BASEPY% -m venv .venv || goto :fail

:install
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
echo.
echo Setup complete. Start the app with run_prototype.bat  (http://127.0.0.1:5050)
echo To re-run the notebook:  .venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
pause
exit /b 0

:fail
echo.
echo Setup FAILED - see the message above.
pause
exit /b 1
