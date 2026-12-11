@echo off
REM Double-click this file to start the Wind Tunnel Virtual Lab on Windows.
REM First run: creates a private Python environment and installs the packages (needs internet once).
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first time, this takes a minute...
  python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
echo Starting the app. It opens in your browser at http://localhost:8501
echo Close this window to stop the app.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
