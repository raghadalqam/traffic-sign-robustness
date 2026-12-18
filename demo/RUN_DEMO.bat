@echo off
REM Double-click to start the Smart Traffic Sign Recognition Simulator (Poster Day demo).
REM Uses the project's own Python environment (.venv). Close this window to stop the demo.
title Smart Traffic Sign Recognition Simulator
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment .venv was not found. See README.md, step 1.
  pause
  exit /b 1
)
echo Starting the demo... the browser opens automatically (http://127.0.0.1:8765).
".venv\Scripts\python.exe" demo\server.py
pause
