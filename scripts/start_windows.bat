@echo off
REM Starts the simulation backend and serves the built dashboard at http://localhost:8000
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
start "" http://localhost:8000
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
