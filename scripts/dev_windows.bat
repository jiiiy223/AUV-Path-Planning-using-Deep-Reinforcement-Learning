@echo off
REM Development mode: backend on :8000 (auto-reload) + Vite dev server on :5173 (hot reload)
cd /d "%~dp0\.."
start "AquaMARL backend" cmd /k ".venv\Scripts\activate.bat && python -m uvicorn backend.app:app --port 8000 --reload --reload-dir backend --reload-dir aquamarl"
cd frontend
start "" http://localhost:5173
npm run dev
