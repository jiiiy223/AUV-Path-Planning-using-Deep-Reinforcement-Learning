@echo off
REM One-time setup on Windows 10/11. Needs Python 3.10-3.13 and Node.js 18+ on PATH.
cd /d "%~dp0\.."
echo [1/3] Creating Python virtual environment (.venv)...
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo [2/3] Installing Python packages (CPU PyTorch)...
pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error
pip install -r requirements.txt || goto :error
echo [3/3] Installing and building the dashboard...
cd frontend
call npm install || goto :error
call npm run build || goto :error
cd ..
echo.
echo Setup complete. Run scripts\start_windows.bat
goto :eof
:error
echo Setup failed. See the message above.
exit /b 1
