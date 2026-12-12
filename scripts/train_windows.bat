@echo off
REM Example: train MAPPO on the rocky reef (headless, same physics as the dashboard). Edit as needed.
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python training\train.py --algo mappo --scenario rocky_reef --steps 4000000 --seed 0
