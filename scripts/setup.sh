#!/usr/bin/env bash
# One-time setup on Linux / macOS / WSL
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
(cd frontend && npm install && npm run build)
echo "Setup complete. Run scripts/start.sh"
