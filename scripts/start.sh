#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source .venv/bin/activate
echo "Dashboard: http://localhost:8000   API docs: http://localhost:8000/docs"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
