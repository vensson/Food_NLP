#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

echo "1. Khoi dong Rasa Action Server (port 5055)..."
PYTHONPATH="$ROOT_DIR" .venv_rasa/bin/python -m rasa_sdk --actions rasa_bot.actions.actions --port 5055 &
ACTION_PID=$!

echo "2. Khoi dong Rasa NLU/Core Server (port 5005)..."
(cd rasa_bot && ../.venv_rasa/bin/rasa run --enable-api --cors "*" --port 5005 --endpoints endpoints.yml --credentials credentials.yml) &
RASA_PID=$!

cleanup() {
  echo "Dang dung Rasa servers..."
  kill "$ACTION_PID" "$RASA_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "3. Khoi dong FastAPI Backend (port 8000, ket noi toi Rasa 5005)..."
USE_RASA=auto .venv/bin/python run_server.py
