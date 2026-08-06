#!/usr/bin/env bash
set -euo pipefail

# Runs backend (uvicorn :8071) + frontend (vite :8072). Ctrl-C kills both.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EVRP_API_PORT=${EVRP_API_PORT:-8071}
EVRP_UI_PORT=${EVRP_UI_PORT:-8072}

check_port() {
  local port=$1
  if ss -ltn "sport = :$port" | grep -q LISTEN; then
    echo "Port $port is already in use. Please free it and retry." >&2
    exit 1
  fi
}

check_port "$EVRP_API_PORT"
check_port "$EVRP_UI_PORT"

PYEXEC=python3
if ! command -v "$PYEXEC" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYEXEC=python
  else
    echo "Python not found. Activate a virtualenv with uvicorn installed." >&2
    exit 1
  fi
fi

cleanup() {
  if [[ -n "${API_PID:-}" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "backend  -> http://127.0.0.1:$EVRP_API_PORT"
"$PYEXEC" -m uvicorn api.server:app --host 127.0.0.1 --port "$EVRP_API_PORT" &
API_PID=$!

echo "frontend -> http://127.0.0.1:$EVRP_UI_PORT"
cd frontend
if [ ! -d node_modules ]; then
  echo "Installing frontend dependencies (npm install)..."
  npm install
fi
export EVRP_API_PORT
npm run dev -- --port "$EVRP_UI_PORT"
