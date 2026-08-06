#!/usr/bin/env bash
set -euo pipefail

# Simple runner: starts API (uvicorn) and frontend (npm run dev) with ports
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EVRP_API_PORT=${EVRP_API_PORT:-8701}
EVRP_UI_PORT=${EVRP_UI_PORT:-8702}

check_port() {
  local port=$1
  if ss -ltn "sport = :$port" | grep -q LISTEN; then
    echo "Port $port is already in use. Please free it and retry." >&2
    exit 1
  fi
}

check_port "$EVRP_API_PORT"
check_port "$EVRP_UI_PORT"

echo "Starting API on 127.0.0.1:$EVRP_API_PORT"
# Prefer python3 but fall back to python if available
PYEXEC=python3
if ! command -v "$PYEXEC" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYEXEC=python
  else
    echo "Python is not available. Please install Python 3 or activate a virtualenv." >&2
    exit 1
  fi
fi

"$PYEXEC" -m uvicorn api.server:app --host 127.0.0.1 --port "$EVRP_API_PORT" &
API_PID=$!

echo "Starting frontend dev server on 127.0.0.1:$EVRP_UI_PORT"
cd frontend
if [ ! -d node_modules ]; then
  echo "Installing frontend dependencies (npm install)..."
  npm install
fi
export EVRP_API_PORT
npm run dev -- --port "$EVRP_UI_PORT"

echo "Shutting down API ($API_PID)"
kill "$API_PID" || true
