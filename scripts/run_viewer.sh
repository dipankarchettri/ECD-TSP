#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && source .env && set +a

PORT="${EVRP_UI_PORT:-8703}"

if ! python3 -c "
import socket, sys
s = socket.socket()
try:
    s.bind(('127.0.0.1', ${PORT}))
except OSError:
    print(f'ERROR: port ${PORT} already in use', file=sys.stderr)
    sys.exit(1)
finally:
    s.close()
"; then
    exit 1
fi

exec .venv/bin/streamlit run src/evrp/viz/viewer.py \
    --server.port "${PORT}" \
    --server.address 127.0.0.1
