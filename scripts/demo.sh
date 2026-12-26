#!/usr/bin/env bash
# One-command demo launcher: OSRM + API + dashboard, detached.
#   scripts/demo.sh start | share | stop | status
# `share` also opens a public ngrok URL, protected by a password: EVRP_PASSWORD
# if set, else one generated here and kept in .demo/password. The UI is served from a production
# build, not the Vite dev server, so no project source is exposed.
# Only ever stops processes it started itself (PIDs in .demo/). OSRM is shared
# and left running.
set -euo pipefail
cd "$(dirname "$0")/.."

API_PORT="${EVRP_API_PORT:-8701}"
UI_PORT="${EVRP_UI_PORT:-8702}"
UI_HOST="${EVRP_UI_HOST:-127.0.0.1}"
RUN_DIR=.demo
OSRM_PROBE="http://127.0.0.1:5000/nearest/v1/driving/77.5946,12.9716"

up() { curl -sf -m 3 -o /dev/null "$1"; }
API_UP="http://127.0.0.1:$API_PORT/auth" # answers without a password
wait_for() { for _ in $(seq 60); do up "$1" && return 0; sleep 0.5; done; return 1; }
alive() { [ -f "$RUN_DIR/$1.pid" ] && kill -0 "$(cat "$RUN_DIR/$1.pid")" 2>/dev/null; }

launch() { # name, command...
  local name=$1; shift
  setsid "$@" >"$RUN_DIR/$name.log" 2>&1 </dev/null &
  echo $! >"$RUN_DIR/$name.pid"
}

stop_all() {
  for name in ngrok ui api; do
    if alive "$name"; then
      kill -- "-$(cat "$RUN_DIR/$name.pid")" && echo "stopped $name"
    fi
    rm -f "$RUN_DIR/$name.pid"
  done
}

public_url() { grep -oE 'url=https://[^ ]+' "$RUN_DIR/ngrok.log" | tail -1 | cut -c5-; }

share() {
  mkdir -p "$RUN_DIR"
  if [ -z "${EVRP_PASSWORD:-}" ]; then
    [ -s "$RUN_DIR/password" ] || (umask 077; .venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(9))' >"$RUN_DIR/password")
    EVRP_PASSWORD="$(cat "$RUN_DIR/password")"
  fi
  export EVRP_PASSWORD
  # A server started for local use asks for no password: restart it with one.
  if alive api && [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API_PORT/instances")" != 401 ]; then stop_all; fi
  start
  alive ngrok && return 0
  launch ngrok ngrok http "$UI_PORT" --host-header=rewrite --log=stdout --log-format=logfmt
  for _ in $(seq 30); do [ -n "$(public_url || true)" ] && break; sleep 0.5; done
  if [ -z "$(public_url || true)" ]; then echo "ngrok failed:"; tail -5 "$RUN_DIR/ngrok.log"; exit 1; fi
  echo "Public     $(public_url)"
  echo "Password   $EVRP_PASSWORD"
}

status() {
  up "$OSRM_PROBE" && echo "OSRM       up" || echo "OSRM       DOWN (map road shapes only)"
  up "$API_UP" && echo "API        up" || echo "API        DOWN"
  up "http://127.0.0.1:$UI_PORT/" && echo "Dashboard  up  http://127.0.0.1:$UI_PORT" || echo "Dashboard  DOWN"
  if alive ngrok; then echo "Public     $(public_url)"; fi
}

start() {
  mkdir -p "$RUN_DIR"
  if alive api && alive ui; then echo "already running"; status; return; fi
  stop_all
  for port in "$API_PORT" "$UI_PORT"; do
    if ss -ltnH "sport = :$port" | grep -q .; then
      echo "ERROR: port $port is used by another program." >&2
      echo "Retry with: EVRP_API_PORT=8711 EVRP_UI_PORT=8712 $0 start" >&2
      exit 1
    fi
  done
  up "$OSRM_PROBE" || docker start evrp-osrm >/dev/null || echo "WARNING: OSRM not started" >&2

  launch api .venv/bin/python -m uvicorn api.server:app --host 127.0.0.1 --port "$API_PORT"
  export EVRP_API_PORT="$API_PORT"
  npm --prefix frontend run build >"$RUN_DIR/build.log" 2>&1 || { tail -20 "$RUN_DIR/build.log"; stop_all; exit 1; }
  launch ui npm --prefix frontend run preview -- --host "$UI_HOST" --port "$UI_PORT" --strictPort

  wait_for "$API_UP" || { echo "API failed:"; tail -20 "$RUN_DIR/api.log"; stop_all; exit 1; }
  wait_for "http://127.0.0.1:$UI_PORT/" || { echo "UI failed:"; tail -20 "$RUN_DIR/ui.log"; stop_all; exit 1; }
  status
}

case "${1:-}" in
  start) start ;;
  share) share ;;
  stop) stop_all ;;
  status) status ;;
  *) echo "usage: $0 start|share|stop|status" >&2; exit 2 ;;
esac
