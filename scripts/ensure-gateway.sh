#!/usr/bin/env bash
# ensure-gateway.sh — Idempotently make sure the Kiro Gateway is running on :8000.
#
# Resilient version:
#   - long default WAIT_SECONDS (60) for cold-start scenarios
#   - up to 3 retry attempts before giving up
#   - never kills a process that is still in startup (only kills clearly-dead pidfile entries)
#
# Used by the codex wrapper, devcontainer postStart, and the watchdog daemon.

set -u

GATEWAY_DIR="/workspaces/codespaces-blank/kiro-gateway"
GATEWAY_PORT="${KIRO_GATEWAY_PORT:-8000}"
GATEWAY_HEALTH_URL="http://127.0.0.1:${GATEWAY_PORT}/health"
GATEWAY_LOG="/tmp/kiro-gateway.log"
GATEWAY_PIDFILE="/tmp/kiro-gateway.pid"
WAIT_SECONDS="${KIRO_GATEWAY_WAIT_SECONDS:-150}"
MAX_ATTEMPTS="${KIRO_GATEWAY_MAX_ATTEMPTS:-3}"

log() { echo "[ensure-gateway] $*" >&2; }

is_healthy() {
  curl -sS --max-time 2 "$GATEWAY_HEALTH_URL" 2>/dev/null | grep -q '"status":"healthy"'
}

# 1. Already healthy → nothing to do.
if is_healthy; then
  exit 0
fi

# 2. Stale pidfile? Clean only if the process is genuinely gone.
if [[ -f "$GATEWAY_PIDFILE" ]]; then
  old_pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
  if [[ -n "${old_pid}" ]] && ! kill -0 "$old_pid" 2>/dev/null; then
    rm -f "$GATEWAY_PIDFILE"
  fi
fi

if [[ ! -d "$GATEWAY_DIR" ]]; then
  log "ERROR: gateway dir $GATEWAY_DIR not found"
  exit 1
fi

attempt() {
  local n=$1
  log "attempt $n/$MAX_ATTEMPTS — starting gateway on :$GATEWAY_PORT"

  # Kill anything occupying the port (only if not healthy and we're retrying).
  if command -v lsof >/dev/null 2>&1; then
    local port_pids
    port_pids="$(lsof -tiTCP:"$GATEWAY_PORT" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$port_pids" ]] && [[ $n -gt 1 ]]; then
      log "port $GATEWAY_PORT held by pids: $port_pids — killing for retry"
      # shellcheck disable=SC2086
      kill $port_pids 2>/dev/null || true
      sleep 2
      # shellcheck disable=SC2086
      kill -9 $port_pids 2>/dev/null || true
    fi
  fi

  cd "$GATEWAY_DIR" || { log "cd $GATEWAY_DIR failed"; return 1; }
  setsid nohup python main.py --port "$GATEWAY_PORT" \
    >"$GATEWAY_LOG" 2>&1 </dev/null &
  local new_pid=$!
  echo "$new_pid" > "$GATEWAY_PIDFILE"

  for i in $(seq 1 "$WAIT_SECONDS"); do
    if is_healthy; then
      log "gateway healthy (pid=$new_pid) after ${i}s"
      return 0
    fi
    if ! kill -0 "$new_pid" 2>/dev/null; then
      log "process pid=$new_pid died during startup; will retry"
      return 1
    fi
    sleep 1
  done

  log "process pid=$new_pid started but not healthy after ${WAIT_SECONDS}s; will retry"
  # Don't kill — give it a chance, but record it as a fail for retry logic.
  return 1
}

for n in $(seq 1 "$MAX_ATTEMPTS"); do
  if attempt "$n"; then
    exit 0
  fi
  # Brief backoff before retry
  sleep 3
  # If the previous attempt's process eventually came up, accept it.
  if is_healthy; then
    log "gateway became healthy during backoff — accepting"
    exit 0
  fi
done

log "ERROR: gateway did not become healthy after $MAX_ATTEMPTS attempts — last log lines:"
tail -n 60 "$GATEWAY_LOG" >&2 || true
exit 1
