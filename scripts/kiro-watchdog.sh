#!/usr/bin/env bash
# kiro-watchdog.sh — runs in background, restarts gateway if it ever falls over.
#
# Spawned by kiro-bootstrap.sh. Logs to /tmp/kiro-watchdog.log.
# Self-terminates after 24h (will be respawned at next codespace start).

set -u
LOG=/tmp/kiro-watchdog.log
PIDFILE=/tmp/kiro-watchdog.pid
HEALTH_URL="http://127.0.0.1:${KIRO_GATEWAY_PORT:-8000}/health"
ENSURE=/workspaces/codespaces-blank/kiro-gateway/scripts/ensure-gateway.sh
INTERVAL="${KIRO_WATCHDOG_INTERVAL:-30}"   # seconds between checks
MAX_LIFETIME="${KIRO_WATCHDOG_LIFETIME:-86400}"  # 24h

# Single-instance guard
if [[ -f "$PIDFILE" ]]; then
  old="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$old" ]] && kill -0 "$old" 2>/dev/null; then
    echo "[$(date -Iseconds)] watchdog already running pid=$old — exiting" >>"$LOG"
    exit 0
  fi
fi
echo $$ > "$PIDFILE"
echo "[$(date -Iseconds)] watchdog started pid=$$ interval=${INTERVAL}s lifetime=${MAX_LIFETIME}s" >>"$LOG"

start_time=$(date +%s)
# Track how many log lines we've already scanned for auth errors, so we only
# ever react to NEW errors (never stale ones still sitting in the log tail).
GW_LOG=/tmp/kiro-gateway.log
AUTH_SCAN_POS=$(wc -l < "$GW_LOG" 2>/dev/null | tr -d " \n"); AUTH_SCAN_POS=${AUTH_SCAN_POS:-0}

# health_ok: probe /health with retries. A busy gateway that is streaming a
# large response can miss a single health ping — so we retry a few times before
# declaring it dead. This prevents the watchdog from killing a live stream.
health_ok() {
  local tries=0
  while [[ $tries -lt 4 ]]; do
    if curl -sS --max-time 5 "$HEALTH_URL" 2>/dev/null | grep -q '"status":"healthy"'; then
      return 0
    fi
    tries=$((tries + 1))
    sleep 2
  done
  return 1
}

while true; do
  now=$(date +%s)
  if [[ $((now - start_time)) -gt $MAX_LIFETIME ]]; then
    echo "[$(date -Iseconds)] watchdog hit max lifetime — exiting" >>"$LOG"
    rm -f "$PIDFILE"
    exit 0
  fi

  # Check 1: gateway alive at all (with retries — don't kill a busy/streaming server)
  if ! health_ok; then
    echo "[$(date -Iseconds)] gateway not healthy after retries — invoking ensure-gateway" >>"$LOG"
    "$ENSURE" >>"$LOG" 2>&1 || \
      echo "[$(date -Iseconds)] ensure-gateway returned non-zero" >>"$LOG"
  fi

  # NOTE: We intentionally DO NOT restart the gateway on auth/token errors.
  #
  # kiro-cli and the gateway share a single AWS SSO OIDC refresh_token. A refresh
  # is a one-time operation (AWS invalidates the old refresh_token on use), so when
  # both processes try to refresh, one always loses with `400 invalid_grant`.
  # This is EXPECTED and HARMLESS: the gateway's get_access_token() degrades
  # gracefully — it re-reads the fresh access_token that kiro-cli persists to
  # SQLite and keeps serving requests. Verified: gateway returns HTTP 200 even
  # while invalid_grant warnings appear in the log.
  #
  # Restarting on those warnings was actively harmful — it tore down in-flight
  # client streams ("stream disconnected before completion") every few minutes.
  # The health check above is the single source of truth: restart ONLY if the
  # gateway is genuinely down.

  sleep "$INTERVAL"
done
