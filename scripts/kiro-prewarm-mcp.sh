#!/usr/bin/env bash
# kiro-prewarm-mcp.sh — Pre-start all MCP servers in parallel so first
# Codex prompt doesn't pay the cold-start tax.
#
# Each server starts, responds to MCP initialize handshake, then exits.
# This loads Python imports, npm packages, etc. into OS page cache so
# the *next* startup (when Codex actually launches them) is fast.
#
# Run from kiro-bootstrap.sh after gateway is up. Logs to /tmp/kiro-prewarm.log.

set -u
LOG=/tmp/kiro-prewarm.log
echo "[$(date -Iseconds)] prewarm starting" >>"$LOG"

handshake() {
  local name="$1"; shift
  local cmd=("$@")
  local t0 t1
  t0=$(date +%s)
  # Send minimal MCP initialize, read first response, then SIGTERM.
  python3 - "$name" "${cmd[@]}" <<'PY' 2>>"$LOG"
import sys, json, subprocess, time, signal
name = sys.argv[1]
cmd  = sys.argv[2:]
t0 = time.time()
try:
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    p.stdin.write((json.dumps({
        "jsonrpc":"2.0","id":1,"method":"initialize","params":{
            "protocolVersion":"2024-11-05","capabilities":{},
            "clientInfo":{"name":"prewarm","version":"0"}}})+"\n").encode())
    p.stdin.flush()
    line = p.stdout.readline()
    elapsed = time.time() - t0
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=2)
    except subprocess.TimeoutExpired:
        p.kill()
    ok = bool(line)
    print(f"  {'OK' if ok else 'FAIL':4} {name:12s} init={elapsed:.2f}s", file=sys.stderr)
except Exception as e:
    print(f"  ERR  {name:12s} {e}", file=sys.stderr)
PY
}

# Spawn each handshake in background so all MCPs warm in parallel.
declare -a SERVERS=(
  "pd        /workspaces/codespaces-blank/security-mcp/bin/pd-mcp"
  "recon     /workspaces/codespaces-blank/security-mcp/bin/recon-mcp"
  "sast      /workspaces/codespaces-blank/security-mcp/bin/sast-mcp"
  "webapp    /workspaces/codespaces-blank/security-mcp/bin/webapp-mcp"
  "zap       /workspaces/codespaces-blank/security-mcp/bin/zap-mcp"
  "analyze   /workspaces/codespaces-blank/security-mcp/bin/analyze-mcp"
  "findings  /workspaces/codespaces-blank/security-mcp/bin/findings-mcp"
)

for spec in "${SERVERS[@]}"; do
  set -- $spec
  name="$1"; shift
  ( handshake "$name" "$@" ) &
done
# npx servers — fire-and-forget npx warm so the cache is populated.
( handshake "playwright" npx -y @playwright/mcp@latest ) &
( handshake "context7"   npx -y @upstash/context7-mcp ) &

wait
echo "[$(date -Iseconds)] prewarm done" >>"$LOG"
