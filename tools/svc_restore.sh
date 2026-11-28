#!/bin/bash
# =============================================================================
# tools/svc_restore.sh -- close the maintenance window: bring 8080 back up
#
# Uses exactly the unit's ExecStart argv, run as the owner user (no systemctl
# possible, see STATE 8.2):
#   strata serve --profile /home/yu/profiles/abl_iq2xs.json --host 0.0.0.0 --port 8080
#
# STRATA_DROP_CACHE_ON_EXIT=1 lets it release model-file page cache on exit
# (strata's own log recommends this; avoids the "free shows no memory" illusion).
#
# Success requires THREE signals at once. A single curl once produced a false
# positive and we declared a dead service healthy:
#   1) /v1/models returns 200 AND body contains "loaded"
#   2) ss shows a listener on :8080
#   3) P100 memory.used climbs back above 10240 MiB
# ASCII ONLY -- transferred through a pipe that drops non-ASCII.
# =============================================================================
set -u
STRATA=/home/yu/.local/bin/strata
PROFILE=/home/yu/profiles/abl_iq2xs.json
LOG=/home/yu/profiles/abl_iq2xs-engine.log
PORT=8080
BODY=/tmp/.restore_body

check() {
  local code loaded listen vram
  code=$(curl -s -m 5 -o "$BODY" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || echo 000)
  loaded=$(grep -c 'loaded' "$BODY" 2>/dev/null || echo 0)
  listen=$(ss -ltn 2>/dev/null | grep -c ":$PORT " || true)
  vram=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==1{print $2}' | tr -d ' ')
  echo "  signals: http=$code loaded=$loaded listen=${listen:-0} GPU1_vram=${vram:-0}MiB"
  [ "$code" = "200" ] && [ "${loaded:-0}" -ge 1 ] && [ "${listen:-0}" -ge 1 ] && [ "${vram:-0}" -gt 10240 ]
}

echo "=== restore $(date -Is) ==="
echo "precheck:"
if check; then echo "already serving on all three signals, nothing to do"; exit 0; fi

echo
echo "=== launching strata (same argv as unit ExecStart, unsupervised) ==="
cd /home/yu || exit 1
STRATA_DROP_CACHE_ON_EXIT=1 nohup "$STRATA" serve \
    --profile "$PROFILE" --host 0.0.0.0 --port "$PORT" >> "$LOG" 2>&1 &
NEWPID=$!
echo "pid=$NEWPID"

for i in $(seq 1 90); do
  sleep 5
  if check; then
    echo
    echo "READY after $((i*5))s (pid=$NEWPID)"
    echo "WINDOW=CLOSED  all three signals hold"
    echo
    echo "NOTE: 8080 now runs OUTSIDE systemd (unit shows inactive)."
    echo "      To hand it back to systemd (needs root, manual):"
    echo "        pkill -f 'abl_iq2xs.json' && sudo systemctl restart strata-iq2xs"
    exit 0
  fi
  [ $((i % 6)) -eq 0 ] && echo "[$((i*5))s] loading..."
  if ! kill -0 "$NEWPID" 2>/dev/null; then
    echo "ERROR: process exited early; tail of log:"; tail -15 "$LOG"; exit 1
  fi
done
echo "TIMEOUT 450s; tail of log:"; tail -15 "$LOG"; exit 1
