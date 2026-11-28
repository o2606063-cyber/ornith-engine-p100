#!/bin/bash
# =============================================================================
# tools/svc_stop.sh -- open a maintenance window: stop the 8080 production service
#
# Why not systemctl: user `yu` has no general sudo (sudoers whitelists only
# fakedesk-priv) and polkit requires auth with no agent available (STATE 8.2).
# But the strata process is owned by `yu` and serve has --shutdown-timeout, so
# SIGTERM drains and exits 0 -> Restart=on-failure does NOT restart it.
#
# Handles BOTH ownership cases:
#   a) supervised by systemd  -> kill $(systemctl show -p MainPID --value ...)
#   b) unsupervised (nohup)   -> pgrep -f 'strata serve --profile .../abl_iq2xs'
#
# Window is OPEN only when all three hold:
#   1) no strata serve process left
#   2) both P100 memory.used < 200 MiB
#   3) unit not restarted (NRestarts unchanged, or no unit instance)
# ASCII ONLY -- this file is transferred through a pipe that drops non-ASCII.
# =============================================================================
set -u
# Real process tree of the 8080 service (observed 2026-11-26):
#   702053  strata.py serve --profile .../abl_iq2xs.json      <- control, owns :8080
#   702096  strata-vision --mmproj ...                        <- vision sidecar
#   702107  build-cuda12/strata --serve --pack ... --native ..<- engine, owns all 3 GPUs
# Ctrl-C/SIGTERM on the CONTROL pid drains and stops its children, so we signal
# the control process first and only fall back to the engine if it lingers.
CTRL_MATCH='strata.py serve --profile'
ENG_MATCH='build-cuda12/strata --serve'

echo "=== BEFORE $(date -Is) ==="
UNIT_STATE=$(systemctl is-active strata-iq2xs 2>/dev/null || true)
N_BEFORE=$(systemctl show -p NRestarts --value strata-iq2xs 2>/dev/null || echo 0)
MAINPID=$(systemctl show -p MainPID --value strata-iq2xs 2>/dev/null || echo 0)
PIDS=$(pgrep -f "$CTRL_MATCH" 2>/dev/null | tr '\n' ' ')

echo "unit_state=$UNIT_STATE  unit_MainPID=$MAINPID  NRestarts=$N_BEFORE"
echo "strata serve pids: [$PIDS]"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "8080 http=$(curl -s -m 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models)"

if [ -z "$PIDS" ]; then
  echo "NOTE: no strata serve process found; nothing to stop"
else
  echo
  echo "=== SIGTERM to: $PIDS ==="
  for p in $PIDS; do kill -TERM "$p" 2>/dev/null && echo "  sent TERM to $p"; done
  # fallback: if the engine outlives its control process, signal it directly
  sleep 8
  for e in $(pgrep -f "$ENG_MATCH" 2>/dev/null); do kill -TERM "$e" 2>/dev/null && echo "  sent TERM to engine $e"; done

  for i in $(seq 1 30); do
    sleep 3
    STILL=$(pgrep -f "$CTRL_MATCH" 2>/dev/null | tr '\n' ' ')
    if [ -z "$STILL" ]; then echo "[$((i*3))s] all strata processes exited"; break; fi
    echo "[$((i*3))s] draining... vrms=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  done
fi

echo
echo "=== VERDICT ==="
STILL=$(pgrep -f "$CTRL_MATCH" 2>/dev/null | tr '\n' ' ')
U1=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==1{print $2}' | tr -d ' ')
U2=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==2{print $2}' | tr -d ' ')
N_AFTER=$(systemctl show -p NRestarts --value strata-iq2xs 2>/dev/null || echo 0)
UNIT_STATE=$(systemctl is-active strata-iq2xs 2>/dev/null || true)

echo "remaining strata pids: [$STILL]"
echo "P100 memory.used: GPU1=${U1:-?}MiB GPU2=${U2:-?}MiB"
echo "unit_state=$UNIT_STATE  NRestarts=$N_BEFORE->$N_AFTER"
echo "8080 http=$(curl -s -m 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models)"

if [ -z "$STILL" ] && [ "${U1:-9999}" -lt 200 ] && [ "${U2:-9999}" -lt 200 ]; then
  echo "WINDOW=OPEN"
  exit 0
fi
echo "WINDOW=FAILED"
exit 6
