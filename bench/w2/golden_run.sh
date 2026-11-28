#!/bin/bash
# W2 oracle: one command => start llama-server, pull golden, stop server, summary.
#
#   ./golden_run.sh                 # GPU (ngl=99), full 512-token golden
#   NGL=0 N_PREDICT=8 ./golden_run.sh   # CPU smoke, tiny golden
#
# HARD RULES: port 8110 only (8080 is production/strata), no sudo, no systemctl,
# never touch the strata service or its GPUs beyond what the Router window allows.
set -u

DIR=${DIR:-/home/yu/orith-bench/w2}
PY=${PY:-python3}
NGL=${NGL:-99}
N_PREDICT=${N_PREDICT:-512}
CTX=${CTX:-4096}
THREADS=${THREADS:-8}
TAG=${TAG:-}
OUT=${OUT:-}
LOG=${LOG:-$DIR/llama-server.log}

mkdir -p "$DIR"
cd "$DIR" || exit 1

if [ -z "$OUT" ]; then
  if [ "$NGL" = "0" ]; then OUT="$DIR/golden-llamacpp-cpu-n${N_PREDICT}${TAG}.jsonl"
  else OUT="$DIR/golden-llamacpp.jsonl"; fi
fi

echo "== w2 golden == "
echo "out       : $OUT"
echo "ngl       : $NGL   ctx: $CTX   threads: $THREADS   n_predict: $N_PREDICT"
echo "server log: $LOG"

# refuse to run if something is already listening on 8110 that we did not start
if curl -s -m 2 "http://127.0.0.1:8110/health" >/dev/null 2>&1; then
  echo "NOTE: a llama-server is already answering on 8110, it will be reused and left running."
  REUSE=1
else
  REUSE=0
fi

if [ "$REUSE" = "1" ]; then
  "$PY" golden_fetch.py --out "$OUT" --ngl "$NGL" --ctx "$CTX" \
      --threads "$THREADS" --n-predict "$N_PREDICT" --log "$LOG" \
      --no-server-start --no-server-stop --selfcheck
  RC=$?
else
  "$PY" golden_fetch.py --out "$OUT" --ngl "$NGL" --ctx "$CTX" \
      --threads "$THREADS" --n-predict "$N_PREDICT" --log "$LOG" --selfcheck
  RC=$?
fi

echo "== post-run check =="
if curl -s -m 2 "http://127.0.0.1:8110/health" >/dev/null 2>&1; then
  echo "WARNING: something still answers on 8110"
else
  echo "port 8110 free"
fi
echo "production 8080 untouched by this script:"
curl -s -m 3 -o /dev/null -w "  http://127.0.0.1:8080/health -> %{http_code}\n" \
    "http://127.0.0.1:8080/health" || echo "  (8080 not answering, not our business)"

echo "== lines in golden =="
wc -l "$OUT" 2>/dev/null
exit "$RC"

