#!/bin/bash
# P5: official 512-token oracle golden, AR prefill path, c2 + c3 only.
#
#   -ngl 0            CPU, same device class as our engine
#   -b 2 -ub 1        AR prefill path (-b 1 crashes llama-server at load)
#   --n-predict 512   L3 gate length
#   --n-steps 0       record top-5 at EVERY step (contract sec.8.3)
#
# Port 8110 only. 8080 is production (strata): never touched here.
set -u
DIR=${DIR:-/home/yu/orith-bench/w2}
cd "$DIR" || exit 1

OUT=${OUT:-$DIR/golden-ar-512.jsonl}
LOG=${LOG:-$DIR/llama-server-ar512.log}

# only ever kill a server that we can see serving on 8110
pkill -f 'llama-server .*--port 8110' 2>/dev/null
sleep 2

echo "== preconditions =="
echo -n "8110 before: "; curl -s -m 2 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8110/health || echo down
echo -n "8080 (strata, do not touch): "; curl -s -m 3 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health || echo "(no answer)"

python3 golden_fetch.py \
    --out "$OUT" \
    --ngl 0 --ctx 4096 --threads 8 \
    --n-predict 512 --n-steps 0 \
    --batch 2 --ubatch 1 \
    --cases c2,c3 \
    --no-server-stop \
    --log "$LOG"
RC=$?

echo "== shutting down our own 8110 server =="
pkill -f 'llama-server .*--port 8110' 2>/dev/null
sleep 3
echo -n "8110 after: "; curl -s -m 2 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8110/health || echo "down (good)"
echo -n "8080 after (must still be up): "; curl -s -m 3 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health || echo "(no answer)"
wc -l "$OUT" 2>/dev/null
exit "$RC"
