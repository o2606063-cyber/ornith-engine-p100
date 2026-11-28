#!/bin/bash
# start llama-server on 127.0.0.1:8110 (CPU, ngl=0) for interface probing
set -u
BIN=/home/yu/src/llama.cpp/build-multi/bin/llama-server
MODEL=/home/yu/models/ornith35b/ornith-q4.gguf
DIR=/home/yu/orith-bench/w2
NGL=${NGL:-0}
PORT=8110
mkdir -p "$DIR"

if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "server already answering on $PORT"
  exit 0
fi

cd "$DIR"
nohup "$BIN" -m "$MODEL" -c 4096 -ngl "$NGL" -t 8 --host 127.0.0.1 --port "$PORT" \
  -np 1 --no-warmup >"$DIR/server.log" 2>&1 &
echo "pid=$! log=$DIR/server.log"

for i in $(seq 1 180); do
  if curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
    echo "healthy after ${i}s"
    exit 0
  fi
  sleep 1
done
echo "NOT HEALTHY within 180s; tail of log:"
tail -30 "$DIR/server.log"
exit 1
