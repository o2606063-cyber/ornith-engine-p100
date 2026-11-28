#!/bin/bash
# FINAL independent verification of the milestone. ASCII only.
cd /home/yu/orith-bench/engine || exit 1
GGUF=/home/yu/models/ornith35b/ornith-q4.gguf
PROMPT="The capital of France is"

echo "=== rebuild from current sources ==="
gcc -O2 -fopenmp -Iinclude src/model.c src/forward.c src/sampling.c src/main.c \
    src/gguf.c src/dequant.c src/tokenizer.c -o bin/ornith-run -lm 2>&1 | tail -5
echo "build exit=$?"
ls -la --time-style=+%H:%M bin/ornith-run

echo
echo "=== tokenizer: prompt should be 5 ids 760 6511 314 9338 369 ==="
./bin/ornith-inspect "$GGUF" --tokenize "$PROMPT" 0 2>&1 | tail -3

echo
echo "=== generate on the milestone prompt ==="
timeout 300 ./bin/ornith-run "$GGUF" "$PROMPT" 14 > /tmp/gf.txt 2>&1
echo "exit=$?"
grep -E "prompt=|^The|^*[A-Za-z].*[a-z]{3}|ids:|ms/token|tok/s" /tmp/gf.txt | head -8
echo "--- top1..top3 of first step ---"
grep -E "  top[123]:" /tmp/gf.txt | head -3

echo
echo "=== code prompt ==="
timeout 300 ./bin/ornith-run "$GGUF" "def fibonacci(n):" 12 > /tmp/gf2.txt 2>&1
echo "exit=$?"
grep -v "  top" /tmp/gf2.txt | tail -6

echo
echo "=== f16 subnormal sanity (E1 own check) ==="
./bin/ornith-inspect "$GGUF" --dequant-check 2>&1 | tail -3
