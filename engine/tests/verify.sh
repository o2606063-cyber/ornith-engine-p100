#!/bin/bash
# Independent verification of the engine binaries. ASCII only.
cd /home/yu/orith-bench/engine || exit 1
GGUF=/home/yu/models/ornith35b/ornith-q4.gguf
PROMPT="The capital of France is"

echo "=== ornith-run  with E2 stub tokenizer ==="
timeout 300 ./bin/ornith-run "$GGUF" "$PROMPT" 12 > /tmp/g1.txt 2>&1
echo "exit=$?"
grep -v "  top" /tmp/g1.txt | tail -12

echo
echo "=== ornith-run2 with E1 tokenizer ==="
timeout 300 ./bin/ornith-run2 "$GGUF" "$PROMPT" 12 > /tmp/g2.txt 2>&1
echo "exit=$?"
grep -v "  top" /tmp/g2.txt | tail -12

echo
echo "=== E1 inspect: tokenize counts ==="
./bin/ornith-inspect "$GGUF" 2>&1 | grep -E "roundtrip|tokens=" | head -10
