#!/bin/bash
cd /home/yu/orith-bench/engine || exit 1
G=/home/yu/models/ornith35b/ornith-q4.gguf
echo "--- A: capital of France, 16 tok, no bos"
ORNITH_NOBOS=1 ./bin/ornith-run $G 'The capital of France is' 16 2>&1 | tail -4
echo "--- B: python prompt, 16 tok"
ORNITH_NOBOS=1 ./bin/ornith-run $G 'def fibonacci(n):' 16 2>&1 | tail -4
echo "--- C: qa prompt, 24 tok"
ORNITH_NOBOS=1 ./bin/ornith-run $G 'Q: What is the capital of France?
A:' 24 2>&1 | tail -4
