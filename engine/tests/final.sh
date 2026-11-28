#!/bin/bash
cd /home/yu/orith-bench/engine || exit 1
G=/home/yu/models/ornith35b/ornith-q4.gguf
echo "=== logits mode (E1 tokenizer, with bos as main.c default)"
./bin/ornith-run "$G" 'The capital of France is' 0 2>&1 | grep -E 'prompt_ids|top[0-4]|ms/tok'
echo "=== logits mode, no bos"
ORNITH_NOBOS=1 ./bin/ornith-run "$G" 'The capital of France is' 0 2>&1 | grep -E 'prompt_ids|top[0-4]'
echo "=== gen 16 tok"
ORNITH_NOBOS=1 ./bin/ornith-run "$G" 'The capital of France is' 16 2>&1 | tail -4
echo "=== gen 16 tok, code prompt"
ORNITH_NOBOS=1 ./bin/ornith-run "$G" 'def fibonacci(n):' 16 2>&1 | tail -3
