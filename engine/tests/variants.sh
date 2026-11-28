#!/bin/bash
cd /home/yu/orith-bench/engine || exit 1
G=/home/yu/models/ornith35b/ornith-q4.gguf
run() {
  echo "=== [$*]"
  env "$@" ./bin/ornith-run $G 'The capital of France is' 0 2>&1 | grep -E 'top[0-3]:'
}
run DUMMY=1
run ORNITH_OTRANS=1
run ORNITH_CONVREV=1
run ORNITH_KINTERLEAVE=1
