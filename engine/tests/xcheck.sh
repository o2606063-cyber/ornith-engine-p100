#!/bin/bash
cd /home/yu/orith-bench/engine || exit 1
G=/home/yu/models/ornith35b/ornith-q4.gguf
./bin/xrow_e1 "$G" 2>/dev/null > /tmp/e1.txt
./bin/xrow_ref "$G" 2>/dev/null > /tmp/ref.txt
echo "--- E1 dequant.c"
cat /tmp/e1.txt
echo "--- my ref_impl.c"
cat /tmp/ref.txt
echo "--- diff"
if diff -q /tmp/e1.txt /tmp/ref.txt >/dev/null; then echo "IDENTICAL"; else diff /tmp/e1.txt /tmp/ref.txt; fi
