#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1
cd /home/yu/orith-bench/w1
for v in 0 1; do
  for r in 1 8; do
    printf "=== variant=%s R=%s ===\n" "$v" "$r"
    ./bench --rows 8 --variant "$v" --r "$r" 2>&1 | grep -E "config|check"
  done
done