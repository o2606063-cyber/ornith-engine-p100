#!/bin/bash
# =============================================================================
# bench/w0_run.sh -- W0 单配置执行器（每次只跑一种切分 × 一个深度）
#
# 部署位置：目标机 /home/yu/orith-bench/w0/w0_run.sh（由 bench/bench.sh 同步）
#
# 用法：w0_run.sh <layer|row|tensor> <depth> [reps] [prompt_tokens]
#   默认 reps=3 prompt=512
#   prompt=0 表示只测 decode（用于 128K：深度填充本身就贵，不再叠一次 pp512）
#
# 由 harness.py 包着跑（harness 在**目标机上**执行，见 bench/bench.sh 注释）：
#   bash bench/bench.sh w0_split_sweep \
#        "bash /home/yu/orith-bench/w0/w0_run.sh layer 16384" --timeout 900
#
# 红线：只用 GPU1/GPU2；不设 GGML_CUDA_P2P；不用 -ncmoe；不碰 8080。
# =============================================================================
set -u

SM=${1:?usage: w0_run.sh <layer|row|tensor> <depth> [reps] [prompt]}
DEPTH=${2:?usage: w0_run.sh <layer|row|tensor> <depth> [reps] [prompt]}
REPS=${3:-3}
PROMPT=${4:-512}

BIN=/home/yu/src/llama.cpp/build-multi/bin/llama-bench
MODEL=/home/yu/models/ornith35b/ornith-q4.gguf
MIN_FREE_MIB=15000

export CUDA_VISIBLE_DEVICES=1,2
export LC_ALL=C

# --- 前置自检：环境不对就直说，绝不产出一个"看着像数"的垃圾 -------------------
STATE=$(systemctl is-active strata-iq2xs 2>/dev/null || true)
if [ "$STATE" = "active" ]; then
  echo "PREFLIGHT_FAIL: strata-iq2xs active -- stop it first (it holds 37.9 GB VRAM)"
  exit 4
fi

for gpu in 1 2; do
  free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
         | awk -F', ' -v g="$gpu" '$1==g{print $2}' | tr -d ' ')
  if [ "${free:-0}" -lt "$MIN_FREE_MIB" ]; then
    echo "PREFLIGHT_FAIL: GPU$gpu free VRAM ${free:-0} MiB < $MIN_FREE_MIB MiB (strata not fully stopped?)"
    exit 4
  fi
done

echo "# w0_run: sm=$SM depth=$DEPTH reps=$REPS prompt=$PROMPT $(date -Is)"
exec "$BIN" -m "$MODEL" -ngl 99 -sm "$SM" -t 8 -r "$REPS" \
     -p "$PROMPT" -n 128 -d "$DEPTH" -o md
