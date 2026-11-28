#!/usr/bin/env bash
# bench/sass_count.sh —— 数某个 kernel 的 SASS 指令数，并折算每权重指令数
#
# 用法：
#   ./bench/sass_count.sh <cubin|exe|o> <kernel 名(可只给片段)> <权重元素数>
#   例：./bench/sass_count.sh build/gemv.cubin gemv_q5k 1048576
#
# 输出（固定一行，便于脚本抓）：
#   kernel=gemv_q5k instrs=3104 weights=1048576 instr_per_weight=0.00
#
# 先编出 sm_60 的 cubin（P100 = GP100 = sm_60，不要用 sm_61/70，也别指望 CUDA 13）：
#   nvcc -arch=sm_60 -cubin -o build/gemv.cubin kernels/gemv.cu
#   # 想让 kernel 名可读、不想要 mangled 名，就用 C 链接：
#   nvcc -arch=sm_60 -cubin -Xptxas -O3 -o build/gemv.cubin kernels/gemv.cu
#   # 查有哪些 kernel：
#   cuobjdump -symbols build/gemv.cubin | grep 'STT_FUNC'
#
# kernel 名说明：cuobjdump 打印的是 mangled 名（如 _Z8gemv_q5kPKfPfi），
# 本脚本按"包含匹配"处理，所以传 mangled 片段或 demangle 后的部分都能命中；
# 命中多个 kernel 时会求和并在 stderr 打一行警告。

set -euo pipefail

usage() {
  sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
  exit 3
}

[ $# -eq 3 ] || usage
TARGET=$1
KERNEL=$2
WEIGHTS=$3

case "$WEIGHTS" in
  ''|*[!0-9]*) echo "错误：权重元素数必须是非负整数，收到 '$WEIGHTS'" >&2; exit 3 ;;
esac
if [ "$WEIGHTS" -le 0 ]; then
  echo "错误：权重元素数必须大于 0，收到 '$WEIGHTS'" >&2; exit 3
fi
if [ ! -f "$TARGET" ]; then
  echo "错误：找不到目标文件 '$TARGET'（先 nvcc -arch=sm_60 -cubin 编出来）" >&2
  exit 3
fi

# cuobjdump 定位：优先 PATH，其次 $CUDA_PATH/bin
CUOBJDUMP=""
if command -v cuobjdump >/dev/null 2>&1; then
  CUOBJDUMP=$(command -v cuobjdump)
elif [ -n "${CUDA_PATH:-}" ] && [ -x "$CUDA_PATH/bin/cuobjdump" ]; then
  CUOBJDUMP="$CUDA_PATH/bin/cuobjdump"
else
  echo "错误：找不到 cuobjdump。把 CUDA 的 bin 目录加进 PATH，或设置 CUDA_PATH。" >&2
  echo "      已尝试：\$PATH、\${CUDA_PATH:-<未设置>}/bin" >&2
  exit 3
fi

if ! DUMP=$("$CUOBJDUMP" -sass "$TARGET" 2>&1); then
  echo "错误：cuobjdump -sass 执行失败：" >&2
  printf '%s\n' "$DUMP" >&2
  exit 3
fi

# 按 Function 分段，命中片段后才开始数 "/*xxxx*/  指令 ;" 这种行
COUNT=$(printf '%s\n' "$DUMP" | awk -v k="$KERNEL" '
  /Function[[:space:]]*:/ {
    name = $0; sub(/^.*Function[[:space:]]*:[[:space:]]*/, "", name); sub(/[[:space:]]+$/, "", name)
    hits[name]++; inside = (index(name, k) > 0); matched++
    next
  }
  inside && /^[[:space:]]*\/\*[0-9a-fA-F]+\*\// { n++ }
  END { printf "%d %d\n", n + 0, matched + 0 }
')
INTRS=${COUNT%% *}
NHIT=${COUNT##* }

if [ "$NHIT" -eq 0 ]; then
  echo "错误：在 '$TARGET' 里没找到包含 '$KERNEL' 的 kernel。" >&2
  echo "      现有 kernel：" >&2
  printf '%s\n' "$DUMP" | grep 'Function[[:space:]]*:' | sed 's/.*Function[[:space:]]*:[[:space:]]*/        /' >&2 || true
  echo "      提示：cuobjdump 里是 mangled 名，可传片段，或先 cuobjdump -symbols 查。" >&2
  exit 4
fi
if [ "$NHIT" -gt 1 ]; then
  echo "警告：有 $NHIT 个 kernel 名包含 '$KERNEL'，指令数为它们的总和。" >&2
fi
if [ "$INTRS" -eq 0 ]; then
  echo "错误：命中 kernel 但没数到 SASS 指令（该函数可能是 .nv.constant 或空壳）。" >&2
  exit 4
fi

awk -v k="$KERNEL" -v i="$INTRS" -v w="$WEIGHTS" \
  'BEGIN { printf "kernel=%s instrs=%d weights=%d instr_per_weight=%.2f\n", k, i, w, i / w }'
