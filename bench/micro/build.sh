#!/usr/bin/env bash
# W1-R build script.  Compiling and disassembling need NO GPU.
# The timer (./bench) needs a GPU -- run it only in a Router-approved window
# (see W1-runbook.md).
set -euo pipefail
cd "$(dirname "$0")"

NVCC=/usr/local/cuda-12.9/bin/nvcc
CUOBJ=/usr/local/cuda-12.9/bin/cuobjdump
ARCH=sm_60

echo "== nvcc: $($NVCC --version | tail -1)"

# 1) cubin only -- used for the SASS instruction counts (no GPU involved)
#    -Xptxas -v  -> per-kernel registers / static shared / spills
#    instantiations: variant 0 (I2F) and variant 1 (MAGIC), R = 1/2/4/8 each
$NVCC -cubin -arch=$ARCH -O3 -lineinfo -Xptxas -v -o q4k_gemv.cubin q4k_gemv.cu 2>&1 \
  | sed -e 's/^/   /'
echo "== built q4k_gemv.cubin"

# 2) benchmark binary -- DO NOT RUN unless the Router has opened a GPU window
$NVCC -O3 -arch=$ARCH -Xptxas -v -o bench bench.cu q4k_gemv.cu 2>&1 | sed -e 's/^/   /'
echo "== built bench  (needs GPU to run -- wait for the Router window)"

# 3) SASS dump + per-kernel listing
$CUOBJ -sass q4k_gemv.cubin > q4k_gemv.sass
echo "== wrote q4k_gemv.sass"
grep -n 'Function :' q4k_gemv.sass

# 4) instruction counts per kernel  ->  k = total_instructions / (64 * R)
#    (each lane handles 64 weights per row = 8 blocks x 8 weights, so a warp
#     handling R rows moves 64*R weights per lane)
echo "== instruction counts (k = instr / (64*R))"
if command -v python3 >/dev/null 2>&1; then
python3 - <<'PY'
import re
txt = open('q4k_gemv.sass').read()
for chunk in re.split(r'\t\tFunction : ', txt)[1:]:
    name = chunk.split('\n')[0].strip()
    body = chunk
    n = len(re.findall(r'/\*[0-9a-f]{4,}\*/', body))
    m = re.search(r'q4k_gemv_rIL\w*?(\d)EE', name) or re.search(r'(\d)EE', name)
    R = int(m.group(1)) if m else 0
    k = (n / (64.0 * R)) if R else 0.0
    print(f"   {name:70s} instr={n:4d}  R={R}  k_total={k:.3f}")
PY
else
  echo "   (no python3; use: $CUOBJ -sass ... | grep -c)"
fi
