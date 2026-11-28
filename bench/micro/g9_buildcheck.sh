#!/usr/bin/env bash
# G9: strict build check -- no GPU needed.  Prints BUILD_RC.
set -uo pipefail
cd /home/yu/orith-bench/engine/cuda || exit 2
touch matvec.cu
make -s all > /tmp/g9_make.log 2>&1
rc=$?
grep -E 'error|Error' /tmp/g9_make.log | head -5
echo "BUILD_RC=$rc"
ls -l --time-style=+%H:%M:%S bin/gpu-selftest obj/matvec.cubin matvec.cu
echo "--- q6k/q4k R=8 NB=8 ---"
python3 sass_k.py /usr/local/cuda-12.9/bin/cuobjdump obj/matvec.cubin | grep -E 'R=8 NB=8'
