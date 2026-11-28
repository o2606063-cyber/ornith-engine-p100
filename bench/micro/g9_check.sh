#!/usr/bin/env bash
# G9: full SASS table + full build (selftest binary) -- no GPU needed.
set -uo pipefail
cd /home/yu/orith-bench/engine/cuda || exit 2
echo "== full SASS table =="
python3 sass_k.py /usr/local/cuda-12.9/bin/cuobjdump obj/matvec.cubin | sort
echo "== make all (selftest binary; needs no GPU) =="
make -s all 2>&1 | tail -5
echo "RC=$?"
ls -l bin/gpu-selftest obj/matvec.cubin
