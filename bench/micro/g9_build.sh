#!/usr/bin/env bash
# G9 build + SASS count helper (run on the build host).
set -uo pipefail
cd /home/yu/orith-bench/engine/cuda || exit 2
make obj/matvec.cubin 2>&1 | grep -E 'q6k_matvec_rILi8ELi8|q4k_matvec_rILi8ELi8|Used [0-9]+ registers|spill stores, [0-9]+ bytes spill loads' | grep -v '0 bytes spill stores, 0 bytes spill loads' > /tmp/g9_regs.txt
grep -E 'registers' /tmp/g9_regs.txt | head -6
echo '--- SASS (ncols=2048 shape is NB=8) ---'
python3 sass_k.py /usr/local/cuda-12.9/bin/cuobjdump obj/matvec.cubin | grep -E 'NB=8$'
/usr/local/cuda-12.9/bin/cuobjdump -sass obj/matvec.cubin > /tmp/mv_new.sass
echo '--- Q6_K R=8 opcode mix ---'
python3 /tmp/g9_ops.py /tmp/mv_new.sass
