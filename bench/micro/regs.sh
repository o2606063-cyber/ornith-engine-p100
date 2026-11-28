#!/usr/bin/env bash
cd /home/yu/orith-bench/w1
N=/usr/local/cuda-12.9/bin/nvcc
$N -cubin -arch=sm_60 -O3 -Xptxas -v -o /tmp/x.cubin q4k_gemv.cu 2>&1 | python3 -c "
import sys,re
cur=None
for l in sys.stdin:
    m=re.search(r\"entry function '(.+?)'\",l)
    if m: cur=m.group(1)
    if 'Used' in l and cur:
        print(f'{cur:60s} {l.strip()}')
"
echo '--- stream probes (bench) ---'
$N -O3 -arch=sm_60 -Xptxas -v -o /tmp/bb bench.cu q4k_gemv.cu 2>&1 | python3 -c "
import sys,re
cur=None
for l in sys.stdin:
    m=re.search(r\"entry function '(.+?)'\",l)
    if m: cur=m.group(1)
    if 'Used' in l and cur and 'stream' in cur:
        print(f'{cur:60s} {l.strip()}')
"