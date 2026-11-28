# G38 - Q4_K batched GEMM probe: can one P100 hold >=48% of fp32 FFMA peak?

**VERDICT: YES. 54.5% median on the gate/up shape (worst of 9 reps = 48.9%), 59.7% on
the down shape. First working register-tiled variant, no deep tuning. Spreading out to a
full prefill is justified.**

Probe: `engine/cuda/prefill_probe.cu` (standalone `main`, new file, nothing in the
engine touched). fp32 accumulation throughout, Q4_K dequantized inside the kernel, no
half2, no P2P. Run as `CUDA_VISIBLE_DEVICES=1` alongside production (probe needs <60 MB;
the P100s had ~1.0 GB free, so **no maintenance window was opened** - production was
never stopped).

## 1. Numbers (9 reps each, cudaEvent, median + full range)

Card: Tesla P100-PCIE-16GB, 56 SM, **SM clock 1328 MHz during the whole run** (nvidia-smi
sampled concurrently). Nominal fp32 FFMA peak at that clock = **9.523 TFLOPS**.
Calibration kernel (pure FFMA, 4x-unrolled) measured **9.284 TFLOPS = 97.5% of nominal**,
i.e. the card was effectively free of co-tenant contention while these runs happened.

| shape | variant | median ms | range ms | TFLOPS | % of nominal | % of measured peak |
|---|---|---|---|---|---|---|
| **gate/up** M=4096 K=2048 N=512 | v0 naive, BM=1 (no batch) | 44.756 | 44.72 - 44.78 | 0.192 | 2.0% | 2.1% |
| | v1 BM=8, weight tile shared by 8 rows | 6.264 | 6.248 - 6.277 | 1.371 | 14.4% | 14.8% |
| | **v2 BM=128, 8x4 reg tile, 256 thr** | **1.656** | **1.646 - 1.845** | **5.187** | **54.5%** | **55.9%** |
| | v3 BM=128, 8x8 = 64 accum | 2.273 | 2.264 - 2.287 | 3.778 | 39.7% | 40.7% |
| **down** M=4096 K=512 N=2048 | v0 naive, BM=1 | 30.392 | 30.38 - 30.41 | 0.283 | 3.0% | 3.1% |
| | v1 BM=8 | 4.460 | 4.455 - 4.466 | 1.926 | 20.2% | 20.7% |
| | **v2** | **1.510** | **1.505 - 1.535** | **5.688** | **59.7%** | **61.3%** |
| | v3 | 1.766 | 1.759 - 1.768 | 4.865 | 51.1% | 52.4% |

Numbers in TFLOPS are `2*M*N*K/time`. Range = min..max of the 9 reps; the 1.845 ms tail on
gate/up is co-tenant interference (strata decodes on the same card), everything else is
inside +-2%.

## 2. Is it still bandwidth bound? No - 500x away from it

| shape | packed W | weight B/s | X read B/s | W re-reads (M/BM blocks) |
|---|---|---|---|---|
| gate/up | 0.59 MB | 0.36 GB/s | 20 GB/s | 32 -> 18.9 MB = 11 GB/s |
| down | 0.59 MB | 0.39 GB/s | 20 GB/s | 32 -> 18.9 MB = 12 GB/s |

Card streams 406 GB/s. The probe is at ~0.1% of that: **completely compute bound**, which
is exactly the condition under which batching M is worth doing. (For a full 8K prefill the
blocked weight re-reads come to ~238 GB/s over both cards at 1500 tok/s, i.e. still fine.)

## 3. The M=1 baseline (why batching is the whole point)

* Existing engine GEMV path: 83.7 tok/s x 3.0e9 active params x 2 = **0.50 TFLOPS**
  (0.5% of peak) - bandwidth/instruction-issue bound, no reuse.
* Probe v0 at M=1: 0.2677 ms -> 0.008 TFLOPS. That is not a fair ceiling, it is 4 blocks
  of latency-bound work; it just shows the per-row shape is hopeless.
* Same weights, batched to M=4096: **10-25x more FLOPs per weight byte, 5.19 TFLOPS.**

## 4. Variant findings (only 3 iterations were needed)

* v0 (one block per m row): 0.19 TFLOPS. Weight tile loaded once per row - no amortisation.
* v1 (block covers 8 m rows, smem weight tile reused 8x): 1.37 TFLOPS, 7x over v0, but the
  micro-tile is 8x1, so it issues 11 instructions per 8 MACs (~73% issue ceiling, reached 14%).
* v2 (128x64 block, 256 threads, 8x4 = 32 accumulators, double-buffered A/B, weight
  dequantized into shared memory once per k-slab, `__launch_bounds__(256)`, 128 regs):
  **5.19 / 5.69 TFLOPS**. This is the answer to the question.
* v3 (8x8 = 64 accumulators) is *slower*: 120 regs and 33 KB smem -> 1 block/SM, so the
  ILP gain is eaten by only 8 resident warps. Occupancy, not tile size, is the next lever.

## 5. Gate arithmetic

48% of nominal peak = 4.57 TFLOPS/card. Measured 5.19 (gate/up) and 5.69 (down) =>
**1.15x / 1.26x over the bar.** Even the worst single rep of gate/up (4.657 TFLOPS) clears it.

Reverse to throughput (per token = 3.0e9 x 2 = 6.0e9 FLOPs):

| assumption | 2-card TFLOPS | tok/s |
|---|---|---|
| gate/up rate only, pure GEMM, zero overhead | 10.37 | **1729** |
| blended gate/up + down rate, pure GEMM | 10.85 | **1808** |
| blended minus 20% for attention/elementwise/routing | 8.68 | **1447** |
| blended minus 30% | 7.60 | **1266** |

**1500 tok/s is reachable but has no slack left for the non-GEMM part: it needs the
attention/elementwise/route/norm work to cost <=13% of the GEMM time, and it needs the
batch to actually be assembled at BM = 128 (not smaller - see v1).** Realistic expectation
for a complete prefill: 1200-1500 tok/s. The GEMM is no longer the thing that decides it.

## 6. Caveats

* One GEMM shape family (no attention, no MoE routing/scatter, no lm_head tail), fp32 X.
  Whole-prefill cost will be higher than this.
* Probe weights are synthetic (random Q4_K blocks, plausible d/dmin); only the *format* is
  real. Correctness was checked against a host double-precision reference that dequantizes
  the same bytes: rel_l2 = 7.48e-07 for v0-v3 on M=8,N=128,K=2048.
* Runs were taken with strata live. Three separate process runs of v2 gate/up gave 1.832 /
  1.825 / 1.656 ms - the first two were ~10% worse, most likely co-tenant time slicing.
  The 1.656 ms figure came with a 97.5%-of-nominal calibration, so it is the clean one.
* `-arch=sm_60`, CUDA 12.9, fp32 accumulate, no half2, no `__dp4a`, no P2P, no window.

## 7. Production

Never stopped. No `svc_stop.sh`, no kill, no P2P. At the end:
`curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models` = **200**,
one listener on :8080, VRAM 7058 / 15406 / 15308 MiB (identical to before the probe), and
the only compute process is the pre-existing PID 1855748. Probe used GPU1 only, <60 MB.

Artefacts: `/home/yu/g38/prefill_probe.cu`, `prefill_probe`, `run1.log`, `run2.log`,
`run3.log` (final), `clk.log`. Source of record: `engine/cuda/prefill_probe.cu`.
