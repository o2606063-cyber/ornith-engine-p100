# G42 -- attention PV parallel over ctx: 8 blocks -> 224, 10.7 -> 65 GB/s

Worker G42. Host debian/192.168.50.127, project /home/yu/orith-bench.
One maintenance window (01:23:16 -> 01:46:27), strata restored, `HTTP=200`.

## 1. Diagnosis: which kernel carries the ctx scan

Per-card geometry of the 10 full-attention layers is n_head=8, n_head_kv=1,
head_dim=256 (the kvscan probe uses exactly this). Launches in `attn.cu`:

| segment | launch | blocks @ nt=32K | ctx axis |
|---|---|---|---|
| B9a scores | `grid(n_head, ceil(nt/8))`, 256 thr | 8 x 4096 = 32768 | **already tiled** |
| B9b softmax | `grid(n_head)`, 256 thr | 8 | one block per head over the row |
| B9c PV | `grid(n_head)`, 256 thr | **8** | **none: block walks 0..pos** |

Only PV is head-only. 8 blocks on 56 SMs, 8 warps each, one fp32 chain per output
dimension: 8/56 of the machine runs. Old layer cost (kvscan, f32): 0.9997 ms at
nt=4096 -> 6.403 at 32K -> 25.13 at 128K; fit gives GEMV+launch = 0.17 ms and
2.03e-4 ms/token of scan, i.e. the ctx term is 5.46 ms at 32K = 85% of the layer.

## 2. The split (PV only; scores untouched, per the ticket)

Token range cut into `n_chunks` contiguous tiles. Mode 2 (default): one block per
(kv head, chunk) that accumulates the whole GQA group, so with GQA 8:1 the eight
q heads read V **once** instead of eight times -- the redundancy, not the flops,
was the traffic. Partial O is `grp*head_dim` fp32; `attn_pv_reduce_kernel` sums
the tiles (4 fp32 chains). Mode 1 (block per head+chunk) exists as the control
that separates "parallel" from "de-duplicated".

| f32 | before | PV=1 | **PV=2** |
|---|---|---|---|
| blocks @32K | 8 | 1792 | **224** |
| layer(32K) ms | 6.403 | 1.229 | **1.028** |
| layer(128K) ms | 25.13 | 4.367 | **3.061** |
| delta(32K-4K) ms | 5.464 | 0.839 | **0.641** |
| scan GB/s @32K | 10.5 | 54.6 | **65.3** |
| scan GB/s @128K | 10.7 | 61.5 | **87.7** |

f16 @32K: layer 6.889 -> 1.030, delta 5.90 -> 0.644, 4.9 -> 32.6 GB/s logical.

Composed with the measured short-context wall 11.4 ms and 10 layers
(G39 formula `t = wall + 10*(layer(pos)-layer(4096))`):

| ctx | before | after |
|---|---|---|
| 32K | 13.2 tok/s | **56.1 tok/s** |
| 128K | 3.66 | **26.2** |
| 256K (extrapolated) | 1.83 | **~14.4** |

## 3. Bit equality

- nt <= 512 -> n_chunks == 1 -> the ORIGINAL kernel, unchanged: short-context
  decode is bit-identical **by construction**, so the BARE gate is not weakened.
- BARE 32 token **EQUAL x3** (rc=0; `=>` 46.6/66.7/66.4 tok/s, walls
  11.6/11.4/11.4 ms vs G39's 42.0/66.6/66.5 tok/s and 11.6/11.4/11.4 ms -- the
  `=>` line carries the cold first token, the steady-state wall is unchanged).
- Long-context token check: 1024-token prompt, 32 generated ids,
  ORNITH_ATTN_PV=0 vs =2 -> **EQUAL** (chunking active: nt=1056 > 512).
  Caveat stated plainly: the prompt is a 13-token cycle, so the continuation
  falls into a fixed point; this is evidence, not a random-prompt proof.
- fp32 summation order above 512 tokens does change (chunk partials vs one
  chain). The gate that matters -- token sequence -- was measured EQUAL.

## 4. Gates

`SASS_GUARD PASS`: q4k 2766/5.402, q6k 3690/7.207, q4k_ind 2826 (+60),
summary PASS. `make -f Makefile.g6 all` RC=0, `kvscan` RC=0, default Makefile
`all` (selftest) RC=0.

g1 23/23, g2 **9/11** (attn_L07 kv16 1.268e-03, attn_L11 kv16 1.065e-03 -- the two
known fp16-KV items), g4 46/46.

**g3 = 6/7, not 7/7.** `deltanet_gate` = 1.10205637e-06 against its own `<1e-6`
gate (G39 recorded 5.98304289e-07 PASS). NOT a G42 regression and not a
delta-net change (deltanet.cu untouched): `selftest.cu` draws every probe's
synthetic inputs from ONE process-global xorshift stream (`rng_state`), so a
`--section g1,g2,g3,g4` run feeds deltanet_gate a different stream than the
`--section g3` run G39 used. Evidence: the pre-G42 `bin/gpu-selftest` (00:02)
gives the identical 1.10205637e-06 in combined mode. **A g3-alone run is still
owed to certify 7/7** -- it needs another window (not run here).

## 5. Files

| file | change |
|---|---|
| `engine/cuda/attn.cu` | md5 3bc7930e.. -> d2bf0d9a..: + `attn_pv_tile_kernel<NH>`, `attn_pv_reduce_kernel`, `attn_pv_chunks`, `pvpart` in the workspace, PV dispatch behind `ORNITH_ATTN_PV` (0/1/2, default 2) |
| `bin/g42-kvscan.before` | pre-G42 kvscan binary, kept as the in-window A/B control |
| `$HOME/g42/` | step1.sh, step2.sh, kvscan_*.log, bare*.log, gates*.log, ab_1k_pv*.log, build*.log |

Untouched: matvec.cu, moe_fused.cu, packer, SASS_GUARD thresholds, g21_rsel.cuh,
deltanet.cu, kvcache.cu. `-arch=sm_60`, fp32 accumulation, no half2, no P2P.
Scripts ASCII + LF. g0 dump untouched (0555, verify-dump PASS at gate start).

## 6. Next (scores is now the wall)

At 32K the remaining ctx term is 0.64 ms/layer and the scores kernel is most of
it: it does read K eight times (one per q head, same kv head). The same
de-duplication (one block per token, all 8 q heads per warp set) is the next
single win, worth another ~2x at 32K. The pos ceiling nt <= 524280
(`gridDim.y`) also still stands.
