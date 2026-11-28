# G43 -- scores kernel: the K row is read once per GQA group. 32K decode 56.1 -> 61.6 tok/s

Worker G43. Host debian/192.168.50.127, project /home/yu/orith-bench.
Two windows: 01:58:58 -> 02:22:04 (main) and 02:22:35 -> 02:24:04 (per-segment
split).  Both closed with `svc_restore.sh` and `HTTP=200`.

## 1. Was K already shared between the 8 q heads?  No.  (SASS + shared-mem)

`attn_scores_kernel` had `LDS = 0` -- no shared memory at all -- and was launched
as `grid(n_head, ceil(nt/8))`, i.e. one block per (q head, token tile).  Each of
the eight blocks covering the same token tile loaded the same K row from global
memory itself.  SASS instruction counts (cuobjdump on obj-g6/attn.o):

| kernel | instr | LDG | LDS | FFMA |
|---|---|---|---|---|
| `attn_scores_kernel` (old) | 672 | 116 | **0** | 58 |
| `attn_scores_grp_kernel<8>` (new) | 660 | 80 | **0** | 64 |

Dynamic global loads per token per GQA group: old = 8 heads x (8 K + 8 q) = 128
LDG, of which **64 are K**; new = 8 K + 64 q = 72 LDG, of which **8 are K**.
K bytes per layer: 32 MiB at nt=32K; old moved 8 x 32 = **256 MiB**, new **32 MiB**.

## 2. The change (attn.cu only)

`attn_scores_grp_kernel<NH>`: a block still owns 8 tokens (one warp per token),
but the block now owns the WHOLE GQA group -- the warp pulls its K row into
registers once (`ATTN_SC_KMAX = 8` floats/lane, head_dim <= 256) and runs NH = 8
dot products against the 8 q heads that share it.  Launch is
`grid(ceil(nt/8), n_head_kv)`.  The output layout `sc[head][token]` is unchanged:
each q head keeps its own score row, only the K *input* is shared.

**Bit equality here is constructive, unlike the PV split.** Per head the code
runs the same `for (i = lane; i < head_dim; i += 32) a = fmaf(q[i], k[i], a)`,
the same five `shfl_down` steps and the same `a * scale` store, so every score is
bit-identical to the old kernel.  `ORNITH_ATTN_SC`: 0 = old launch (A/B control),
1 = force group kernel, 2 = auto (default; group kernel from nt >= 1024, below
that the old launch was never the bottleneck).

Side effect: the token axis is now `gridDim.x`, so the documented
`pos <= 524279` ceiling that came from `gridDim.y` no longer applies on this path.

## 3. Measurements

Per-segment, direct (g39-kvscan now calls `orn_ap_init/flush` under
`ORNITH_ATTN_PROF=1`; `dev` is the sum over 2 warm-up + 8 timed calls, per call =
dev/10; PV held at 2):

| f32 | pos | fn_scores SC=0 | fn_scores SC=1 | delta |
|---|---|---|---|---|
| per call | 4096 | 0.0631 ms | 0.0369 ms | **-41.5 %** |
| per call | 32768 | 0.4017 ms | 0.2320 ms | **-42.3 %** |

fn_softmax (0.1309 -> 0.1293) and fn_pv (0.3711 -> 0.3703) unchanged, as they
must be -- scores is the only segment touched.

Whole layer (kvscan, no prof), f32:

| | before (G42) | after (G43) |
|---|---|---|
| layer @4K | 0.3892 | 0.3686 |
| layer @32K | 1.0307 | **0.8522** |
| layer @128K | 3.0676 | **2.3162** |
| delta @32K (ctx term) | 0.6415 | **0.4836** (-24.6 %) |
| delta @128K | 2.6785 | **1.9476** (-27.3 %) |
| scan GB/s @32K (logical) | 65.1 | **78.8** |
| scan GB/s @128K (logical) | 87.5 | **115.9** |
| f16 layer @32K | 1.0288 | **0.8337** (delta 0.6431 -> 0.4702) |

Reproducibility check: the SC=0 column re-measures G42's build to 1.0307 /
0.6415 against G42's own 1.0283 / 0.6411.

Composed with the measured short-context wall 11.4 ms and 10 layers
(`t = wall + 10*(layer(pos) - layer(4096))`):

| ctx | G42 | **G43** |
|---|---|---|
| 32K | 56.1 tok/s | **61.6 tok/s** (+9.8 %) |
| 128K | 26.2 tok/s | **32.4 tok/s** (+23.6 %) |
| 32K, f16 KV | -- | ~62.1 tok/s |

Honest note on the decomposition: an earlier algebraic cross-check (PV=0 held
fixed) suggested a 0.50 ms scores saving at 32K instead of 0.17 ms.  That number
is an L2 interaction artefact of the old PV=0 kernel (which drags 8x V through
the same cache); the direct per-segment measurement above is the one to trust.

## 4. Bit equality / regression evidence

- BARE 32 token **EQUAL x3**, walls 11.6 / 11.4 / 11.4 ms, `=>` 44.9 / 66.5 /
  66.9 tok/s (G42: 46.6 / 66.7 / 66.4, walls 11.6 / 11.4 / 11.4). **No short-ctx
  regression**; the `=>` line still carries the cold first token.
- Gates with `ORNITH_ATTN_SC=1`, i.e. the NEW kernel forced at every nt: every
  one of the 88 printed `SELFTEST|` metric strings is **identical** to
  `/home/yu/g42/gates_new.log` (`diff` = 0 lines).  That covers the attn probes
  at nt=6 too, so the bit-equality claim is measured, not only argued.
- Long context A/B: 1024-token prompt (nt=1056), PV=2 with SC=0 vs SC=1, 32
  generated ids -> **EQUAL**, both 78.9 tok/s.  Caveat kept from G42: that prompt
  is a 13-token cycle, so the continuation falls into a fixed point; this is
  evidence, not a random-prompt proof.  (Here the scores path is bit-exact by
  construction anyway; the order change above 512 tokens is PV's, already
  accepted in G42.)

## 5. g3 single run (the debt G42 left)

`--section g3` alone: **`SECTION|g3|pass=7|fail=0`**, `deltanet_gate =
5.98304289e-07` PASS (< 1e-6), the exact G39 value.  The combined
`--section g1,g2,g3,g4` run again gives 6/7 with `1.10205637e-06`, byte-for-byte
the same as G42's run. **Conclusion: the combined-mode 6/7 is the harness's
single process-global xorshift stream feeding every probe different synthetic
input; single-run g3 is 7/7. Not a regression, not a deltanet issue.**

## 6. Gates and build evidence

`SASS_GUARD PASS`: q4k 2766 / 5.402, q6k 3690 / 7.207, q4k_ind 2826 (+60),
summary PASS -- all unchanged.  `make -f Makefile.g6 all` RC=0,
`make -f Makefile.g6 kvscan` RC=0, default `make all` (selftest) RC=0.

| gate | result |
|---|---|
| g1 | 23/23 |
| g2 | **9/11** (attn_L07 kv16 1.268e-03, attn_L11 kv16 1.065e-03 -- the two known fp16-KV items) |
| g3 combined | 6/7 (stream order; see s5) |
| g3 alone | **7/7** |
| g4 | 46/46 |

`VERIFY|files=204 expected=204` on the 0555 g0 dump before the replay sections;
nothing wrote it.

## 7. Files

| file | change |
|---|---|
| `engine/cuda/attn.cu` | md5 `d2bf0d9a..` -> **`44772060..`**: + `attn_scores_grp_kernel<NH>`, scores dispatch behind `ORNITH_ATTN_SC` (0/1/2, default 2), `ATTN_SC_KMAX` / `ATTN_SC_MIN` |
| `engine/cuda/g39_kvscan.cu` | md5 `4350053b..`: `orn_ap_init()` + optional `orn_ap_flush(pos)` so the bench can print the per-segment split |
| `~/g43/` | attn.cu.pre, step1.sh, step2.sh, window.sh, window2.sh, kv_*.log, prof_*.log, g3_alone.log, bare1..3.log, gates_new.log, g42_metrics.txt / g43_metrics.txt / metrics_diff.txt, ab_1k_sc*.log, sass_guard.log, attn.sass, build_*.log |

Untouched: matvec.cu, moe_fused.cu, packer, SASS_GUARD thresholds,
g21_rsel.cuh, kvcache.cu, deltanet.cu.  `-arch=sm_60`, fp32 accumulation, no
half2, no P2P.  Scripts ASCII + LF.

## 8. Where the ctx term stands now

f32 @32K the layer is 0.8522 ms and the 0.4836 ms context term splits as
fn_scores 0.1951, fn_pv 0.1817, fn_softmax 0.1057 (per-segment deltas against
pos=4096).  So scores is still the largest single growing term even after the
de-duplication, and `fn_softmax` is now 22 % of the context term while being one
block per head -- 8 blocks on 56 SMs scanning the whole row, exactly the shape
G42 fixed in PV.  That is the next single win on this path.
