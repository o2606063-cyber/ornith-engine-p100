# G44 -- fn_softmax split over the ctx axis: 8 blocks -> 256. 32K 61.5 -> 65.1, 128K 32.4 -> 37.4 tok/s

Worker G44. Host debian/192.168.50.127, project /home/yu/orith-bench.
One maintenance window: 02:31:31 -> 02:56:5x (`WINDOW=OPEN` .. `svc_restore.sh`,
`READY after 70s`, `curl /v1/models` = **200**).  Logs in `~/g44/`.

## 1. TL;DR

`attn_softmax_kernel` was the last one-block-per-head kernel of the layer: 8
blocks on 56 SMs, one block walking the whole `0..nt-1` row three times -- the
exact shape G42 removed from PV.  It is now cut into `n_chunks` contiguous tiles
per head, `grid(n_head, n_chunks)` = 8 x 32 = 256 blocks at 32K, in three small
kernels (partial max, exp+partial sum, scale).

| per call, f32 | G43 | **G44** | |
|---|---|---|---|
| fn_softmax @4096 | 0.0260 ms | 0.0158 ms | |
| fn_softmax @32768 | **0.1294 ms** | **0.0285 ms** | **-78.0 %** |
| fn_softmax @131072 | 0.4863 ms | 0.0701 ms | -85.6 % |
| its ctx term @32K (32K-4K) | 0.1034 ms | **0.0127 ms** | **-87.7 %** |
| its ctx term @128K | 0.4603 ms | 0.0543 ms | -88.2 % |
| share of the layer ctx term @32K | 21.3 % | **3.2 %** | |
| layer ctx term @32K | 0.4862 ms | **0.3962 ms** | -18.5 % |
| layer ctx term @128K | 1.9441 ms | **1.5371 ms** | -20.9 % |
| **32K decode (composed)** | 61.5 tok/s | **65.1 tok/s** | +5.9 % |
| **128K decode (composed)** | 32.4 tok/s | **37.4 tok/s** | +15.4 % |

Target was `fn_softmax` 0.106 -> <= 0.04 ms and <= 10 % of the ctx term: met
(0.0127 ms, 3.2 %).  Short-context wall untouched: BARE 11.6 / 11.4 / 11.5 ms.

## 2. Split or online: a two-pass scan, and **NOT** constructively bit-equal

Two-pass was chosen first because two-pass *is* the original shape (max, then
exp+sum, then scale) -- the split then reorders exactly one thing, the addition
order of the denominator:

- The row max **is** exact: `fmaxf` is order-free, so max-over-chunk-maxima is
  bit-identical to the single-block max.  Every `expf(sc[t] - mx)` argument, and
  therefore every stored `e_t`, is identical to the old kernel.
- The denominator **cannot** be.  The old order is per-thread strided chains
  (`t = tid, tid+256, ...`), then a warp `shfl_down` tree, then the 8 warp
  partials chained.  A chunked sum can only produce a chain of *chunk* partials,
  and a chunk partial starts at 0, so `fl(p0 + p1)` with
  `p1 = fl(...fl(0+e_s)+e_{s+1})` != `fl(...fl(p0+e_s)+e_{s+1})`.  No choice of
  chunk boundaries repairs that: a sequential chain is not parallelisable
  bit-exactly.  (G43's scores de-duplication *could* be bit-exact because there
  each output kept its own chain.)
- Online softmax was rejected: it would also change every `exp` argument
  (per-chunk rescaling), i.e. strictly more drift than this, plus extra `expf`.

So it is handled the G42 way: `n_chunks == 1` -> the ORIGINAL kernel runs
unchanged (short-context decode bit-identical by construction); above that the
token sequence is gated by A/B, and the probe-metric drift is measured, not
argued (section 4).

## 3. The change (attn.cu only)

```
attn_sm_max_kernel     pm[h][c] = max over chunk c                     (1 read)
attn_sm_expsum_kernel  mx = max_c pm[h][c]; sc[t] = expf(sc[t]-mx);
                       ps[h][c] = sum over chunk c                    (read+write)
attn_sm_scale_kernel   total = sum_c ps[h][c]; sc[t] *= 1/total       (read+write)
```
No atomics, no cross-block communication: every block of a head recomputes the
same `total` by chaining `ps[0..n_chunks-1]` in the same order, so all of them
write the same `inv`.  `sc` stays the in-place softmax row (`ws_peek` stage 9
unchanged).  Two new 2 KB workspace buffers `sm_pm` / `sm_ps`
(`ATTN_SM_MAXC = 64` x `n_head`).

Chunking: `n_chunks = ceil(nt / ATTN_SM_TILE)`, capped at `ATTN_SM_MAXC` by
growing the chunk.  Knobs: `ORNITH_ATTN_SM` 0 = old kernel (A/B control),
1 = split whenever `n_chunks >= 2`, **2 = auto (default, from nt >= 1024)**;
`ORNITH_ATTN_SM_TILE` overrides the tile (default **1024** tokens).

Tile choice, measured at pos 32768 (per-call fn_softmax; `--reps 8`, dev/10):

| effective chunk | blocks @32K | fn_softmax |
|---|---|---|
| 512 (tile <= 512, capped to 64 chunks) | 512 | 0.0614 ms |
| **1024 (shipped default)** | **256** | **0.0285 ms** |
| 2048 | 128 | 0.0235 ms |

Fewer, larger chunks win: at chunk 512 each thread holds 2 elements per pass, so
the fixed per-block cost (2 block reductions + 3 launches) dominates.  2048 is
17 % better on the segment (0.005 ms/layer, ~0.3 % of the token time) but would
stop splitting at the ~1K context the token A/B lives at, so 1024 is shipped.
Re-verified after the final rebuild with **no** `ORNITH_ATTN_SM*` in the
environment: `fn_softmax = 0.0320 ms` at 32768, layer 0.8630 ms -- the default
path engages (run-to-run noise on that segment is +-12 %).

## 4. Measurements

Per-segment, direct (`ORNITH_ATTN_PROF=1`, `dev` = 2 warm-up + 8 timed calls,
per call = dev/10; PV=2, SC=2, one kvscan invocation per position because the
detail line is printed for the first position only):

| f32, per call | pos | fn_scores | **fn_softmax** | fn_pv |
|---|---|---|---|---|
| SM=0 (old) | 4096 | 0.0467 | 0.0260 | 0.1899 |
| SM=0 | 32768 | 0.2307 | **0.1294** | 0.3691 |
| SM=0 | 131072 | 0.8456 | **0.4863** | 0.8572 |
| SM=1 (tile 1024) | 4096 | 0.0370 | 0.0158 | 0.1782 |
| SM=1 | 32768 | 0.2336 | **0.0285** | 0.3699 |
| SM=1 | 131072 | 0.8488 | **0.0701** | 0.8594 |

f16 KV @32768: fn_softmax 0.1267 -> 0.0279.  New ctx-term split @32K:
fn_scores 0.1966, fn_pv 0.1917, fn_softmax **0.0127** (sum 0.4010 ~= the measured
layer delta 0.3962).

Whole layer (kvscan, **no** prof, so comparable with the G43 table):

| | before (G43) | SM=0 re-measured | **after (SM=1)** |
|---|---|---|---|
| layer @4K | 0.3686 | 0.3685 | 0.3631 |
| layer @32K | 0.8522 | 0.8546 | **0.7593** |
| layer @128K | 2.3162 | 2.3125 | **1.9003** |
| delta @32K | 0.4836 | 0.4862 | **0.3962** (-18.5 %) |
| delta @128K | 1.9476 | 1.9441 | **1.5371** (-20.9 %) |
| f16 layer @32K | 0.8332 | 0.8332 | **0.7414** (delta 0.4691 -> 0.3827) |

The SM=0 column re-measures G43's own numbers to 0.8546 / 0.4862 and 2.3125 /
1.9441 against 0.8522 / 0.4836 and 2.3162 / 1.9476, so the delta column is
trustworthy.

Composed with the measured short-context wall 11.4 ms and 10 layers
(`t = wall + 10*(layer(pos) - layer(4096))`, G39 formula):

| ctx | G43 | **G44** |
|---|---|---|
| 32K | 61.5 tok/s (16.26 ms) | **65.1 tok/s (15.36 ms)** |
| 128K | 32.4 tok/s (30.84 ms) | **37.4 tok/s (26.77 ms)** |
| 32K f16 KV | ~62.1 | **65.7** |

Caveat, same as G42/G43: these are composed from the measured layer deltas, not
a filled 32K/128K generation run (filling 32K costs hours on this box).  The
`G6 RESULT` `tok_s` figure is `n_gen/gpu_s` (first token + cold start included)
and is NOT the steady-state number; the steady state is the `wall`.

## 5. Bit equality / regression evidence

- **BARE 32 token EQUAL x3**, `=>` 45.0 / 66.8 / 65.9 tok/s, walls **11.6 /
  11.4 / 11.5 ms** (G43: 44.9 / 66.5 / 66.9, walls 11.6 / 11.4 / 11.4). No
  short-context regression, and this path is bit-identical by construction
  (`nt <= 70` -> 1 chunk -> the original kernel).
- **Long-context A/B, nt = 1056** (1024-token prompt, 32 generated ids,
  `ORNITH_ATTN_SM=0` vs `=1`, split active): **EQUAL**, 78.7 vs 78.6 tok/s.
  Caveat, unchanged from G42/G43: that prompt is a 13-token cycle, so the
  continuation **is a fixed point** -- evidence, not a random-prompt proof.
  (This A/B ran on the pre-final binary whose default tile was 512 -> 3 chunks;
  the shipped default 1024 gives 2 chunks at nt=1056, same code path.)
- **88 SELFTEST metrics with the split forced at EVERY nt**
  (`ORNITH_ATTN_SM=1 ORNITH_ATTN_SM_TILE=1`, so even the nt=6 attn probes run
  chunked): **85 of 88 are bit-identical** to `/home/yu/g43/gates_new.log`;
  3 move, and only in the 4th-5th significant digit:

  | probe | G43 | G44 | rel |
  |---|---|---|---|
  | attn_L03 | 0.000234205331 | 0.00023426349 | 2.48e-04 |
  | attn_L23 | 0.000235384902 | 0.000235438253 | 2.27e-04 |
  | attn_L35 | 0.000931133609 | 0.000931295581 | 1.74e-04 |

  All three stay PASS against their 1e-3 gate.  That is the measured size of the
  denominator reordering: <= 2.5e-4 relative, and it does not move any verdict.
- `VERIFY|files=204 expected=204`, `md5 204/204`, `RESULT=PASS` on the 0555 g0
  dump before the replay sections; nothing wrote it.

## 6. Gates and build evidence

`SASS_GUARD PASS`: q4k 2766 / 5.402, q6k 3690 / 7.207, q4k_ind 2826 (+60),
q6k_ind 396 (+0) -- all unchanged, checked twice (before and after the final
rebuild).  `make -f Makefile.g6 all` RC=0, `kvscan` RC=0, default `make all`
(selftest) RC=0.

| gate | result |
|---|---|
| g1 | 23/23 |
| g2 | **9/11** (attn_L07 kv16 1.268e-03, attn_L11 kv16 1.065e-03 -- the two known fp16-KV items, values unchanged) |
| g3 combined | 6/7 (1.10205637e-06, the known single-xorshift-stream artefact) |
| g3 alone | **7/7** (`deltanet_gate = 5.98304289e-07`, the exact G39/G43 value) |
| g4 | 46/46 |

## 7. Files

| file | change |
|---|---|
| `engine/cuda/attn.cu` | md5 `44772060..` -> **`f1feea7c..`**: + `attn_sm_max_kernel` / `attn_sm_expsum_kernel` / `attn_sm_scale_kernel`, `attn_sm_chunks()`, `sm_pm`/`sm_ps` in the workspace, softmax dispatch behind `ORNITH_ATTN_SM` (0/1/2, default 2) + `ORNITH_ATTN_SM_TILE` (default 1024); `ATTN_SM_TILE` / `ATTN_SM_MAXC` / `ATTN_SM_MIN` |
| `~/g44/` | attn.cu.pre, attn.cu.new, build.sh, step1-3.sh, prof.sh, metric_diff.sh, kv_*.log (18), bare1-3.log, ab_1k_sm*.log, g3_alone.log, gates_new.log, gates_forced_split.log, g4{3,4}_metrics.txt, metrics_diff.txt, metrics_rel.txt, sass_guard{,2}.log, build_*.log |

Untouched: `matvec.cu`, `moe_fused.cu`, packer, `SASS_GUARD` thresholds,
`g21_rsel.cuh`, `kvcache.cu`, `deltanet.cu`, `g39_kvscan.cu`.  `-arch=sm_60`,
fp32 accumulation, no half2, no P2P.  Scripts ASCII + LF.  No external weights
were downloaded; the g0 dump (0555) was only read.

## 8. Where the ctx term stands now

f32 @32K the layer is 0.7593 ms and the 0.3962 ms context term splits as
fn_scores 0.1966 (50 %), fn_pv 0.1917 (48 %), fn_softmax 0.0127 (3 %).  Both
remaining terms are now already tiled over the ctx axis at their natural block
count (scores: 4096 blocks, PV: 224), so the next win is not another split --
it is the work per byte: fn_scores still re-reads K per GQA group tile at 8
LDS-free warps per block, and fn_pv is at 88 GB/s logical against a ~243 GB/s
line.  Anything further must be argued from the byte budget, not from occupancy.
