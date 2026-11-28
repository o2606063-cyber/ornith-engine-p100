# G84 — Can lx/lp be chunked? (design only; no source modified, no build, no GPU run)

Worker G84. GPU was **busy the whole window** (`nvidia-smi --query-compute-apps` →
pid 2508332 on cards 1 and 2, 11.8 GiB + 100 % util, i.e. G81's legs). Therefore **no
build, no run, no source edit** — this unit delivers the decision (§6 of the brief
allows ① only). Private tree `/home/yu/g84tree` was **not** created because nothing was
written; shared tree `/home/yu/orith-bench` untouched.

## 0. One line

**方案 A (position-block outer, all 40 layers inner) is feasible and is a loop
inversion, not a streaming architecture — but 512K additionally requires int8 KV, because
with f16 KV (5.37 GB/card) the card is full before lx/lp gets a single byte.**
B is dominated (it does not lower the device peak at all); C is a strict subset of A and
solves nothing on its own.

## 1. What is actually n-sized today (read from the code, per card)

`g70_prefill_layer_major()` = `/home/yu/g81tree/engine/cuda/model_gpu2.cu:6913` (G81 tree;
shared tree is the same function at 6864 without the G81 block loop).

| bank | size per card | source |
|---|---|---|
| `lx`+`lp` | **16 KiB/token** (`row_bytes=8192` ×2) | `cudaMalloc(tot_b)` ×2, prints `PREFILL_LAYERMAJOR\|layout\|per_card_MiB=` |
| G75 dense bank | **122.4 KiB/token** = 31,328 floats | `g75_alloc()`: hn 2048 + big 4096 + a1/a2/a3 3×2048 + kb 256 + vb 256 + out 2048 + **sc 16,448** + ba/bb 32 |
| G73/G71 MoE bank | **66.6 KiB/token** | `g71_alloc_rows()` 18,544 B/token + `g71_alloc_cap()` 12,288 B × 4.04 padded rows/token |

`sc` is 52 % of the G75 bank: it is the **delta-net per-row scratch**
(`g75_dn_off().total` = 16,448 floats = 64.25 KiB), and the delta-net core is still called
**one position at a time**, so a full n-row scratch bank is pure over-allocation.

G81 already made the G75 and MoE banks O(R). **Only lx/lp is still O(n) = 8.0 GiB at 512K**
(524,288 × 16,384 B; the brief's 8.8 GiB is ~10 % high — the code's own number is 8.0 GiB).

## 2. The dependency question, answered from the code

Is "all n rows of one layer" really required *simultaneously*? No. What is required is
only that, **per layer**, positions are visited in ascending order:

- `g6_layer_attn(g, il, pos)` takes an **explicit pos** (model_gpu2.cu:5541) and appends
  KV at that pos; causal attention of position t only reads rows < t, which earlier
  blocks have already appended.
- `g6_layer_moe(g, il)` takes **no position at all** — it is row-local.
- The delta-net carried state is `dc->dn_state` `[n_dn][16][128][128]` (model_gpu2.cu:664),
  a **device array for all 30 dn layers, 31.5 MB/card, already resident** for decode — so
  visiting layer il for block 0 and again for block 1 continues the same state, in the
  same 0..n-1 order, exactly as one big sweep would.
- Nothing in the layer-major body reads `g->n_used` (only entry/exit: 6920, 7315), so
  `n_used` may stay `pos0` for the whole sweep.
- `g6_token_align` is called for every position except the last; blocks ascend, so the
  rendezvous sequence is the same.

⇒ **The layer-major layout is not a requirement of the algorithm; it is a requirement of
this loop nesting.** The residual stream is the only thing crossing layers, and it crosses
**pointwise** (row t of layer il → row t of layer il+1).

## 3. The three candidates

### A. Position block outer, all layers inner — **feasible**
```
for base in 0..n step R:
    embed base..base+R-1 into lx (R rows)          # per block
    for il in 0..39:
        dense batch (M=R) → lp ; route+MoE batch (R rows) → lx ; moe_tail per row
    if last block: head_lm on row R-1 ; G74 logits rows
```
Per-card peak becomes O(R). Arithmetic per row is unchanged (every bank row is computed
from that row alone; the MoE gather and the padded-prefix rows are re-derived from the
block's own `cnt[]` readback). Cost: **MoE pad waste**, because G73 pads each expert to a
multiple of **128 rows** (`orn_moe_pad_off`, moe_batch.cu:161-174) and a block of R tokens
gives only `4R/128 = R/32` rows/expert:

    wasted rows/layer/block ≈ 128 experts × 63.5 ≈ 8192  ⇒  waste fraction ≈ 2048/R

| R | lx+lp | G75 bank | MoE bank | **total** | MoE pad waste | extra wall (MoE≈64 % of FLOPs) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 16 MiB | 122 MiB | 67 MiB | **205 MiB** | +200 % | +128 % |
| 2,048 | 32 | 245 | 133 | **410 MiB** | +100 % | +64 % |
| 4,096 | 64 | 490 | 266 | **820 MiB** | +50 % | +32 % |
| **8,192** | 128 | 980 | 532 | **1.64 GiB** | **+25 %** | **+16 %** |
| 16,384 | 256 | 1,960 | 1,064 | **3.28 GiB** | +12.5 % | +8 % |

Other costs, both negligible: `n/R × 40` block-layer steps ⇒ at R=8192, 2,560 steps ×
~2 device→host `cnt` readbacks + sync ≈ 0.2–0.3 s total, and the ~25 launches per
block-layer add 64×40×25 ≈ 64 k launches ≈ 0.3–0.5 s — against a 5,800 s leg.

### B. lx/lp in host pinned memory — **dominated, and it does not solve memory**
A layer sweep needs *all n rows of that layer on the device at once*, so the peak device
footprint of B is **identical** to today's (8.0 GiB) — you must hold the whole layer's
lx+lp on the card while the layer runs. Chunking the transfer would make it A with extra
PCIe traffic, since in A the rows never leave the device at all. On top of that the
traffic is real: ~8.0 GiB H2D + ~4.0 GiB D2H per layer ⇒ ~12 GiB × 40 = **480 GB** over
Gen3 ×4 (measured ~3.0–3.2 GB/s) ≈ **150 s** — the brief's "105 s" is that same total
(≈2.6–3.7 s per layer), not per-layer. Verdict: same peak, strictly slower ⇒ reject.

### C. Chunk only the MoE per-expert pad rows — **insufficient**
G81 already did this. It leaves lx/lp at 8.0 GiB, which alone exceeds the whole free
budget at 512K (§4). It is a subset of A, not an alternative.

## 4. Memory at 512K, anchored on the only measured points we have

Measured (G79, `/home/yu/g79/`): weights **9.79 GB/card**; f16 KV **1.33 GB/card @128K**;
**free 4.7 GB/card after load**; 29,295 tokens fits, 68,900 dies in
`batch MoE alloc (rows=275072 = 4.04 n)`, 130,142 dies at `rows=525824`.

Scaling that free budget (KV is linear in `n_ctx`, everything else already chunked):

| KV mode | KV @512K | free after weights+KV | A at R=4096 | A at R=8192 | A at R=16384 | today (lx/lp = 8.0 GiB) |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 5.37 GB | **0.66 GB** | 820 MiB ✗ (over) | ✗ | ✗ | ✗ |
| int8 | 2.69 GB | **3.34 GB** | ✓ (820 MiB) | ✓ (1.64 GiB, 49 % spare) | ✗ | ✗ |

⇒ **512K is gated by KV before it is gated by lx/lp.** With f16 KV there is 0.66 GB left
and the CUDA context + delta-net state + logits alone eat most of it; chunking lx/lp to
zero would still not make 512K comfortable. With int8 KV (already approved, STATE §0)
方案 A at R=8192 fits with ~1.7 GiB spare.

Two ways to buy R=16384 (12.5 % instead of 25 % pad):
- stop allocating `sc` per row (it is one-position scratch) → G75 bank 122.4 → 58.1 KiB/token,
  total at R=16384 → 2.2 GiB;
- or allocate G75's banks only for the *projection* stage (they are dead during the MoE).

## 5. Answer to the question asked

**"512K prefill 需要加 chunk 参数就能解决，还是需要流式架构？"**

- **Not a chunk parameter.** Today's block loop is *inside* the layer loop, so no value of
  `ORNITH_PREFILL_CHUNK` can shrink lx/lp — the R-loop must move **outside** the layer loop
  (loop inversion), and the embed / head-lm / G74-logits stages must move with it. That is
  a real restructure of `g70_prefill_layer_major()` (~100 lines), not a new env knob.
- **Not a streaming architecture either.** Every weight stays resident; there is **no**
  host round-trip, no weight re-fetch, no PCIe data path. What Strata-style streaming
  would be needed for is a *state* that does not fit — and here the only state that grows
  with n is the KV cache, which is per-layer, causal, append-only and already exactly what
  the decode path holds. Rewriting the traversal order is enough.
- **But 512K still needs int8 KV** (f16 is ~1 GiB over the wall), and its cost remains the
  time gate: G79 extrapolates 90.4 tok/s at 512K ⇒ **5,802 s ≈ 97 min**, +16 % for A's MoE
  padding ⇒ **~6,700 s**. 目标③ reachable on memory, 目标② (1500 tok/s) is what makes it
  affordable.

## 6. What I did *not* do, and why

- No `ORNITH_PREFILL_CHUNK_LX` switch, no build, no dry-run: the GPU was occupied by G81
  for the entire window, so the `=0` byte-identity run (M0B0 KV md5 `2f527fe7…`,
  86,835,200 B, GEN32 EQUAL) could not have been taken. Committing an unverified
  inversion of a 500-line function with no way to check `=0` would have been worse than
  delivering the decision. The brief explicitly allows ① alone.
- All sizes above are **computed from the code's own structs/allocation expressions**, and
  the free-memory column is **extrapolated from G79's measured 128K point**. None of it is
  a fresh measurement — G81 owned the cards.
- Data still missing (would need an empty GPU): the actual `PREFILL_BATCH_PROJ|alloc|per_card_MiB`
  and `G71_B|…|rows0=` lines at R=8192 on a live run, and the real `cnt[]` variance that
  decides the 63.5-row pad average.
