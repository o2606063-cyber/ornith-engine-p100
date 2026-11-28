# G70 — layer-major prefill skeleton (layout only, no batched MoE)

Tree: `/home/yu/g70tree` (private). One file touched:
`engine/cuda/model_gpu2.cu`, `bc3ae84f` -> `eeb34c1be7f1dda7d449f70788a5428d`.
`attn.cu` / `deltanet.cu` / `rope.cu` / `matvec.cu` / `moe_fused.cu` /
`kvcache.cu` / `g21_rsel.cuh` / `main_gpu2.cu` / `Makefile.g6` / packer: untouched.

## 1. What was built

`orn_gpu2_prefill` kept its token-major loop as the default. Two switches:

| env | default | meaning |
|---|---|---|
| `ORNITH_PREFILL_LAYERMAJOR` | **0** | 0 = token-major (unchanged path), 1 = layer-major sweep |
| `ORNITH_PREFILL_ALIGN` | 1 | G55, untouched |

Three functions were carved out of `g6_eval_token_int` **by moving text, not by
retyping it**: the new bodies were sliced out of the original file
programmatically and only the indentation was shifted, so every statement,
operand and intra-token order is the original one.

```
g6_layer_attn(g, il, pos)   attn_norm dump / dense(attn|deltanet) / reduce /
                            residual 1 / post_attention_norm / G8_MARK
g6_layer_moe (g, il)        route(mv+topk) / g6_moe / reduce / residual 2
g6_head_lm   (g, t0, ...)   output_norm / TP2 LM head GEMV / logits D2H
```

`g6_eval_token_int` now calls the first two back to back, exactly as before
(brace-balanced check: A=0, B=0, H=0).

`g70_prefill_layer_major()` is the new driver:

```
embed all n positions          -> lx[c][i]        (one blocking H2D each, as before)
for il in 0..39:
    for i in 0..n-1: g6_layer_attn(g, il, pos0+i)      # pointer swap only
    for i in 0..n-1: g6_layer_moe (g, il)              # pointer swap only
head_lm on row n-1
```

**Buffers** (per card, `cudaMalloc`ed for the length of the call, freed at the
end, saved pointers restored on every exit path including the `goto done`):

```
lx[c]  n x 2048 x 4 B   position i's residual stream  -> temporarily dc->x
lp[c]  n x 2048 x 4 B   position i's post-attn-norm   -> temporarily dc->pn
```
= 2 x n x 2048 x 4 B per card = **67 MiB/card at n=4096** (8 MiB at n=512).
Nothing else in `g6_card` changes; the hoist is a pointer swap, so **all rows of
one layer are simultaneously resident in one device buffer** — that is the seat
the next unit needs.

Not touched: `g6_moe` internals, `g6_dense`, the routing, `g6_reduce`, any kernel.
`g6_moe` is still called once per (layer, position) with one row, exactly as before.

Safety: with `dump_on` set, `=1` falls back to token-major with a loud line —
the per-layer dump tags are per-token and a sweep would silently mislabel them.

## 2. Byte identity (hard gate)

`--ids "$(cat /home/yu/g58/ids512.txt)" --n-predict 32 --gpu-only --prefill
--parity-out X.json --kv-dump X.kv`, compared against `/home/yu/g58/A.kv`
(the per-token decode KV) and `A.json`:

| mode | bytes | md5 | vs 2f527fe7 | GEN32 |
|---|---|---|---|---|
| `=0` | 86,835,200 | `2f527fe798a92119eadc70dd6b0fd123` | EQUAL | **EQUAL** |
| `=1` | 86,835,200 | `2f527fe798a92119eadc70dd6b0fd123` | EQUAL | **EQUAL** |

Both are `cmp`-identical to the baseline. No arithmetic moved.
Corroboration: `reduce=327680` and `launch=3932160` are **identical in both
modes at n=4096** — same kernels, same call count, same order inside a token.

## 3. prefill n=4096 tok/s (1 discarded warmup + 3 kept, median)

| mode | kept 3 | median |
|---|---|---|
| `=0` (token-major) | 84.791 / 84.788 / 84.762 / 84.802 | **84.788** (baseline 84.8) |
| `=1` (layer-major) | 89.387 / 89.372 / 89.383 / 89.387 | **89.383** |

`=1` is **+5.4 %**, i.e. outside the ±2.8 % band — but *faster*, not slower.

Control, same binary, `ORNITH_PREFILL_ALIGN=0` (so the G55 per-token barrier is
gone from BOTH): `=0` 84.834 / 84.842, `=1` 89.467. **The gap survives**, so it is
not the align knob.

Where it comes from (three-question check applied):
* the launch and reduce counts are identical, KV is bit-identical => not less work;
* in `=0` the 41.1 s of `align_ms` is *not* real: setting `ALIGN=0` in `=0` changes
  wall by 0.005 s (48.283 -> 48.278). The span was pure host overlap. (This is the
  same host/device illusion as `head_ms`/`starv`/`emb_pather` — the account moved,
  the wall did not.)
* what actually moves wall is the **cross-card zc-reduce spin latency**: in
  token-major the two cards are at *different* points of the layer stack when they
  meet at a `g6_reduce`; in layer-major they walk the same (layer, position) order,
  so they arrive together and spin shorter. 2.50 s out of 48.3 s.
  Not proven by a counter in this unit — flagged for G71 to attribute with
  `ORNITH_REDUCE_TRACE` / spin counters if it matters.

## 4. decode: no change

`G6 RESULT|gen_ids_equal=YES` x3 (BARE 32), `ms_per_token` 11.83 / 11.53 / 11.71,
`wall` x3 identical gen ids. The decode path is `g6_eval_token_int` with its two
calls in the original order; `=0` prefill uses the same two calls.

## 5. Other gates

* `SASS_GUARD PASS` — q4k 2766 / 5.402, q6k 3690 / 7.207, all `_ind` deltas PASS.
* `g1 23/23`, `g2 9/11` (the two expected dump-replay fails), `g3` in the suite
  6/7 and **single-run 7/7** (`--section g3`), `g4 46/46`.
  `ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0` used read-only.
* Landed in the shared tree `/home/yu/orith-bench` with backup
  `model_gpu2.cu.pre-G70` (md5 `bc3ae84f...`), md5 hard assertions before and
  after (`eeb34c1b...`), rebuild `BUILD_OK`, `G6 DRY_RUN|status=PASS`,
  `unknown option --bogus-flag` still reported.
  **Post-install re-proof on the landed binary**: `=0` and `=1` both give
  `2f527fe798a92119eadc70dd6b0fd123` / 86,835,200 B and `GEN32 EQUAL`.

## 6. Interface left for the next unit (batched MoE)

`g6_layer_moe(g, il)` is now the single call site that owns the MoE of one layer,
and `lp[c][0..n-1]` holds **all n MoE input rows of that layer, contiguous,
device-resident**, at the moment the second inner loop starts. So `g6_moe_batch()`
can be dropped in as

```
g6_moe_batch(g, il, lp[0], lp[1], n)      /* mtiles = n, one grid over 128 experts */
```
with `orn_moe_group` for the ragged per-expert gather and
`orn_gemm_q4k_rows` (grid already `dim3((N+BN-1)/BN, mtiles, 128)`) for the
GEMVs — one grid covers all 128 experts, no re-gather needed. The output goes to
`dc->part` per position, then `g6_reduce(g, il, "moe", 1)` per position as today,
so nothing about the residual/reduce contract changes.

Measured waste to keep in mind: mtiles=2 costs 6.5 % (1.895 vs 1.772 us/pair),
so a second pass costs ~2.0 ms/layer, not the "first waste" G50 assumed.
