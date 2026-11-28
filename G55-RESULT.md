# G55-RESULT -- the prefill path exists, is byte-exact, and the number is 95.7 / 87.0 / 84.9 tok/s

Date 2026-11-28 08:00-08:40 +08:00.  Two Tesla P100-PCIE-16GB (sm_60),
`-arch=sm_60`, fp32 accumulate, no half2, no P2P.  Work tree `/home/yu/g55tree`
(private copy of `/home/yu/orith-bench`, which carries the G52 loader fix,
model_gpu2.cu md5 `592323bd...` before the patch).  Logs `/home/yu/g55/`.
strata stays stopped; `svc_restore.sh` NOT run; `ORNITH_DUMP_DIR` exported ONLY
for the g1/g2/g4 selftest, pointing at the read-only `/home/yu/ornith-dumps/g0`.

## 0. What was added (three edits, no frozen TU touched)

| file | change |
|---|---|
| `model_gpu2.cu` | `orn_gpu2_eval_token` body became `static g6_eval_token_int(..., int want_head)`; `orn_gpu2_eval_token` is a 4-line wrapper calling it with `want_head=1`.  `want_head==0` returns right after `g->n_used = pos + 1`, i.e. it skips output_norm + LM head + logits D2H + the logits-side rendezvous and NOTHING ELSE (same 40 layers, same kernels, same order, same KV append). |
| `model_gpu2.cu` | `orn_gpu2_prefill(ids, n, logits, cap, stat)` -- the prompt in ONE call, `want_head = (i == n-1)`; per-token bucket accounting; optional per-token two-card rendezvous (`ORNITH_PREFILL_ALIGN`, default 1). |
| `model_gpu2.cu` | `orn_gpu2_kv_dump(g, n_tokens, path)` -- raw bytes of the whole carried state: K and V of every full-attention layer for rows [0,n), plus the delta-net recurrent state (16 v-head matrices) and conv ring of every delta-net layer, both cards. |
| `main_gpu2.cu` | `--prefill`, `--kv-dump PATH`, one `PREFILL|` line per run. |

Nothing in `attn.cu`, `kvcache.cu`, `deltanet.cu`, `moe.cu`, `moe_fused.cu`,
`matvec.cu`, `g21_rsel.cuh`, `gemm_q4k.*`, `moe_batch.*` was edited.  A batched
MoE / batched GEMM call site was NOT wired in this ticket -- see s5 for why the
measurement says that is not the next block.

## 1. End-to-end prefill tok/s (3 runs each, median)

`ornith-gpu2 <gguf> --ids <n ids> --n-predict 1 --gpu-only --prefill`
ids are a fixed synthetic pattern (`1000 + (i*37) % 20000`), n_ctx = n+9.

| n | reps (tok/s) | median tok/s | ms/position |
|---|---|---|---|
| 512  | 95.749 / 95.560 / 95.802 | **95.749** | 10.444 |
| 2048 | 87.035 / 86.965 / 87.028 | **87.028** | 11.490 |
| 4096 | 84.851 / 84.851 / 84.86x  | **84.851** | 11.785 |

(4096: two reps in the `ORNITH_PREFILL_ALIGN=0` set plus three in the =1 set,
84.831/84.863/84.872; spread over all five is 0.05%.)
Whole-run `tok_s` includes the 11.4 s load; the `PREFILL|wall_ms` above is the
prefill call itself.  Control, same 512 prompt, per-token decode loop
(`--prefill` off): 86.5 / 86.5 / 86.5 tok/s, 11.6 ms/position.
**So the prefill path is +11% at n=512 and +0% at n=4096 -- and s4 says exactly
why: everything except the LM head is still a per-token call.**

## 2. Carried-state byte identity (the hard check)

512-token prompt, A = 512 calls to `orn_gpu2_eval_token` (the existing decode
loop), B = one `orn_gpu2_prefill`.  Both dump the FULL carried state.

```
STATE_MEMCMP|align=0|status=EQUAL|bytes=86835200|md5=2f527fe798a92119eadc70dd6b0fd123
STATE_MEMCMP|align=1|status=EQUAL|bytes=86835200|md5=2f527fe798a92119eadc70dd6b0fd123
```

86,835,200 bytes = 2 cards x (10 full-attention layers x K,V x 512 rows x 1 KiB
= 10,485,760 B  +  30 delta-net layers x (16*128*128 f32 state + 3*4096 f32 conv
ring) = 32,931,840 B).  0 bytes differ, and the md5 of the decode-path dump and
the prefill-path dump are the same value in BOTH align modes.  No sampling.

## 3. gen_ids after prefill == gen_ids of the all-per-token path

```
GEN32|align=0|status=EQUAL|first_diff=-1|A0_8=[17,20,21,15,15,15,15,15]
GEN32|align=1|status=EQUAL|first_diff=-1|A0_8=[17,20,21,15,15,15,15,15]
```

32 decode steps after the prompt, byte-identical id sequence, in both modes.
Nothing is batched in the arithmetic itself here (no block-reduction reorder),
so rel_l2 vs the per-token path is 0, not merely <1e-5: the batched-GEMM
tolerance in the ticket applies to the NEXT ticket, which will actually reorder.

## 4. Where a prefill position goes

All times ms per position, n=512, 3-rep medians, clean (no instrumentation).

| block | ms/pos | share |
|---|---|---|
| host issue of dense sub-layers (attn.cu 10 + deltanet.cu 30) | 0.732 | 7.0% |
| host issue of the MoE window (route, dispatch, GEMVs, wacc) | 0.807 | 7.7% |
| host issue of the 80 cross-card reductions | 0.132 | 1.3% |
| output_norm + LM head + logits D2H (ONE position in n) | 0.021 | 0.2% |
| **device time the host-issue timers cannot see** | **8.757** | **83.8%** |

Removing the per-token two-card rendezvous does NOT remove that 8.757 ms
(`align_ms` 4441.5 -> 0.0, wall 10.441 -> 10.445): it is not a host barrier, it
is device time distributed inside the layer.  Ranking of that device time from
one `--time-account=1` run (pos 1, card 0, INSTRUMENTED -- the markers serialise
the pipeline, so use the ORDER, not the absolute shares; card 0 busy 32.07 ms):

| device segment | ms | n | ms/launch |
|---|---|---|---|
| `moe_x_gate` (4 resident experts' gate+up GEMV) | 9.53 | 40 | 238 |
| `attn` (qkv+rope+attn+o, incl. delta-net) | 4.67 | 40 | 117 |
| `reduce` (zero-copy cross-card) | 2.31 | 80 | 29 |
| `moe_route_topk` | 1.09 | 40 | 27 |
| `moe_x_down` | 1.03 | 40 | 26 |
| `moe_shexp` + sh_gate/up/down | 2.01 | - | - |
| `lm_head` | 0.89 | 1 | 891 |
| `norm_post` / `resid` | 0.45 / 0.43 | 40/80 | - |

`lm_head` at 0.891 ms/position is the measured price of the 417 MB Q6_K
`output.weight` (2048x248320) at ~243 GB/s + the D2H, and in prefill it is paid
once instead of n times: 0.89 ms x 4095 = 3.6 s of the 48.3 s at n=4096.

## 5. What this says the next block is (the point of the table)

* **`moe_x_gate` is the single biggest device block** and it is a per-token GEMV
  over 4 x (gate,up) slabs -- i.e. it re-reads the same expert weights once per
  token.  `moe_batch` + `orn_gemm_q4k_rows` (G49/G50, already built and verified)
  amortise that across M rows; G50 measured 64x traffic reduction.  That is the
  next ticket, and it needs NO new kernel.
* `attn` (second) can only be batched by touching attn.cu, which is frozen.
* `reduce` (2.3 ms/position under instrumentation, 29 us x 80 launches) stays a
  per-token rendezvous until the reduce is batched over M rows too.
* MoE batching alone cannot exceed the ~30% `moe_x_gate` share of this
  instrumented profile; the honest expectation for the next ticket is a further
  1.2-1.4x on prefill, not 10x.  The 10x needs attention + delta-net batched,
  which means unfreezing attn.cu/deltanet.cu.

## 6. Gates

```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|q4k_ind<8,8> delta<=96 (tracked=2766)|instr=2826|delta=60|status=PASS
SASS_GUARD|q4k_ind<2,2> delta<=96 (tracked=348)|instr=414|delta=66|status=PASS
SASS_GUARD|q6k_ind<2,2> delta<=96 (tracked=396)|instr=396|delta=0|status=PASS
SASS_GUARD|summary|status=PASS
```

BARE 32-token gate, 3x (`--ids 760,6511,314,9338,369 --n-predict 32 --verbose`):
`gen_ids_equal=YES` three times, tok/s 86.97 / 85.38 / 83.49 (the environment
drifts run to run; each of these is one run, the gate is `gen_ids_equal`).

g1/g2/g4 (`ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0`, read-only):
`SECTION|g1|pass=23|fail=0`, `SECTION|g2|pass=9|fail=2`,
`SECTION|g4|pass=46|fail=0` -- g1 23/23, g2 9/11, g4 46/46, i.e. the same
numbers the ticket fixes, no regression from the patch.

## 7. Not done

* A batched MoE call site (s5 explains why the measurement reorders the plan).
* Batching the cross-card reduction over M rows.
* `--time-account` on the PREFILL path itself (the `ta` windows are emitted per
  step; a prefill run would need its own flush policy).
