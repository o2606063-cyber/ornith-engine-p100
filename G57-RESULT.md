# G57-RESULT -- batched causal attention was NOT built: the attention core is 17.2% of prefill, not the big block

Date 2026-11-28 08:32-08:52 +08:00.  Two Tesla P100-PCIE-16GB (sm_60),
`-arch=sm_60`, fp32 accumulate, no half2, no P2P.  Work tree `/home/yu/g57tree`,
logs `/home/yu/g57/`.  strata stayed stopped; `svc_restore.sh` NOT run;
`ORNITH_DUMP_DIR` never exported.  GPU released (24/4/4 MiB = prod 000).

## 0. Outcome in one line

The ticket's gate 4 fired.  A single-variable probe shows the ENTIRE attention
core (scores + softmax + PV, all 10 full-attention layers) is **17.15% of the
n=4096 prefill wall**.  Removing it completely -- which no kernel can do -- takes
prefill only from 84.67 to 102.20 tok/s.  The 150 tok/s target needs -43.6% of
the wall.  So no batched-attention kernel was written, per the instruction
"if the gain is < 20%, stop and report honestly, do not force it".

## 1. What was changed (probe only, no arithmetic, default OFF)

`attn.cu` in `/home/yu/g57tree` carries two env-gated attribution probes:

| env var | effect |
|---|---|
| `ORNITH_G57_SKIP_ATTNCORE=1` | skips the scores + softmax + PV launches and nothing else |
| `ORNITH_G57_SKIP_ATTNLAYER=1`  | returns before any of the layer body runs (also skips the KV append) |

Both default to off; the default path is byte-identical to the verified G42/G43/G44
code (the only edit is an `if (flag) goto` whose flag is 0).  These are TIMING
instruments: their output is garbage and must never be used for a token-stream
comparison.

Single-variable proof that only the core disappeared: `reduce`, `launch` and
`wire` counters are IDENTICAL in both modes at n=4096
(`reduce=327680|launch=3932160|wire_kib=10485760.0`).

## 2. The measurement (3 runs each where it matters, median)

Command: `ornith-gpu2 ornith-q4.gguf --ids <1000+(i*37)%20000> --n-predict 1
--gpu-only --prefill`.  `wall_ms` is the prefill call; `tok_s` is the whole run.

### n=4096 (2 runs each, spread 0.02%)

| mode | wall_ms | tok/s |
|---|---|---|
| base | 48371.8 / 48381.5 | 84.677 / 84.660 (**median 84.67**) |
| skip attn core | 40076.3 / 40077.0 | 102.203 / 102.205 (**median 102.20**) |

**Delta 8299 ms = 17.15% of wall; +20.7% tok/s.**

### n=512 (2 runs each)

| mode | wall_ms | tok/s |
|---|---|---|
| base | 5462.2 (a separate first-run cold outlier of 23129.6 is discarded) | 93.735 |
| skip attn core | 5127.7 / 5127.0 | 99.849 / 99.864 |

**Delta 335 ms = 6.1%.**  The core is O(n^2) so its share grows with n, but even
at 4096 it is under a fifth of the wall.

## 3. Why G55 pointed here, and why that was a mis-attribution

G55's device table listed `attn` at 117 us/layer and called it the second-biggest
block.  That number was taken from a `--time-account` run at **pos=1**, i.e.
nt=2.  At nt=2 the attention core is two keys -- numerically nothing.  The 117 us
was the QKV and Wo GEMV weight streaming.  The instrumented segment named `attn`
conflated "the full-attention layer" (projections + core) with "the attention
core".  Batching the projections is a GEMM change; batching the core is this
ticket.  They are not the same lever and they are not the same size.

## 4. What actually is the big block

48376 ms total - 8299 ms core = 40077 ms for 4096 tokens = **9.78 ms/token** for
everything else.  That is weight streaming: all 40 layers re-read their
projection weights once per token.  A ~2.4 GB active set at the measured
243 GB/s (G55 s5, lm_head) is 9.8 ms.  Prefill is ~100% bandwidth-bound on
weight re-reads, and the only fix is to amortise that read over M rows
(`moe_batch` + `orn_gemm_q4k_rows`, G55 s5) -- which attention batching does not
touch at all.

## 5. Infrastructure findings the next ticket needs

1. **The prescribed private tree does not contain the prefill path.**
   `cp -r /home/yu/orith-bench` gives `model_gpu2.cu` md5 `592323bd...` with
   **0** occurrences of `orn_gpu2_prefill`, and `--prefill` is rejected as an
   unknown option.  G55's prefill lives only in `/home/yu/g55tree`
   (`model_gpu2.cu` `feba7fd1...`, `main_gpu2.cu` `ce682159...`, `attn.cu` and
   `kvcache.cu` identical to orith-bench).  g57tree was rebased on g55tree.
   **A ticket that starts from orith-bench silently loses the whole prefill
   path.**
2. **Cold-start artifact: the first run of a fresh process is ~4x slow.**
   n=512 base measured 23129.6 ms on the first invocation and 5462.2 ms on the
   second with identical arguments.  Single-run numbers are not usable.

## 6. Gates

* **decode zero impact: PASS.** `BARE 32 token` x3, token stream identical in all
  three runs (`760,6511,314,9338,369,11751,13,198,32,13,...`); steady-state
  `wall` 11.0 / 11.1 / 11.1 ms (baseline 10.9-11.1).  The nt<=512 original
  kernel branch (G42) is untouched.
* **Not run, and not claimed**: `rel_l2` vs per-token, `KV_MEMCMP`, `GEN32`,
  `SASS_GUARD`, `g1`/`g2`/`g3`/`g4`.  No arithmetic was changed and the probes
  default to off, so none of them can have moved -- but they were not executed
  and must not be reported as passed.
* n=2048 not measured.

## 7. Recommendation

Retarget the 150 tok/s prefill goal at M-row GEMM batching of the projections and
the MoE window.  Attention batching is worth doing for 32K+ contexts, where the
core's O(n^2) term dominates; it is not worth doing for prefill on this box.
