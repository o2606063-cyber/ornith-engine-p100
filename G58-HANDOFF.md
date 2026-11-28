# G58 HANDOFF -- prefill is now in the SHARED tree; the M-row GEMM wiring is NOT done

Date 2026-11-28 08:41-09:15 +08:00. Work tree `/home/yu/g58tree` (clone of
`/home/yu/g55tree`), logs `/home/yu/g58/`. strata stayed stopped, `svc_restore.sh`
NOT run, `ORNITH_DUMP_DIR` exported ONLY for the g1/g2/g3/g4 selftest, pointing
at the read-only `/home/yu/ornith-dumps/g0`. GPU released after the runs.

## 0. What this ticket did and did not do

DONE, and it was the blocking problem:

* `/home/yu/orith-bench` had NO prefill at all (`model_gpu2.cu` md5 `592323bd`,
  `orn_gpu2_prefill` count 0, `--prefill` an unknown option). Every ticket that
  started from the shared tree silently lost the whole verified prefill path.
* The G55 prefill patch is now INSTALLED in `/home/yu/orith-bench` and verified
  there end to end.

NOT DONE: the M-row GEMM batching. `model_gpu2.cu` still contains ZERO calls to
`orn_gemm_q4k*` / `orn_moe_group*`:

```
$ grep -c "gemm_q4k\|moe_batch\|orn_gemm_q4k\|orn_moe_group" model_gpu2.cu
0
```

Section 4 says exactly why that is a bigger job than the ticket assumed, and
section 5 says what the measurements below change about the plan.

## 1. The merge that landed in the shared tree

| file | shared tree before | now (= g55tree/g58tree) |
|---|---|---|
| `model_gpu2.cu`  | `592323bd...` | `feba7fd1...` |
| `model_gpu2.cuh` | `cf2abccf...` | `8c09cc26...` |
| `main_gpu2.cu`   | `98c81e58...` | `ce682159...` |

Backups: `*.pre-G55` next to each file in `/home/yu/orith-bench/engine/cuda/`
(md5s above, left column). Process used: src md5 assert -> shared-tree md5 assert
-> backup -> install -> post-install md5 assert -> `make -f Makefile.g6 -j8` ->
`--dry-run` -> real end-to-end run. `--prefill` and `--kv-dump` are now both
accepted by the shared tree's binary; `--bogus-flag` is still rejected.

NOTE FOR THE NEXT TICKET: the prefill patch is THREE files, not one.
`main_gpu2.cu` owns `--prefill` / `--kv-dump` and `model_gpu2.cuh` declares
`orn_gpu2_prefill()`. Installing only `model_gpu2.cu` gives you a tree that
compiles and still has no `--prefill`.

## 2. Verification of the merged tree (all on /home/yu/orith-bench)

Prefill byte identity, 512-token prompt, A = 512 per-token `eval_token` calls,
B = one `orn_prefill`, full carried state both cards:

```
KV_MEMCMP|status=EQUAL|bytes=86835200|md5=2f527fe798a92119eadc70dd6b0fd123
GEN32|status=EQUAL|n=32|first_diff=-1|A0_8=[17,20,21,15,15,15,15,15]
```

Same 86,835,200 B and same md5 as G55 reported, so the merge is byte-neutral.
The shared tree's own `--prefill --kv-dump` output is `cmp`-identical to the
g58tree decode-path dump.

Gates, merged tree:

```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|summary|status=PASS
SECTION|g1|pass=23|fail=0     SECTION|g2|pass=9|fail=2
SECTION|g3|pass=7|fail=0      SECTION|g4|pass=46|fail=0
```

`g2`'s two failures are the two known attn replay cases (L07 1.268e-03,
L11 1.065e-03), i.e. the expected 9/11. `g3` reads 6/7 when the four sections run
in one process and 7/7 when run alone (`--section g3`); the ticket's "g3 single
run" caveat is real, and the 6/7 is cross-section interference, not a delta --
`bin/gpu-selftest` does not even link `model_gpu2.o`.

Decode is untouched: `BARE 32 gen_ids_equal=YES` 3/3, last-step `wall=11.1 ms`
(ticket band 10.9-11.1), `gen_ids (12)` identical across 3 runs.

## 3. Baseline prefill, re-measured in g58tree (this is the number to beat)

4 reps per size, first rep discarded per the cold-start rule, median of the last
3. `wall_ms` is the prefill call; `tok_s` is the whole run including the 11.4 s
load.

| n | wall_ms (median) | tok/s | ms/token | launches/token |
|---|---|---|---|---|
| 512  | 5349.4 | **95.71** | 10.448 | 960 |
| 2048 | 23556.2 | **86.94** | 11.496 | 960 |
| 4096 | 48286.1 | **84.83** | 11.786 | 960 |

Spread is under 0.1% across reps; `reduce` = 80/token, `wire` = 2560 KiB/token
at all three sizes. The 4x cold-start outlier G57 saw did NOT reproduce here
(first rep of every size is within 0.05% of the median), so it is a first-ever
run effect, not a per-size one.

## 4. Why the batching is not a 15-minute wiring: every projection is inside a TU

The per-token GEMVs the ticket lists are not called from `model_gpu2.cu`. They
are welded into two monolithic TU entry points:

* `attn.cu: orn_attn_layer_decode()` (called from `g6_dense()` at
  `model_gpu2.cu:3193`). One function does, in order: rmsnorm -> wq/wk/wv GEMV
  (`matvec_any`) -> q/k norm -> iMRoPE -> `orn_kv_append` -> scores/sm/PV ->
  sigmoid gate -> Wo GEMV. There is no seam to hand a precomputed QKV matrix to.
* `deltanet.cu: orn_deltanet_token()` (`deltanet.cu:1205`). Same shape: rmsnorm
  -> qkv GEMV -> conv -> the scan (the part the discipline forbids touching) ->
  gate -> out GEMV.
* MoE: `g6_moe()` (`model_gpu2.cu:4547`) launches one GEMV per expert slab
  (`_ind` path), 3 per slab; plus `g6_moe_ab()` at 4255.

So "swap the GEMV call for a GEMM call" has no call site to land on. To batch a
projection you must first SPLIT each TU into `projections(X[M][K]) -> Y[M][N]`
and `core()` (the serial part: rope+append+softmax+PV for attention, the scan for
delta-net), and the serial core then has to run per token over rows of the
batched output. That is a two-file surgery plus a new layer-major driver, not a
call-site edit. The driver is the other half: the layer body is inside
`g6_eval_token_int()` (`model_gpu2.cu:5094`) and is token-major (40 layers
inside a per-token call). Batched projections require the inverse nesting --
`for L in 40: batched GEMM over all M rows; then the serial core over M rows` --
which means the layer body has to be lifted out of the eval-token function.

Estimate for whoever picks this up: 2-4 h, dominated by the attn.cu/deltanet.cu
split and by re-proving the gates. Do NOT start it with less than that.

## 5. What the numbers say about the ticket's premise (read before sizing it)

The ticket's premise is "the remaining 9.78 ms/token is 40 layers x re-reading
the projection weights ~2.4 GB @ 243 GB/s, so prefill is 100% weight-bandwidth
bound". The first two claims reproduce; the third does not. From the dry-run and
the arena:

```
card weight TOTAL       = 10,477,308,672 B (9.758 GiB)
/ 40 layers             =  256.7 MB per layer per card
/ 128 local experts     =    2.006 MB per expert (gate+up+down, Q4_K)
```

A token touches only its routed slabs: k=8 over EP2 by `e & 1`, so ~4 slabs per
card (the code's own comment warns the split is NOT parity-balanced: 0..8).
So per token per card, experts cost ~4 x 2.006 MB x 40 = **321 MB**, plus the
dense sublayers (10 x attn QKV+Wo, 30 x dn_qkv+ssmout) ~ **200 MB**, i.e. about
**0.5 GB per token per card**, not 2.4 GB. At 11.786 ms that is **~44 GB/s
effective**, against a P100-16GB HBM2 peak of 732 GB/s -- about 6%.

Two consequences:

1. The binding constraint per token is not HBM saturation. It is 960 launches per
   token (480/card) at **12.3 us average each**: small-GEMV latency and
   occupancy. Batching fixes that too, so the ticket's conclusion stands, but the
   reason matters for what to expect.
2. The reachable reduction is NOT 4096x, and the right figure is different for
   the two families:
   * MoE, once token-gathered (`orn_gemm_*_rows`): each local expert only sees
     its own rows, ~M*k/2/128 = ~128 rows at n=4096, so ~ONE M-tile per expert.
     The whole 9.79 GiB arena is streamed about once per card per RUN, ~10.5 GB,
     ~26 ms at 400 GB/s. That is the "64x" G50 measured, and it is the real
     number for the expert slabs.
   * dense projections (attn QKV/Wo, dn_qkv/ssmout, shared expert): genuinely
     M-row, so the traffic is (M/BM) x their size; but they are already
     compute-bound at BM=128 (arithmetic intensity 2*BM/0.5625 = 455 FLOP/B
     against a P100 balance of ~11), so traffic stops being the constraint.

   MEASURED kernel efficiency, not a paper figure (`bin/g49-selftest`, real
   Q4_K/Q6_K tile kernel, this box, M=4096):

   ```
   q4k gate/up M=4096 N=512  K=2048   2.2621 ms   3.797 TFLOPS = 39.9%nom / 46.2%meas
   q6k down    M=4096 N=2048 K=512    2.1318 ms   4.029 TFLOPS = 42.3%nom / 49.0%meas
   # MEASURED attainable fp32 FMA peak right now = 8.224 TFLOPS (86.4% of nominal)
   ```

   Sizing with that: ~1.8 GFLOP/token/card (routed experts ~1.0, dense+shared
   ~0.8) x 4096 tokens = **7.4 TFLOP per card**. At the measured 3.8 TFLOPS that
   is **~1.9 s per card**, against a 10.2 s budget for 400 tok/s. The two cards
   run in parallel. So the 400 tok/s target has roughly 5x of headroom and is
   reachable in the compute-bound regime -- the cap comes from GEMM efficiency,
   not from HBM. Contradiction check: the CURRENT path's own traffic,
   0.5 GB/token/card x 4096 = 2.0 TB at the 44 GB/s above = 46 s, which is the
   measured 48.3 s. The model is consistent in both directions.

## 6. The gate conflict the next ticket MUST resolve first

Gate 1 wants `KV_MEMCMP` EQUAL over 86,835,200 B; gate 3 allows rel_l2 < 1e-5
because "batched GEMM changes the fp32 addition order". Those two are mutually
exclusive for a genuine M-row GEMM: the moment the QKV projection reduces in
tile order instead of GEMV order, K and V change in the last bits and the byte
compare fails. The per-token path is bit-exact today (md5 `2f527fe7`) and that is
the value the merge preserved.

Before writing code, decide:

* (a) keep gate 1 only for the UNBATCHED path, and gate the batched path on
  `GEN32 EQUAL` + `rel_l2(KV) < 1e-5`; or
* (b) require the batched projection to be bit-identical to `orn_matvec_q4k`
  (needs the GEMM to reduce over K in the same order -- unverified, and it would
  probably cost the tiling that makes the GEMM fast).

Recommend (a), and measure `rel_l2` on the KV dump rather than on synthetic
vectors.

## 7. Left in place

* `/home/yu/g58tree` -- clone of g55tree, built, verified, all G55 code intact.
* `/home/yu/g58/` -- logs `A.*` `B.*` (the 512 A/B), `base_<n>_<rep>.log`
  (baseline), `bare_*.log`, `selftest.log`, `ids512/2048/4096.txt`.
* `/home/yu/orith-bench` -- the merge target, rebuilt, gates re-run there.

ASCII only, LF only.
