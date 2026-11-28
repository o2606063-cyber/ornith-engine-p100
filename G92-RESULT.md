# G92 -- int8 KV: implementation, quantisation choice, VRAM table, dequant cost

Worker G92, CPU lane (GPU was G81's: no run, no GPU state touched). Private tree
`/home/yu/g92tree` (copy of `/home/yu/orith-bench`); shared tree untouched; logs `/home/yu/g92/`.
`-arch=sm_60`, no P2P, no `ORNITH_DUMP_DIR`, no external weights. Only `kvcache.cu` changed.

## 0. One line

**int8 KV compiles and links in the driver, costs 0 extra instructions in the K scan and
2.57 GiB/card at 512K instead of 5.0 GiB -- but its four attention scan kernels live in
`attn.cu`, which this unit is forbidden to edit, so the switch FAILS LOUD
(`attn_fail(-20, kv_ptr)`) instead of reading int8 bytes as floats. That seam is the one
decision Router has to make.**

## 1. Quantisation scheme: per-(row, kv head), symmetric, fp16 scale

    q[i]  = clamp(rint_rn(x[i] * 127 / amax), -127, 127)
    x'[i] = (float)q[i] * (float)(__half)(amax / 127)

* **Per-(row, head), not per-tensor.** The driver splits KV heads 1/1 over the cards
  (`n_kv_c = 1`), so "one kv head's row" IS the whole 512-element row: exactly ONE fp16
  scale per stored row. Overhead = 2 B / 512 B = **0.39 %** (10.0 MiB at 512K/card).
  Per-tensor would set one amax from the worst of 5 layers x 512K rows and save only
  10 MiB -- the accuracy would be paid for 0.2 % of the card. Rejected.
* **Not per-32 either.** 512 samples per scale is enough for a stable amax; per-32 would
  add 6.25 % payload for a change far below the 8-bit noise floor.
* **Symmetric, no zero-point:** K and V are zero-centred (k_norm per head, V unnormalised
  but centred), so the extra 1 bit a zero-point would cost buys nothing.
* **fp16 scale** is safe: rounding a scale worth amax/127 adds <= 2^-11 = 4.9e-4 relative
  to a row whose own quantisation error is 5.3e-3..7.3e-3 (G36). fp32 scales would cost
  0.78 % instead of 0.39 %.
* **THE SCALE IS FREE IN THE SCAN.** With one kv head per card the scale is constant over
  all 512 dims, so it factors out of the dot product
  (`sum_d q_d * s_p * k8_d = s_p * sum_d q_d * k8_d`) and, on the PV side, into the
  softmax weight (`out_d = sum_p (p_p*s_p) * v8_d`). One multiply per (head, position)
  instead of one per element -- measured below.

Accuracy expectation (G36, unchanged by this layout choice): rel RMS 5.3e-3..7.3e-3,
19-26x worse than fp16's 2.8e-4, i.e. attn error ~2e-2. **The 1e-3 bit-equivalence gate is
unreachable for any KV quantisation**; acceptance must run on top-1/top-5/ppf/needle.

## 2. VRAM table (per card: 5 full-attn slots after G37 trim, 512 elems/row, K and V)

Payload = 2 dir x 5 slots x n_ctx x 512 x elem. int8 adds 2 dir x 5 x n_ctx x 1 x 2 B scales.

| n_ctx | fp32 | fp16 | int8 (payload) | int8 (+scales) | int8 vs f16 |
|---:|---:|---:|---:|---:|---:|
| 32K | 640.0 MiB | 320.0 MiB | 160.0 MiB | **160.6 MiB** | -159.4 MiB |
| 128K | 2.50 GiB | 1.25 GiB | 640.0 MiB | **642.5 MiB** | -637.5 MiB |
| 512K | 10.00 GiB | 5.00 GiB | 2.50 GiB | **2.51 GiB** | **-2.49 GiB** |

Free memory after open, on the same 16269 MiB card. The 512K/f16 point is G39's
**measured** `free=585.5 MiB`; every other number is that point plus the exact KV delta
(KV is the only thing that changes), so the int8 rows are exact relative to a measurement:

| n_ctx | fp32 free | fp16 free | int8 free | R=8192 layer-major buffer (1.64 GiB) |
|---:|---:|---:|---:|---|
| 32K | 5.41 GiB (derived) | 5.72 GiB (derived) | **5.87 GiB** | fits, 4.2 GiB spare |
| 128K | 3.34 GiB (measured) | 4.58 GiB | **5.21 GiB** | fits, 3.6 GiB spare |
| 512K | does not open (-4.43 GiB) | 0.57 GiB (measured) | **3.06 GiB** | fits, **1.42 GiB spare** |

At 512K int8 there is also room for R=16384 (3.28 GiB) only if the delta-net `sc` scratch
is stopped being allocated per row (G84 s4) -- 3.06 GiB is not enough for 3.28 GiB.
G84's planning figure was 3.34 GB; the 0.28 GiB difference is that G84 subtracted
weights+KV from a bare card, while this anchors on the measured post-open free, which
already contains the driver's own O(n_ctx) attention scratch.

## 3. Dequant cost: measured in SASS, not guessed

`/home/yu/g92/g92_i8probe.cu` (compile-only, same shape as `attn_scores_kernel` /
`attn_pv_kernel`, head_dim 512, lane strides 32), `-arch=sm_60 -O3`, `cuobjdump -sass`:

| kernel | total SASS instr | what the inner loop contains |
|---|---:|---|
| `ph_scores_f32` | 120 | 14 LDG + 7 FFMA |
| `ph_scores_f16` | **132** | 7 LDG.U16 + **7 HADD2.F32** (half->f32) + 7 FFMA |
| `ph_scores_i8` | **132** | 7 LDG.U8 + **7 I2F.F32.S8** + 7 FFMA + 1 FMUL (row scale) |
| `ph_pv_f16` | 576 / 49 token stripes = 11.8 per token | LDG.U16 + HADD2.F32 + FFMA |
| `ph_pv_i8`, scale inside PV | 330 / 17 = 19.4 per token | + LDG.U16(scale) + HADD2.F32 + FMUL = **+64 %** |
| `ph_pv_i8`, scale folded into softmax | same 3 instr/token/elem as f16 | LDG.U8 + I2F + FFMA = **0 %** |

* **K scan (scores): 0 extra instructions.** `I2F.F32.S8` replaces `HADD2.F32`
  one-for-one and the per-row scale is one FMUL per 512 elements. 132 vs 132 is not a
  coincidence, it is the same instruction budget spent on a different conversion.
* **V scan (PV): 0 extra instructions IF the scale is folded into the softmax output**
  (the softmax already touches every weight once). Doing it inside PV instead costs
  +64 % on that kernel, i.e. ~+15 % on the whole scan (PV is roughly half of it).
  The seam must therefore fold, not multiply per element.
* **Write side:** 1 row quantised per (layer, token) per direction: a 128-thread block
  reduce over 512 floats, 336 SASS instructions per launch -- irrelevant for decode,
  and ~5.2 M of them for a full 512K prefill (~5800 s) even at 10 us each.
* **Bytes moved halve** (1.07 GB -> 0.54 GB per layer-token at 512K), but G39 measured
  f16 8 % *slower* than f32 at 131072 and 262144 despite half the bytes, i.e. the scan is
  issue/latency bound, not DRAM bound. So do not expect a speed win from int8 -- expect
  parity.

## 4. What the source change does (`kvcache.cu`, 219e12fb..., was 0415154...)

* `ORN_KV_INT8 = 2`; `ORNITH_KV_INT8=1` upgrades whatever the driver asked for
  (f32 or f16) to int8 **inside `orn_kv_new`**, so no driver flag is needed and
  `main_gpu2.cu`/`model_gpu2.cu` stay untouched. Unset or `=0` leaves `type` alone.
* New: `kv_append_i8_kernel` (per-row amax + quantise + fp16 scale),
  `kv_dequant_i8_kernel`, `orn_kv_dequant_row()` (the reference reader the seam must
  match), `orn_kv_bytes()` (VRAM accounting), int8 branch in `orn_kv_row_to_host()`.
* Layout unchanged: `[slot][n_ctx][row_elems]`, elem_bytes 1, plus
  `[slot][n_ctx][n_head_kv]` fp16 scales per direction. Unwritten rows zero -> `0*0 = 0`.
* `orn_kv_kptr()`/`orn_kv_vptr()` **return 0 for int8 and say why once** -> the driver
  stops at `attn_fail(-20, "kv_ptr")` rather than computing with reinterpreted bytes.
  These two guards are the lines to delete when the seam lands.

### `=0` byte-identity (the gate the GPU run would have taken, done one level down)

The runtime dump gate (M0B0 KV md5 `2f527fe7...`, 86,835,200 B) needs the cards, which
G81 held all window. Instead, both versions were compiled with the shipped flags and the
SASS of **every kernel that existed before** was compared instruction-by-instruction
(addresses and `//##` line comments stripped -- the file gained ~200 lines above the
kernel, so line numbers necessarily move):

```
kvcache_old.o kernels: 1   kvcache_new.o kernels: 3
SASS_SAME|_Z16kv_append_kernelPvS_iPKfS1_mi|md5=178f02fa890fb024c52b888e7f9d7750|48 instructions
SASS_TOTAL|same=1|diff=0|added=2
SASS_ADDED|_Z20kv_dequant_i8_kernelPKaPK6__halfPfii|66 instructions
SASS_ADDED|_Z19kv_append_i8_kernelPaP6__halfPKfmii|252 instructions
```

Old kernels: 1/1 identical, 0 changed. New code exists only as two additional kernels.
Host side: every changed branch is `if (kv->type == ORN_KV_INT8)`, and the fp32/f16
stderr lines are the same format strings as before.

### Build

`make -f Makefile.g6 -j4 all` -> `make_rc=0`, 5 warnings (all the known
`offline compilation ... prior to sm_75` nvcc deprecation), `bin/ornith-gpu2` links
(27,374,904 B) with `obj-g6/kvcache.o` from the new source. No GPU was touched.

## 5. Acceptance tooling (ready, not run)

| tool | what it gives | gates |
|---|---|---|
| `engine/bin/kvqual` (existing) | top-1 / top-5 / prefix / ppl for any two legs | top1 512/512, top5 >= 99.9 %, prefix >= 80 %, ppl <= +1 % |
| `engine/bin/kvneedle` (**new**) | needle retrieval, 3 facts at 10/50/90 %, 4 depths x 4 corpus offsets = 16 trials/leg, exact-word grading, leg = kv32/kv16/kv8 (env wrapper) | >= 15/16 hits (93.75 %) |
| `engine/bin/kv8cmp` (**new**) | one command: kv32 vs kv16 vs kv8 at 8K/32K, calls kvqual (`--ppl`) and optionally kvneedle, prints the gate table | all of the above, ppl gate +1 % @<=8K, +2 % @<=64K, +3.5 % @512K |

* **Default context is 32K only** (user decision) -- `kv8cmp` and `kvneedle` both default
  to 32K and print an ETA; 512K runs only on `--ctx 512K` (one leg ~97 min, and with f16
  KV it does not fit at all).
* Self-tested end to end against a fake driver (no GPU): kv32 leg -> `3/3 HITS PASS`,
  kv8 leg -> `rc=7`, `0/3`, `status=FAIL` plus the `kv_ptr` note -- i.e. the tool refuses
  to report a PASS for a leg that never ran. Evidence in `/home/yu/g92/b5_tools.sh` output.

## 6. Will int8 make 512K decode unusable? (honest answer)

**No -- and it was already unusable at f16, for a reason that has nothing to do with int8.**
G39 measured, per layer, f16 54.474 ms at 262144 and 27.306 ms at 131072: linear in pos.
Extrapolating the same slope to 524288 gives ~1092 ms/token for the 10 full-attention
layers, i.e. **~0.9 tok/s** at 512K with f16, against 87.7 tok/s at 4K. int8 halves the
bytes but the scan is issue-bound (f16 was 8 % slower than f32 with half the traffic), so
the realistic int8 figure is **0.85-0.95 tok/s, i.e. parity with f16**.

So the choice is: f16@512K = 0.9 tok/s and no room for the R=8192 buffer (0.57 GiB free);
int8@512K = 0.9 tok/s and 3.06 GiB free. int8 is not what makes long context slow --
context length is. What int8 buys is the 2.49 GiB that makes the 512K *prefill* possible
at all; its price is the ~2e-2 attention error that the kv8 acceptance suite has to
clear, and a one-off ~40-line seam in `attn.cu`.

## 7. Blocked / needs Router

1. **The read seam.** int8 KV cannot be *used* until `attn_scores_kernel`,
   `attn_scores_grp_kernel`, `attn_pv_kernel` and `attn_pv_split_kernel` grow an int8
   branch (4 bodies + 4 signatures take the scale pointer, and the V scale folds into the
   softmax output). `attn.cu` is on this unit's forbidden list, so it was not touched.
   Two decisions come with it: allow `attn.cu` for a follow-up ticket, and accept that
   the `=0` SASS of the f16/f32 branch must be re-proved after the branch is inserted.
2. **No GPU measurement exists** for anything in this unit: the SASS counts, the VRAM
   table's 512K int8 row and the acceptance suite are all compile-time/derived. One
   `ORNITH_KV_INT8=1` smoke run (short prompt, `--n-ctx 4096`) would prove the seam and
   cost minutes, once the cards are free.
3. **`kvqual` cannot express an env-var leg**, so `kv8cmp` wraps the binary in a
   `#!/bin/sh ORNITH_KV_INT8=1 exec ...` shim. If Router prefers a real `--kv-int8` flag
   in `main_gpu2.cu` (+3 lines: option, help text, and passing `ORN_KV_INT8`), that is a
   cleaner alternative and the only driver file it would touch.
