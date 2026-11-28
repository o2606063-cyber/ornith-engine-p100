# G80 - Prefill Study: llama.cpp vs Strata

Read-only study. No source modified, no build run, no GPU touched, no model downloaded.

## 0. Provenance of what was read (IMPORTANT)

Both trees are on the target host (192.168.50.127, "debian", Linux 6.12).

| Tree | Path | VCS identity |
|---|---|---|
| llama.cpp | `/home/yu/llama.cpp-gp100-master/` | **No `.git` present** - `git log`/`git describe` both fail with "not a git repository". No commit/tag can be reported. File mtimes 2026-08-30 (tree), build/ 2026-10-31. |
| Strata | `/home/yu/src/Strata-0.2.18/` | **No `.git` present** either. Version is from the directory name (0.2.18) and docs self-identify as 0.2.x. |

So: **I cannot give you commit hashes.** What I *can* pin is the tree content, which
matters more here because the llama.cpp copy is a **fork whose CUDA mmq layout has been
refactored away from upstream**:

- `ggml/src/ggml-cuda/mul-mat-q.cu` does **not** exist. The work is split into
  `mmq.cu` + `mmq.cuh` + `mmq-load-tiles.cuh` + `mmq-vec-dot.cuh` +
  per-arch `mmq-config-*.cuh`.
- `dequantize_mul_mat_vec` **no longer exists anywhere** in `ggml/src/ggml-cuda/`
  (grep returns nothing). The GEMV side is `mmvq.cu` (`mul_mat_vec_q`, line 546).
- There are **Pascal-specific MMQ configs**: `mmq-config-pascal-older.cuh` (sm_60,
  i.e. P100) and `mmq-config-pascal-dp4a.cuh` (sm_61+). See section 2.5 - this
  matters directly for us.
- Extra model files vs upstream: `src/models/delta-net-base.cpp`,
  `src/models/qwen35moe.cpp`, `src/models/qwen35.cpp`, `src/models/qwen4exp.cpp`.

All line numbers below are **as read from these two trees** and are labelled with which
tree they come from. If anyone quotes different line numbers they are reading a
different copy.

---

## 1. llama.cpp prefill: data flow

### 1.1 Which layers are batched

`llama.cpp-gp100-master` `src/models/qwen35moe.cpp`:

- Line 173 (loop `for (int il = 0; il < n_layer; ++il)`), lines 193-199:

```
if (hparams.is_recr(il)) {
    cur = build_layer_attn_linear(inp->get_recr(), cur, il);   // gated delta net
} else {
    cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
}
```

- Line 179: `auto * inp = build_inp_mem_hybrid();` - a **hybrid memory**: KV cache for
  full-attn layers, recurrent state for the delta-net layers.

The recurrent layer body `build_layer_attn_linear` is **fully batched, not per-token**.
Line 379 asserts it:

```
GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
```

and every tensor in it is shaped `[..., n_seq_tokens, n_seqs]` (e.g. lines 387, 394,
404, 478, 484). The projections `build_qkvz` / `ssm_beta` / `ssm_alpha` / `ssm_out`
(lines 382, 386, 393, 488) are all `ggml_mul_mat` over the whole `n_tokens` batch.

**Conclusion for Q2: llama.cpp does NOT keep recurrent layers token-by-token during
prefill.** It batches them, and it does so with a *different algorithm* than decode.
See section 3.

### 1.2 The kernel chain for a prefill ubatch

per layer:
1. `build_norm` (RMSNorm) -> `ggml_rms_norm`
2. full-attn layer: `build_lora_mm(wq, ...)` -> quantized matmul (`mul_mat_q` / MMQ
   when it qualifies, else `mul_mat_vec_q` / dequant+cuBLAS depending on shape)
3. recurrent layer: `build_qkvz`, `ssm_beta`, `ssm_alpha` (same quantized matmuls),
   `ggml_ssm_conv` (line 419), `ggml_silu` (422), `ggml_l2_norm` (456-457),
   then `build_recurrent_attn` -> delta-net (section 3), then gated norm
   (`build_norm_gated`, 481), then `build_lora_mm(ssm_out, ...)` (488)
4. MoE FFN: `build_layer_ffn` -> `build_moe_ffn` (lines 497-545) with
   `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` + a shared expert
   (`ffn_{gate,up,down}_shexp`) gated by `ffn_gate_inp_shexp`

So the batch is organised as **one ubatch of n_tokens, all layers**, i.e. exactly the
"layer-major over a full ubatch" shape we already have. llama.cpp does *not* do
anything exotic in scheduling that we are missing. The differences from us are in
(a) the quantized GEMM algebra (section 2), and (b) the delta-net recurrence
algorithm (section 3).

---

## 2. The dequant + accumulation algebra (Q1 - the core question)

### 2.1 Answer up front

- **It folds the min. It does NOT materialise `b = ds*q - mn` per weight.** Both GEMV
  and GEMM use a two-accumulator form.
- **It is the SAME algebra in GEMV and GEMM.** This is the big one - see 2.3.
- Accumulator is **float** (`float sum[...]`), integer `dp4a` only for the inner
  32-wide products on sm_61+.
- Accumulation chain over K is a **plain sequential `+=` into a per-(row,col)
  accumulator**, tiled at `MMQ_ITER_K = 256`. There is **no cross-lane reduction tree
  in the GEMM**; the tree exists only in the GEMV.

### 2.2 The GEMM (MMQ) algebra, for a K-quant

`llama.cpp-gp100-master` `ggml/src/ggml-cuda/vecdotq.cuh:533-558`
(`vec_dot_q4_K_q8_1_impl_mmq`) - quoted verbatim:

```
float sumf_d = 0.0f;
float sumf_m = 0.0f;
for (int i = 0; i < QR4_K*VDR_Q4_K_Q8_1_MMQ/QI8_1; ++i) {
    int sumi_d = 0;
    for (int j = 0; j < QI8_1; ++j) {
        sumi_d = ggml_cuda_dp4a((v[j] >> (4*i)) & 0x0F0F0F0F, u[i*QI8_1 + j], sumi_d);
    }
    const float2 ds8f = __half22float2(ds8[i]);
    sumf_d += ds8f.x * (sc[i] * sumi_d);
    sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
}
const float2 dm4f = __half22float2(dm4);
return dm4f.x*sumf_d - dm4f.y*sumf_m;
```

Three things to note:

1. `sumf_m` is the **folded min term**: `ds8f.y` is a *precomputed partial sum of the
   activation block* (see 2.3), multiplied by the packed min nibble `m[i]`. No
   per-weight `b` is ever formed. This is algebraically our GEMV's
   `-dmin*mn*SUM(x)` trick, not our GEMM's `b = ds*q - mn`.
2. `ds8f.y` is stored as **fp16** (`half2 ds` in `block_q8_1`), so the partial sum is
   rounded to fp16 once, in the quantize kernel, per 32-value block.
3. The return is a two-term `d*sumf_d - dmin*sumf_m`.

`llama.cpp-gp100-master` `mmq.cuh:27-46` documents the structure:

```
// The scales multiplied with the quantized data are equal to the unquantized values.
// The partial sums are obtained by summing up a subgroup of the contained values
//     (prior to quantization) and are only needed for performance reasons.
```

That comment is the design statement: the min is carried as a **separate partial-sum
channel**, never folded back into the weights.

### 2.3 Is the GEMV the same algebra? YES - and this is the decisive fact

`llama.cpp-gp100-master` `ggml/src/ggml-cuda/vecdotq.cuh:508-530`
(`vec_dot_q4_K_q8_1_impl_vmmq`, the GEMV path):

```
float sumf_d = 0.0f;
float sumf_m = 0.0f;
for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
    const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;
    const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0));
    const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+1], ggml_cuda_dp4a(0x01010101, u[2*i+0], 0)); // sum of u
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);  // multiply constant part of q4_K with sum of q8_1 values
}
const float2 dm4f = __half22float2(dm4);
return dm4f.x*sumf_d - dm4f.y*sumf_m;
```

Put the two side by side. **Identical structure**: `sumf_d`/`sumf_m` pair, same
`d8[i]*(dot*sc[i])` and `d8[i]*(sumU*m[i])` terms, same `d*sumf_d - dmin*sumf_m`
finish. The *only* differences are:

| | GEMV (`_impl_vmmq`) | GEMM (`_impl_mmq`) |
|---|---|---|
| sum of activations | `dot2` = **exact integer** dp4a against `0x01010101` | `ds8f.y` = **precomputed fp16** partial sum |
| outer reduction | per 32-value group, `QR4_K` steps, then warp tree | per 32-value group, `VDR` steps, then sequential `+=` into `sum[]` |
| cross-lane reduction | **yes** - `warp_reduce_sum<warp_size>` at `mmvq.cu:718` | **no** - `sum[]` is per-thread, per-element |

So: **same algebra, different reduction topology.** The min is folded in both. Our
root-cause item (3) - "dequant algebra differs between GEMV and GEMM" - **is not the
reason llama.cpp gets away with it, because in llama.cpp the algebra does not differ.**
llama.cpp unified it deliberately.

What *does* differ in llama.cpp is the summation tree, and it differs in exactly the
same way ours does: the GEMV has a warp tree, the GEMM does not. **llama.cpp's prefill
GEMM is therefore not bit-identical to its decode GEMV either.** It just does not care.

### 2.4 Accumulation chain length, and the property we are missing

`llama.cpp-gp100-master` `mmq.cuh:9`: `#define MMQ_ITER_K 256`.

`mmq.cuh:903-940`: `float sum[J*I / (nwarps*warp_size)] = {0.0f};` then

```
for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
    load_tiles(...);
    vec_dot(tile_x, tile_y, sum, 0);            // K in [0, 128)
    vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K); // K in [128, 256)
}
```

So the per-output chain is: one `float` accumulator, `+=` once per 32-value group
(after the integer dp4a collapses 32 products), stepping K in ascending order in
tiles of 256. Chain length for K=2560 is 80 float `+=` steps per output element.
**No tree, no split-K, no second level** - on Pascal, see below.

`mmq.cuh:163-164` is the sentence that matters most for our problem:

```
// Config options for the MMQ kernel.
// Should not affect results, only speed/register pressure/shared memory use.
```

Read that as a *contract*: tile width `I`, batch tile `J`, thread count, `K_vram`
tiling, stream-k are all required to be **result-neutral**. Why can they claim that?
Because every output element `(row, col)` is accumulated by **one** accumulator over K
in a **fixed ascending order**, and changing `J` (how many tokens ride in the tile)
changes *which thread* owns `(row,col)`, not *the order of operations on that
element*. Hence:

> **llama.cpp's MMQ is bit-identical for any batch size / tile shape.**

That is precisely the invariant we lost. Our batched GEMM is 2.918e-6 vs fp64 while our
GEMV is 6.4e-07 - but worse, the GEMM's per-element value **changes when the batch
size changes**, because the reduction tree shape is a function of the tiling. That is
what turns into context-length-dependent quality drift through the recurrence, not the
4.5x accuracy gap by itself.

### 2.5 Pascal / P100 specifics

`mmq.cuh:216-217` includes both `mmq-config-pascal-older.cuh` and
`mmq-config-pascal-dp4a.cuh`; `mmq.cuh:273-278` selects:

```
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
...
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return ggml_cuda_mmq_get_config_pascal_dp4a(type, J, fallback);
#else
    return ggml_cuda_mmq_get_config_pascal_older(type, J, fallback);
```

`mmq-config-pascal-older.cuh:1-48` shows full MMQ coverage for Q1_0/Q2_0/Q4_0/Q4_1/
Q5_0/... with `MMQ_ITER_K` (256) K-tiling, `J` from 8 to 64, and the 7th config field
(`stream_k`) **false throughout**.

Two caveats I must flag honestly:
- P100 is `sm_60`. `__dp4a` is `sm_61+`, so on P100 the integer-dp4a inner product is
  **not available** and the `pascal-older` tier is taken. I read the *config tables and
  the arch switch*, but I did **not** read the non-dp4a inner-product implementation,
  so I cannot state what arithmetic P100 actually executes in MMQ (it is presumably an
  FFMA or 4x int8 fallback). **This gap matters for us and should be closed before we
  copy anything** - it is the one place where our P100 could legitimately diverge from
  the P40-class measurements.
- No stream-k on Pascal, so no split-K, so no second accumulation level. llama.cpp's
  "two-level accumulation" (which we tried, and which plateaued) simply is not in play
  at our tier - consistent with our finding that deeper trees did not help.

---

## 3. llama.cpp's handling of delta-net / recurrent prefill (Q2)

**This is the most important structural finding of the study.**

`llama.cpp-gp100-master` `src/models/delta-net-base.cpp:425-447`, `build_delta_net`:

```
const int64_t n_seq_tokens = q->ne[2];

if (n_seq_tokens == 1) {
    if (cparams.fused_gdn_ar) {
        return build_delta_net_fused(q, k, v, g, b, s, il);      // LLM_FUSED_OP_GDN_AR
    }
    return build_delta_net_autoregressive(q, k, v, g, b, s, il);
}

if (cparams.fused_gdn_ch) {
    return build_delta_net_fused(q, k, v, g, b, s, il);          // LLM_FUSED_OP_GDN_CH
}

return build_delta_net_chunking(q, k, v, g, b, s, il);
```

Two **different algorithms**, selected purely on `n_seq_tokens`:

- **decode (n=1)** -> `build_delta_net_autoregressive`, `delta-net-base.cpp:289-371`:
  the textbook per-token delta rule - `s = s*exp(g)`, `sk = sum_rows(s*k)`,
  `d = (v - sk^T)*b`, `s += k*d^T`, `o = sum_rows(s*q)` (lines 339-366). It asserts
  `n_tokens == 1` at line 305.
- **prefill (n>1)** -> `build_delta_net_chunking`, `delta-net-base.cpp:16-287`: the
  **chunkwise-parallel delta rule**. `const int CS = kda ? 16 : 64;` (line 61), pad to
  `n_chunks` (63-64), `ggml_cumsum` over the decay (89), build a `decay_mask` via
  `sub`+`tri(LOWER_DIAG)`+`exp` (132-135), `kq`/`kb` matmuls (139-144), triangular
  inverse via `ggml_solve_tri` (166), then a sequential loop **over chunks** (line 235)
  carrying `s` forward: `v' = ch_k_cd @ s`, `v_new = ch_v - v'`, `v_attn`,
  `attn_inter = s @ ch_q_g_exp`, `s = s * g_last_exp + kgv`.

So the answer to "does it batch the recurrence or keep it per-token" is: **it batches,
via a chunked (chunkwise-parallel) reformulation with chunk size 16 or 64**, and the
per-token form is used *only* when `n_seq_tokens == 1`.

And the crucial follow-on: **the two are mathematically equivalent but arithmetically
completely different.** The chunked form computes `exp(cumsum)` differences, a
triangular solve, and products against a chunk-summary state; the AR form does 4
elementwise steps per token. There is no possible way these agree bitwise in general.

`llama.cpp-gp100-master` `src/llama-cparams.h:42-43` and `src/llama-context.cpp:232-233`
show they are tracked as two independent capabilities:

```
bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
bool fused_gdn_ch;       // use fused gated delta net (chunked)
```
```
cparams.fused_gdn_ar = true;
cparams.fused_gdn_ch = true;
```
resolved independently at `llama-context.cpp:561-562` via
`llm_fused_op_gdn_ar_probe` / `llm_fused_op_gdn_ch_probe`.

**So: llama.cpp runs a numerically DIFFERENT recurrence in prefill than in decode, on
every single prompt, by design, and selects it automatically with no opt-in flag.**
There is no special-casing of "recurrent layers are dangerous, keep them per-token".

### 3.1 State advance

`llama_memory_recurrent` exists (`src/llama-memory-recurrent.cpp/.h`) and
`src/llama-memory-hybrid.cpp` is what `build_inp_mem_hybrid()` at
`qwen35moe.cpp:179` uses. The state is advanced as part of the graph: the chunked
builder returns `{o, s}` (line 286) and `build_delta_net_chunking` rewrites `s` in place
per chunk (lines 271-272). I did **not** read `llama-memory-recurrent.cpp` line by line,
so I will not claim details of the host-side state ring. What I can state from
`qwen35moe.cpp:406-407, 415-420` is that the conv state and ssm state are read from the
per-layer recurrent memory and the updated state is a view into the same fused result.

---

## 4. Strata's prefill (Q3)

Tree: `/home/yu/src/Strata-0.2.18/`, code in `engine/src/prefill/`.
**Strata vendors llama.cpp**: `engine/third_party/strata-llama/` (seen via
`third_party/strata-llama/ggml/src/ggml-sycl/gemm.hpp`).

### 4.1 What `--prefill auto` and `--pipeline-windows` actually mean

Be careful - the task statement conflates two different things:

- **`--prefill N` = prompt chunk size in tokens.** `auto` = a planner picks it.
  `docs/DETAILS.md:346-351`: "When the page cache is smaller than the file set, a
  planner picks the chunk and ring with the fewest predicted bytes read per prompt ...
  It prints `chunk 8192 -> 3840, ring 96 -> 96` ... `--prefill N` and
  `STRATA_PREFILL_RING` always win." So `auto` is an **I/O-byte-budget** optimizer
  (host RAM / page cache / PCIe link / drive class), *not* a numerics heuristic.
  Chunk sizes seen in the tree: 512, 1024 (the streaming floor,
  `prefill.cpp:369-371`), 2048, 4096, 8192, and `--prefill auto:32768` in
  `docs/AMD_HIP.md:795`.
- **`--pipeline-windows N` is a LAYER-SPLIT decode/verify overlap switch, not a
  prefill chunking switch.** `docs/MULTI_GPU.md:180-189`: "`--pipeline-windows 2` lets
  the first card start the next verify window while the last card still verifies this
  one." It is about cross-card pipelining in a layer split. `docs/SECOND_GPU.md:66`
  notes it conflicts with something else. So `--prefill auto --pipeline-windows 4` is
  not "4-way chunk pipelining" - it is auto chunk size plus a 4-deep cross-card window
  on a layer split. Benchmarks in `docs/bench-results/` even show it is often a
  **loss** on NVIDIA (`-5..-13%` with MTP stage 0, `+5%` code at noise level).

### 4.2 The quantized-weight GEMM: dequant to BF16 scratch, then cuBLAS

`engine/include/strata/prefill/gemm.hpp:1-6` - the design statement:

```
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W
// row-major (the GGUF / pack layout) and FP32 outputs.  Weights are BF16 on the device -
// either already (the pack's BF16 tensors) or dequantized from their native GGUF blocks
// into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core
// GEMM through cuBLAS.
```

This is the key architectural difference from us:

> **Strata does not do dequant-inside-the-K-loop for dense projections at all.** It
> materialises the whole dequantized weight into a reusable BF16 scratch, then calls
> cuBLAS on BF16 operands. The dequant cost is paid **once per weight per chunk**, not
> once per weight per output element.

`gemm.hpp:37-39` gives the per-arch dispatch: sm_80+ BF16 tensor cores; Volta converts
both to FP16 tensor cores; **Pascal widens both to fp32 (`cublasSgemm`)**.

`gemm.hpp:58-59`: MMQ exists but is **opt-in** for dense:
"On an MMQ build a beta = 0 product whose type is covered, whose K is a multiple of 256
values and whose matrix fits the card's shared memory runs through **llama.cpp's int8
MMQ** instead (opt-in: `STRATA_DENSE_MMQ=1`)."

And `engine/src/prefill/mmq_absent.cpp:1-4` confirms they literally link llama.cpp's
prompt kernels:
"P4-SPLIT: an engine built without llama.cpp's MMQ prompt kernels (`-DSTRATA_MMQ=OFF`)
keeps Strata's own (`strata_pf_own`: the fused experts and `moe_helpers.cu`)".

So: **dense = cuBLAS on dequantized BF16/FP16/FP32 weights; MoE experts = own fused
kernels, with llama.cpp MMQ optionally for the dense side.**

### 4.3 How the recurrence is batched, and the numerics contract

`engine/src/prefill/gdn_rec_parity.cu:1-12` - read this carefully, it is the whole
answer:

```
// src/prefill/gdn_rec_parity.cu - the prompt path's DeltaNet recurrence, bit for bit and timed.
//
// src/prefill/kernels.cu runs gdn_rec_kh_kernel (the three value heads that share a key
// head in one thread, the inputs staged in blocks of 8 tokens) on CUDA sm_80+ cards ...
// and gdn_rec_cols_pipe_kernel elsewhere ...
// The two recurrences do the same arithmetic in the same order per value head and
// column, so the output, the state after it and the FP16 output must be the same bits.
// STRATA_GDN_CHUNKED=1's recurrence in chunks (copied below too) sums in another order:
// it must stay within 1e-4 of gdn_rec_kh_kernel (largest |difference| over largest
// |value|, the output and the state), also at T = 8192 and 32768; up to 8192 both are
// also measured against the recurrence in FP64.
```

So Strata has **two tiers, explicitly and quantitatively separated**:

1. **Default prefill recurrence is BIT-EXACT vs decode.** The mechanism is exactly the
   one we should copy: it stays per-(value head, column) in one thread and **stages the
   tokens in blocks of 8** into shared memory, then walks them **in the same order with
   the same operations**. Batching changes *how many tokens are in flight*, not *the
   order of arithmetic within a head/column*. Its parallelism is over heads and
   columns, which is where the 40 layers x 48 value heads of work live.
2. **The optional chunked scan (`STRATA_GDN_CHUNKED=1`) and the tensor-core scan
   (`STRATA_GDN_TC=1`) are NOT bit-exact** and are held to **1e-4 relative**
   (largest |diff| / largest |value|), for output *and* state, incl. T=8192/32768, and
   cross-checked against FP64 up to 8192, plus stress inputs
   (`gdn_tc.cuh:22`, `kernels.cu:3142`).

`kernels.cu:3101-3122` shows they even keep a bit-exact variant purely as a control:
"=2: the 4-accumulator chain split on the pipelined structure (**FP32-level, not
bit-exact**); =1: the sync-free bit-exact warp reduction (measured slower - kept as the
bitwise control)".

---

## 5. THE CONCLUSION: does anyone require bit-exactness? (Q4)

**Neither does. Both have a written, quantified policy instead of a bit-exactness
requirement. Our quality criterion is stricter than either.**

### 5.1 The policy, as stated in their own source

Strata, in code comments (`engine/src/prefill/`):

| Where | What it says |
|---|---|
| `kernels.cu:709` | "**FP32-level, NOT bit-exact** - the four partial sums group the 32 products differently" |
| `kernels.cu:3121` | "the 4-accumulator chain split ... (**FP32-level, not bit-exact**)" |
| `gdn_chunk.cu:227` | "accumulations, the solve and the state are f32. **FP32-level, not bit-exact** - see gdn_chunk_parity" |
| `gdn_rec_parity.cu:9-10` | chunked path "must stay **within 1e-4**" of the reference, output + state, also at 8192/32768 |
| `gdn_tc.cuh:451` | "Another summation order than the kernel's 4 partials (**not bitwise**)" |
| `gemm.cu:1432`, `1443` | the FP16 weight cache is "**NOT bit-exact** against the uncached sliced form" |

So "FP32-level" is a *category* in Strata's vocabulary: results are expected to agree to
float32 rounding, not bit-for-bit, whenever the summation order changes. They then
**quantify** the allowable divergence (1e-4 rel) and **test against FP64**.

llama.cpp, in code structure (`llama.cpp-gp100-master`): the AR and chunked GDN are
different algorithms selected silently by `n_seq_tokens` (`delta-net-base.cpp:435-446`),
tracked by two independent capability probes (`llama-cparams.h:42-43`), and
`mmq.cuh:163-164` asserts that tile/batch config "should not affect results" - a
statement about *config invariance*, not about prefill == decode.

### 5.2 Where they DO enforce bit-exactness - and it is the useful half

Neither codebase treats bit-exactness as optional everywhere. Both enforce it
**exactly where the change is scheduling, not algebra**:

- Strata `gemm_dequant_side_parity.cu:1-7`: moving the dense dequant onto a **side
  CUDA stream** (overlapping it with compute) must be "**identical bit for bit**".
  Same kernel, same order, just issued earlier.
- Strata `gemm_w16_parity.cu:1-10`: caching the dequantized FP16 weight must be
  bitwise equal - and where it is not (the sliced path), they say so.
- Strata `gemm_f32_parity.cu:2-8` + `gemm.cu:893`: switching Pascal's dense GEMM from
  cuBLAS-FP16-operands to cublasSgemm-on-FP32-copies must be bitwise equal, verified
  over **5,201 chunk sizes on a P40 with cuBLAS 12.4**.
- **And `gemm.cu:894-896` is the sentence that should reframe our whole problem:**
  "below the sizes taken here - T under ~144 at 6144+ rows, under ~408 at 2560 rows -
  cuBLAS switches one of them to another kernel family and **the bits differ, so those
  keep the FP16 call**."
  They *found* a batch-size regime where equality breaks, and instead of accepting a
  silent T-dependent answer they **gated the fast path on T** so the answer stays
  invariant.

That is the real lesson, and it is sharper than "bit-exact good / not bit-exact bad":

> **The thing that is not allowed to happen is for the result to depend on the chunk
> size / batch size.** A constant ulp offset vs fp64 is fine (they knowingly ship
> 4-accumulator and f16-operand variants). A *drift that changes with T* is not - that
> is precisely the mechanism that lets a 1e-6 seed become 4e-2 through a recurrence,
> and precisely what our 4K-block ppl table is showing.

Our table (0-4K -0.06%, 4-8K -0.29%, 8-12K +0.23%, ..., 20-24K +1.94%) is a *T-dependent*
signature. That is the failure mode both projects engineer against - not by demanding
bitwise agreement with GEMV, but by requiring **batch-size invariance** of the batched
path, and by validating the recurrence against **fp64** at large T with a stated
tolerance.

### 5.3 So: should we change our criterion?

**Yes, in two specific ways - and no, not by simply relaxing it.**

- **Drop** "batched dense projection must be bit-identical to the per-token GEMV". No
  project we are benchmarking against holds that line. llama.cpp ships a different
  algorithm in prefill than in decode on every forward pass.
- **Add, as a hard requirement,** "the batched projection's output must not change when
  the batch/chunk size changes" - i.e. per-element result invariance under T. This is
  what `mmq.cuh:163-164` claims and what `gemm.cu:894-896` gates on. This is testable
  exactly the way Strata tests it: sweep chunk sizes, require bit equality between
  chunk-size variants of *the same* batched kernel.
- **Add** "the recurrence (delta-net) state must be within eps of an fp64 reference at
  the largest T we care about" with a stated eps (Strata uses 1e-4 rel; we can pick
  tighter since we control the kernel), rather than comparing to our GEMV.
- **Keep** end-to-end ppl-per-4K-block as the acceptance test - but now the target is
  "flat vs context", not "matches per-token".

Our measured "two-level accumulation gets 2.918e-6 -> 1.426e-6 but depth 64 no longer
helps" is consistent with this reading: we were polishing the magnitude of a *static*
error while the actual defect is that the error is *T-dependent*. llama.cpp's MMQ gets
T-invariance for free from a single sequential per-element chain with no tree; Strata
gets it by gating kernel selection on T.

---

## 6. What we can copy, and what it is worth (Q6)

Ranked by value per unit of work.

### 6.1 (Highest value) Make the batched dense path batch-size-invariant, not bit-identical

Concretely, the two mechanisms observed:

1. **One sequential accumulator per output element over K, ascending, in a fixed order
   that does not depend on the batch tile** (llama.cpp `mmq.cuh:903-940`). Our GEMM
   already has "one K-long chain per (row,col)" - the defect is that the chain shape
   moves with tiling. Fix the K-order and the K-grouping, and let only the
   thread-to-(row,col) mapping change with batch size.
2. **Hoist the dequant out of the K loop.** Materialise the dequantized weight once per
   layer per chunk (Strata `gemm.hpp:1-6`, `dequant_bf16` scratch), then a plain GEMM.
   This removes both of our root causes at once: there is no per-weight `b = ds*q - mn`
   algebra left to disagree with the GEMV's folded form, and there is no
   dequant-in-chain ordering left to vary. Cost: a scratch of one weight's size
   (Strata reserves 126 MiB for the largest and reuses it across the whole chunk).
   This is also the single change that makes our GEMM's algebra *provably* the same on
   every call - the strongest form of the invariance we want.
3. **Batch the recurrence the way `gdn_rec_kh_kernel` does**: keep one thread per
   (value head, column) and stage tokens in blocks of 8, walking them in decode order.
   This is bit-exact by construction and parallelises over 48 value heads x 128 columns
   per layer, which is where the work is - we do not need cross-token parallelism inside
   the recurrence to go fast.

### 6.2 (High value, cheap) Adopt Strata's 1e-4-vs-fp64 acceptance test

They test the recurrence against an fp64 reference at T up to 32768 with a stated
relative metric (largest |diff| / largest |value|, output and state). We currently test
against our own GEMV. Switching the yardstick removes the false negative that has been
blocking the batched dense path, and it is a day of work, not a week.

### 6.3 (Medium) Do not expect split-K / deeper trees to help

Pascal MMQ has `stream_k = false` throughout (`mmq-config-pascal-older.cuh`), so
llama.cpp has no split-K or second accumulation level at our tier, and it reaches
pp 623 tok/s without it. Our own finding that depth 64 "no longer improves" is
consistent. Stop investing there.

### 6.4 (Medium) Strata's chunk is an I/O decision, not a numerics one

`--prefill auto` optimises bytes read per prompt from the expert tier; the printed
`chunk 8192 -> 3840` lines are a bandwidth model. If our 116 tok/s is bandwidth/MoE
bound rather than FLOP bound, the Strata playbook says: keep the chunk large enough
that the expert stream stays saturated (`prefill.cpp:369-371`, floor 1024; one measured
rig went 87 -> 402 tok/s purely by chunk 1024 -> 6144 via a byte budget,
`prefill.cpp:746-747`).

### 6.5 throughput estimate: what I can and cannot say

I must be straight with you: **I cannot derive a tok/s figure from source reading, and I
will not dress an estimate up as a conclusion.** What I can state as measured fact from
these trees:

- llama.cpp on this model/hardware reaches pp ~623 tok/s (your figure; I did not and
  could not re-measure - no GPU work was permitted in this task).
- Strata's own P40 (sm_61, Pascal, like our P100) measurement, `gemm.cu:886-891`:
  the 10240x2560 qkv projection runs **7.6 TFLOPS** (T 7030-7040) and **4.3 TFLOPS**
  (T >= 7041) with FP16 operands, and **8.4-9.8 TFLOPS for every T from 512** with
  cublasSgemm on FP32 copies. That is a **~2x** swing in the dense projection, and it
  is a *kernel-selection* effect, not a numerics one.
- Strata's own prefill range on a 4-way rig: 87 -> 402 tok/s from chunk sizing alone
  (`prefill.cpp:747`).

What is missing to turn that into a number for us:
1. Whether the P100 non-dp4a MMQ path is actually fast on sm_60 (unread - see 2.5).
2. Our split of the 83.7 -> 116.6 tok/s budget between MoE, dense projections, attention,
   and the recurrence (not in this task's inputs).
3. Whether our 163.6 tok/s batched-dense figure survives once the dequant is hoisted to
   a per-chunk scratch - the extra scratch traffic is real and unmeasured on x4 PCIe.

**Therefore: no tok/s estimate. The honest claim is directional** - the batched dense
projection is only being blocked by a criterion nobody else holds, and the two
mechanisms that make it safe (hoisted dequant + batch-invariant reduction order + a
blocked-stage, order-preserving recurrence) are both cheap relative to the 40% headroom
already measured (116.6 -> 163.6).

---

## 7. Gaps in this study (stated, not papered over)

1. **No commit hashes exist** - neither tree is a git repo. Version identity is by
   directory name and file dates only.
2. **P100 non-dp4a MMQ arithmetic unread.** I read the arch switch
   (`mmq.cuh:273-278`) and the config table (`mmq-config-pascal-older.cuh`), but not
   how the inner product is computed without `__dp4a`. This is the one place where
   P100 could differ from the P40 measurements, and it should be closed first.
3. **`warp_reduce_sum` body unread** - I confirmed the *call site*
   (`mmvq.cu:718`, `828`) establishing that the GEMV has a cross-lane tree and the GEMM
   does not, but did not read the helper in `common.cuh`.
4. **`llama-memory-recurrent.cpp` not read line by line** - so no claim about the
   host-side state ring/rollback, only about the graph-level state update.
5. **The fused GDN CUDA kernels** (`LLM_FUSED_OP_GDN_AR` / `GDN_CH`) - I established
   they exist as separate ops and which one is chosen when
   (`delta-net-base.cpp:402-407, 435-446`), but did not read the kernel bodies. If the
   fused CH kernel were internally written to reproduce AR bit-for-bit, that would
   change the conclusion in 5.1. **This is worth a follow-up read of the fused GDN
   implementation.**
6. **Strata's MMQ-on-dense path** (`STRATA_DENSE_MMQ=1`) was read only at its interface
   (`gemm.hpp:58-59`, `mmq_absent.cpp`); I did not read how `moe_mmq.hpp` wraps
   llama.cpp's kernels.
