# G83 -- SM occupancy census (static), ornith-engine

Worker G83. Private tree /home/yu/g83tree (copy of /home/yu/orith-bench, shared tree untouched, **no source file modified**).
Logs /home/yu/g83/. Pure static analysis + arithmetic substitution; **no GPU run** (see section 6).
Snapshot: engine/cuda/*.cu as of 2026-11-28 16:12, 27 files, 95 `__global__` kernels, **182 `<<<...>>>` launch sites**.
Machine: 2x Tesla P100-PCIE-16GB (sm_60), **56 SM / 3584 FP32 lane per card**, 4x HBM2.

Geometry (hard-checked in `g6_chk_hparams`, model_gpu2.cu:1536):
`n_layer=40 (10 full-attn + 30 delta-net)`, `n_embd=2048`, `n_head=16 / n_head_kv=2 / head_dim=256`,
`n_expert=256 top-8`, `n_ff_exp=512`, `n_ff_shexp=512`, `ssm_k_heads=16 / ssm_v_heads=32 / ssm_head_dim=128`.
Placement is EP2 (128 experts/card) + TP2 (dense, heads split): **per card the attention core sees n_head=8, n_head_kv=1** (model_gpu2.cu:661-662).

Tile constants that decide everything:
`WARPS_PER_BLOCK=8` (matvec) -> GEMV rows/block = `R*8`, **R = opt.rpw = 8 by default** => **64 rows/block**
`R drops to 1 when nrows <= 256` (G14 smallgemv, matvec.cu:847, threshold `SMALLGEMV_MAXROWS=256`)
`OrnCfg = Cfg<128,64,8,4,16,2>` => prefill GEMM block 256 thr, **TM=8/BM=128 rows, BN=64 cols**, smem 24.5 KB, `__launch_bounds__(256,2)`
`NORM_WARPS=8` (norm rows/block = 8), `GATE_BLOCK=256`, `MFL_WARPS=8`, `DN_GEMV_WARPS=8`

> **Read every "blocks/56" with this ceiling in mind**: most kernels carry `__launch_bounds__(...,2)`, so the
> achievable concurrent-block ceiling is **2 x 56 = 112**, not 56. 56 blocks = 1 block/SM = 50 % of the
> block-level ceiling; 32 blocks = 28 %; 8 blocks = 7 %.

---

## 1. Census -- decode (n=1, per card, per token)

`rows/block` is at the default `rpw=8` unless noted. Calls/token = per-card invocations per generated token.

### 1a. Dense GEMV -- `q4k_matvec_r<R,NB>` / `q6k_matvec_r<R,NB>` (matvec.cu:773-811, `lb(256,2)`, 256 thr)

| projection | nrows/card | ncols | rows/blk | **blocks** | **/56** | 2 blk/SM | calls/tok |
|---|---|---|---|---|---|---|---|
| attn_q (q+gate interleaved) | 4096 | 2048 | 64 | **64** | 114 % | yes | 10 |
| attn_k | 256 | 2048 | **8** (R->1) | **32** | 57 % | yes | 10 |
| attn_v | 256 | 2048 | **8** (R->1) | **32** | 57 % | yes | 10 |
| attn_output | 2048 | 2048 | 64 | **32** | **57 %** | yes | 10 |
| ffn_gate_shexp | 256 | 2048 | 8 (R->1) | **32** | 57 % | yes | 40 |
| ffn_up_shexp | 256 | 2048 | 8 (R->1) | **32** | 57 % | yes | 40 |
| ffn_down_shexp | 2048 | 256 | 64 | **32** | **57 %** | yes | 40 |
| dn attn_qkv (q+k+v) | 3072 | 2048 | 64 | **48** | 86 % | yes | 30 |
| dn attn_gate (z) | 2048 | 2048 | 64 | **32** | **57 %** | yes | 30 |
| dn ssm_out | 2048 | 2048 | 64 | **32** | **57 %** | yes | 30 |
| lm_head | n_vocab/2 | 2048 | 64 | (V/2)/64 | ~100 %+ | yes | 2 |

### 1b. Expert GEMV -- `_ind` / fused (matvec.cu:1380, moe_fused.cu:386-421, 256 thr)

| kernel | grid | blocks | /56 | live after `d_cnt` | calls/tok |
|---|---|---|---|---|---|
| `mfl_q4k_swiglu_ind_w` (gate+up+SwiGLU, R=gu_r=2) | (512/(2*8)=32, nslab=8) | **256** | 457 % | **~128** (mean 4.08 experts/card) | 40 |
| `mfl_q4k_down_ind_w` (down+wacc, R=down_r=4) | (2048/(4*8)=64, 8) | **512** | 914 % | **~256** | 40 |
| `q4k/q6k_matvec_ind_kernel` (LEGF1=0 fallback) | (8, 8) gate/up, (32, 8) down | 64 / 256 | 114 / 457 % | ~32 / ~128 | 80 |

### 1c. Routing / micro-kernels -- **all grid=1**

| kernel | file:line | grid x block | blocks | **/56** | calls/tok |
|---|---|---|---|---|---|
| `route_topk_kernel_par` | moe.cu:905 | **1 x 288** | **1** | **1.8 %** | 40 |
| `route_topk_kernel_fast` / `_ref` | moe.cu:912/917 | 1 x 32 | 1 | 1.8 % | 40 |
| `moe_dot_sigmoid_kernel` (shared-expert gate) | moe.cu:1005 | **1 x 256** | **1** | **1.8 %** | 40 |
| `g18_zero_dispatch_kernel` | model_gpu2.cu:4556 | 1 x 32 | 1 | 1.8 % | 40 |
| `mfl_dispatch_kernel` | moe_fused.cu:527 | 1 x 32 | 1 | 1.8 % | 40 |
| `g6_wacc_kernel` (legacy write-accumulate) | model_gpu2.cu:1375 | `g6_grid(2048)=8` x 256 | **8** | **14 %** | 40 |
| `g71_dot_sigmoid_rows_kernel` | model_gpu2.cu:5744 | n x 256 | n | n/56 | prefill |
| `moe_offsets_kernel` | moe_batch.cu:23 | 1 x 1 | 1 | 1.8 % | prefill |
| `moe_cursor_reset_kernel` | moe_batch.cu:180 | 1 x 1 | 1 | 1.8 % | prefill |

### 1d. Cross-card reduce -- `g7_zc_reduce4_kernel` / `g7_zc_reduce_kernel`

| kernel | file:line | grid x block | blocks | **/56** | calls/tok |
|---|---|---|---|---|---|
| `g7_zc_reduce4_kernel` (vec) | model_gpu2.cu:2992,3006 | **1 x 512** | **1** | **1.8 %** | **80** |
| `g7_zc_reduce_kernel` (scalar) | model_gpu2.cu:2996,3010 | **1 x 1024** | **1** | **1.8 %** | 80 |

### 1e. Attention core (10 full-attn layers, per card n_head=8 / n_head_kv=1 / head_dim=256)

| kernel | grid x block | blocks | **/56** | calls/tok |
|---|---|---|---|---|
| `attn_pos4_set_kernel` | **1 x 32** | 1 | **1.8 %** | 10 |
| `imrope_table_kernel` | n_tok x thr = **1** | 1 | **1.8 %** | 10 |
| `imrope_apply_kernel` (q) | grid=n_tok*? x thr | small | <56 at n=1 | 10 |
| `kv_append_kernel` | `(256+127)/128 =` **2** x 128 | **2** | **3.6 %** | 10 |
| `attn_scores_kernel` (nt<1024) | (n_head=8, (nt+7)/8) | nt=128: **128**; nt=8: **8** | 228 % / **14 %** | 10 |
| `attn_scores_grp_kernel<8>` (nt>=1024) | ((nt+7)/8, 1) | nt=16K: **2048** | 3657 % | 10 |
| `attn_softmax_kernel` (nt<1024) | **n_head=8** x 256 | **8** | **14 %** | 10 |
| `attn_sm_max/expsum/scale_kernel` (tiled, nt>=1024) | (8, nsm) | 8*nsm (nsm<=64) | >=114 % | 30 |
| `attn_pv_kernel` (n_chunks<=1) | **n_head=8** x 256 | **8** | **14 %** | 10 |
| `attn_pv_tile_kernel<8>` (n_chunks>1) | (n_chunks, n_head/nhb = **1**) | nt=16K: **224** (cap) | 400 % | 10 |
| `attn_pv_reduce_kernel` | **n_head=8** x 256 | **8** | **14 %** | 10 |
| `gate_mul_kernel` | (nhd+255)/256 = **8** | **8** | **14 %** | 10 |

### 1f. Norm / residual / misc

| kernel | grid x block | blocks | **/56** | calls/tok |
|---|---|---|---|---|
| `rmsnorm_kernel` (per-head k-norm, nrows=n_head_kv=**1**) | **1** x 256 | **1** | **1.8 %** | 10 |
| `rmsnorm_kernel` (x/att norm, nrows=1 per token) | **1** x 256 | **1** | **1.8 %** | 81 |
| `add_kernel` (residual, gating.cu) | `gate_grid(2048)=8` x 256 | **8** | **14 %** | 80 |
| `g31_publish_kernel` | **1 x 1** | 1 | 1.8 % | 2 |
| `g6_embed` -- **host leg** (blocking H2D, no kernel) | -- | -- | -- | 2 |

---

## 2. Census -- prefill (layer-major `g70_prefill_layer_major`, n=512 and n=4096)

Dense path = `g75_dense_batch` -> `orn_gemm_q4k_ex` / `orn_gemm_qk` (gemm_q4k.cu:434), grid = `(N/BN, M/BM)` = `(N/64, n/128)`.

| GEMM | N per card | n=512 | n=4096 | /56 @512 | /56 @4096 |
|---|---|---|---|---|---|
| attn_q | 4096 | (64,4)=**256** | (64,32)=2048 | 457 % | 3657 % |
| **attn_k / attn_v** | **256** | (4,4)=**16** | (4,32)=128 | **29 %** | 228 % |
| attn_output / dn out | 2048 | (32,4)=128 | (32,32)=1024 | 228 % | -- |
| **ffn_gate_shexp / up_shexp** | **256** | (4,4)=**16** | (4,32)=128 | **29 %** | 228 % |
| ffn_down_shexp | 2048 | (32,4)=128 | (32,32)=1024 | 228 % | -- |
| dn attn_qkv / gate | 4096 / 2048 | 256 / 128 | 2048 / 1024 | ok | ok |
| lm_head | n_vocab/2 | large | large | ok | ok |

`orn_gemm_qk_rows` (experts, gemm_q4k.cu:614): grid = `(N/64, mtiles, ne=128)` -> **>= 128*mtiles blocks always**, never SM-starved. smem 24.5 KB, `lb(256,2)` -> **2 blocks/SM (49 of 64 KB), 512 thr/SM = 25 % thread occupancy**.

Batch-MoE helpers (moe_batch.cu / model_gpu2.cu), n=512, k=8 -> nk=4096:

| kernel | grid | blocks @512 | /56 |
|---|---|---|---|
| `g71_ep2_local_kernel` | `bl=min(4096,(nk+255)/256)` | **16** | **29 %** |
| `moe_count_kernel` | same bl | 16 (capped 4096 @n=4096) | 29 % / ok |
| `moe_scatter_in_kernel` | same bl | 16 | 29 % |
| `moe_offsets_kernel`, `moe_cursor_reset_kernel` | **1 x 1** | **1** | **1.8 %** |
| `moe_slot_fill_kernel` | nlocal=128 | 128 | ok |
| `g71_dot_sigmoid_rows_kernel` | **n** x 256 | 512 | ok |
| `g71_wacc_rows_kernel` | `g6_grid(n*ne)` | 4096 | ok |
| `g75_dn_gate_rows_kernel` | **n** x 32 | 512 | ok |
| `moe_acc_rows_kernel` | `(ne/128, n)` | 16*512 | ok |
| `g7_zc_reduce4_kernel` (2 per position per layer) | **1 x 512** | **1** | **1.8 %** |

**Attention in layer-major prefill is still the n=1 path**: `for (i<n) g6_layer_attn(g, il, pos0+i)` (model_gpu2.cu:7210-7219).
Every attention kernel therefore keeps its **8-block** grid (softmax, pv_reduce, gate_mul, kv_append=2), just called n times.
Only the dense projections get a real batched grid.

---

## 3. All kernels whose grid leaves SMs idle

### 3a. HARD waste -- `blocks < 56` (a whole wave cannot fill the card)

| kernel | blocks | /56 | calls/token | where |
|---|---|---|---|---|
| `route_topk_kernel_par` (+`_fast`/`_ref`) | **1** | 1.8 % | 40 | moe.cu:905/912/917 |
| `moe_dot_sigmoid_kernel` | **1** | 1.8 % | 40 | moe.cu:1005 |
| `g7_zc_reduce4_kernel` / `g7_zc_reduce_kernel` | **1** | 1.8 % | **80** | model_gpu2.cu:2992-3010 |
| `attn_pos4_set_kernel` | **1** | 1.8 % | 10 | attn.cu:1067 |
| `imrope_table_kernel` | **1** | 1.8 % | 10 | rope.cu:84 |
| `rmsnorm_kernel` @ nrows=1 (per-head k-norm, per-token x-norm) | **1** | 1.8 % | 91 | norm.cu:101 |
| `g18_zero_dispatch_kernel` | **1** | 1.8 % | 40 | model_gpu2.cu:4533 |
| `mfl_dispatch_kernel` | **1** | 1.8 % | 40 | moe_fused.cu:527 |
| `g31_publish_kernel` | **1** | 1.8 % | 2 | model_gpu2.cu:5441 |
| `moe_offsets_kernel` / `moe_cursor_reset_kernel` | **1** | 1.8 % | 40x2 (prefill) | moe_batch.cu:23/180 |
| `kv_append_kernel` | **2** | 3.6 % | 10 | kvcache.cu:216 |
| `attn_softmax_kernel` (nt<1024) | **8** | 14 % | 10 | attn.cu:525 |
| `attn_pv_kernel` (n_chunks<=1) | **8** | 14 % | 10 | attn.cu:708 |
| `attn_pv_reduce_kernel` | **8** | 14 % | 10 | attn.cu:818 |
| `gate_mul_kernel` | **8** | 14 % | 10 | attn.cu:861 |
| `g6_wacc_kernel` | **8** | 14 % | 40 | model_gpu2.cu:1375 |
| `add_kernel` (residual) | **8** | 14 % | 80 | gating.cu:78 |
| `g71_ep2_local_kernel` @n=512 | **16** | 29 % | 40 (prefill) | model_gpu2.cu:6071 |
| `moe_count_kernel` / `moe_scatter_in_kernel` @n=512 | **16** | 29 % | 80 (prefill) | moe_batch.cu:157/38 |
| `orn_gemm_qk` N=256 (attn_k/v, shexp gate/up) @n=512 | **16** | 29 % | 4*40 (prefill) | gemm_q4k.cu:434 |

### 3b. TAIL waste -- 56..112 blocks, or a 1.0-1.5 wave grid

| kernel | blocks | /56 | note |
|---|---|---|---|
| `attn_q` GEMV (4096 rows, R=8) | 64 | 114 % | 1.14 waves -> last wave 8/56 |
| dn `attn_qkv` GEMV (3072 rows) | 48 | 86 % | |
| `attn_k`/`attn_v`/`attn_output`/shexp gate/up/down/dn gate/ssm_out (2048-256 rows) | **32** | **57 %** | 0.57 wave: **every 2048-row dense GEMV runs on 32 of 56 SMs, all 40 layers, 160 calls/token** |
| `attn_scores_kernel` @ nt<128 | 8-16 | 14-29 % | short-context decode |
| `mfl_*_ind_w` live blocks | ~128 / ~256 | ok | but 50 % of the *provisioned* grid is dead slots (`d_cnt` early-exit) |

### 3c. smem that forces 1 block/SM?

**No.** Highest static smem in the tree:
`orn_gemm_qk` / `_rows` = 24.5 KB (`lb(256,2)`, 2 blocks = 49 / 64 KB -> fits, 2 blocks/SM achieved by construction)
`q4k_matvec_r` stab = WPB*R*NB*64 B -> **16 KB at (NB=16,R=8)**; this is exactly why `R=8` is only instantiated for `NB<=8` (matvec.cu:860-865) -- the N=16 variant would need 64 KB.
`dn_state_kernel_sm2` /`_sm` slab = `(Sd*jc + 2*Sd)*4` = **17 KB** with jc=32, guarded by `DN_SM_MAX_BYTES=46` (deltanet.cu:913) < 48 KB block cap, so 2-3 blocks/SM.
`route_topk_kernel_par` = `ne*4 + 2*8*k*(4+4) + ...` ~ 1.3 KB.
=> **no kernel is smem-limited to 1 block/SM.** The 1-block/SM cases are `grid=1`, i.e. *grid* limited, not resource limited.

---

## 4. Ranking by "wasted potential"

`potential = (1 - blocks/56) x time-share`, time-shares from G46 (dev ms/token, card0 / card1, wall 11.4 ms)
and G79 (32K prefill: dense 63 % / sync 14.5 % / MoE 0.2 %, wall 278.5 s).

| # | kernel | util | time share | **potential** | data quality |
|---|---|---|---|---|---|
| 1 | `g7_zc_reduce*` grid=1 | 1.8 % | 2.152 / 2.432 ms = **18.9 %** | **18.5 %** | measured (G46/G45b) |
| 2 | `route_topk_kernel_par` grid=1 | 1.8 % | 1.24 / 1.13 ms = **10.9 %** | **10.7 %** | measured (G46) |
| 3 | 2048-row dense GEMVs at 32 blocks (attn_output, dn gate, ssm_out, shexp down) | 57 % | inside attn 3.99 + moe 6.07: **split unknown** | **<= 18 %** (bound) | **缺数据** (group only) |
| 4 | `add_kernel` + `g6_wacc_kernel` + attn 8-blk family (softmax/pv_reduce/gate_mul) | 14 % | reduce+resid+norm 2.98 = **21 %**; attn 3.99 = 26 % | **<= 17 %** (bound) | **缺数据** per kernel |
| 5 | `moe_dot_sigmoid_kernel` grid=1 (shared-expert gate) | 1.8 % | inside moe_shexp 0.81 / 0.78 = 7.1 % | **~7 %** | **缺数据** (shexp bundle) |
| 6 | `moe_offsets`/`moe_cursor_reset`/`g71_ep2_local` @prefill | 1.8-29 % | inside sync 14.5 % / moe 0.2 % | unknowable | **缺数据** |
| 7 | `attn_k`/`attn_v`/`shexp gate+up` GEMM N=256 @prefill n=512 | 29 % | inside dense 63 % | <= 5 % | **缺数据** |
| 8 | `kv_append_kernel` 2 blocks | 3.6 % | inside attn; per-layer cost unmeasured | small | **缺数据** |

**Explicitly NOT claimed**: `launch=` counters are uninstrumented on the layer-major prefill path (G79 §5),
so no prefill block-count claim is derived from them. `head_ms` / `starv` / `align_ms` / `emb_gather` / `moe_ms`
were not used as kernels-level evidence.

Caveat on rank 1: the reduce is a **cross-card barrier**, not available parallelism. Its 1-block grid is a
consequence of the algorithm. Adding blocks cannot help; the honest reading is "18.9 % of the wall is spent
in a kernel that occupies 1 of 56 SMs while the other 55 and the host are idle" -> the fix is overlap/fusion,
not a wider grid.

---

## 5. Top 5 fixes (current -> target, method, gain, size)

1. **`route_topk_kernel_par`: 1 -> 8..32 blocks.**
   Split the 256-expert scan over `nwarp` blocks (32 experts/block, one partial top-k each), then a
   `<<<1, k>>>` combine of the 8 partial lists. Bit-exactness: top-k of a union of disjoint partitions is the
   same set; only the tie-order must be pinned (already pinned ascending in `_par`).
   Gain ~1.0-1.2 ms/token (9-10 % of wall). Size: **~50 lines** (new kernel + combine + dispatch).
2. **2048-row dense GEMVs: 32 -> 64 blocks** by `rpw 8 -> 4` (rows/block 64 -> 32).
   Pure grid change; G14/G21 already proved `R` does not enter row arithmetic (bit-identical).
   Gain: 0.57 -> 1.14 waves on 160 calls/token. Size: **1 line** (`opt.rpw = 4`) + one window to prove it.
   Risk: halves x-reuse per warp -> measure, do not assume.
3. **`g6_wacc_kernel` + `add_kernel` + attn 8-block family: 8 -> 32..56 blocks.**
   These are `ne=2048`-wide elementwise/reduction kernels launched with 8 blocks of 256 thr
   (`gate_grid(2048)`, `g6_grid(2048)`, `n_head`). Raising the block count is a one-expression change
   (`!= 56 ? ... : ...` -> `MIN(56*2, ...)` or split each of the 2048 columns across 4 blocks with a
   second-stage reduce for `g6_wacc`). Gain: up to ~2 ms/token if the 21 % reduce/resid/norm bucket is
   mostly these. Size: **~10 lines** for `add`/`gate_mul` (grid only), **~25 lines** for `g6_wacc` (needs a split-K reduce).
4. **`moe_dot_sigmoid_kernel`: 1 -> 8 blocks + a 1-block finalize.**
   `ne=2048` dot product on one block of 256 threads; split into 8 blocks of 256 over 256 hidden dims each,
   write 8 partials, one `<<<1,8>>>` sum. Bit-exactness: fp32 summation order changes -> **needs a bit-exact
   reassociation or it fails the BARE-32 EQUAL red line**; safer variant is to keep one block but raise it to
   1024 threads (4x fewer serial steps, still 1 block). Gain: 0.1-0.2 ms/token. Size: **5 lines** (1024 thr) or 30 (split).
5. **`kv_append_kernel`: 2 -> 8 blocks** (or fuse into `attn_pv`/`scores`).
   `row_elems=256` per card with `threads=128`; either raise to `64 thr x 4 blocks` or fold the KV write into
   the scores kernel's prologue. Gain: small in ms, but it is 10 serialized 2-block launches per token.
   Size: **2 lines** (grid/threads) for the 4-block form.

---

## 6. What was NOT done

- **No GPU run.** `nvidia-smi --query-compute-apps` was empty (both P100 at 4 MiB, 0 %) at 16:12, so a window
  was available, but the 182-site census + geometry substitution consumed the 45-minute budget. Task (4)
  ("2-3 kernels timed with `--time-account=2`") is **not delivered**. Nothing was killed; no PID was touched.
- No source file changed. `md5sum` of every `engine/cuda/*.cu` in `/home/yu/g83tree` matches the shared tree.
- `state.md`/ticket discipline: no `ORNITH_DUMP_DIR` exported, no weights downloaded, ASCII + LF only.
