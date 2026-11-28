/* moe_fused.cuh -- G8: batched (multi-expert) MoE GEMV API.
 * ASCII only.
 *
 * The G6 two-card MoE issues, per card per layer, one GEMV per (expert,
 * projection): with EP2 and top-8 that is 4 experts x 3 GEMVs = 12, plus 3 for
 * the shared expert.  A 512-row GEMV of the W1 shape (R = 8 rows/warp, 8 warps
 * per block = 64 rows per block) launches 8 blocks -- on a 56-SM P100 that is
 * 14% of the machine.  The kernels here put ALL of a card's experts into ONE
 * launch, so the grid grows by the expert count while every row keeps exactly
 * the per-row arithmetic of matvec.cu (same lane -> qs/x mapping, same fma
 * order, same butterfly), which is what makes the result bit-identical to the
 * per-expert path -- gen_ids must not move.
 *
 * Two entry points, both taking an array of expert slab base pointers:
 *
 *   orn_moe_fused_swiglu : gate and up for all slabs in one kernel, with the
 *                          SwiGLU folded into the epilogue (out[j] =
 *                          silu(gate[j]) * up[j]); 1 launch instead of
 *                          4*2 GEMVs + 4 swiglu.
 *   orn_moe_fused_down   : down for all slabs plus the weighted accumulate.
 *                          Each output row is owned by exactly one warp, which
 *                          walks the slabs in ascending slab order and chains
 *                          out = fmaf(w_s, dot_s, out), i.e. exactly the
 *                          association of 4 successive `out += w*down` passes
 *                          in moe.cu / model_gpu2.cu.  `accumulate` = 1 starts
 *                          the chain from the existing out[] (shared expert).
 *
 * Both return 0 when a kernel was launched and -1 when the shape/type has no
 * instantiation -- the caller then falls back to the per-expert path.  Never a
 * silent no-op.
 */

#ifndef ORNITH_CUDA_MOE_FUSED_CUH
#define ORNITH_CUDA_MOE_FUSED_CUH

#define MFL_MAX_SLAB 8

typedef struct mfl_ptrs {
    const void *p[MFL_MAX_SLAB];
} mfl_ptrs;

#ifdef __cplusplus
extern "C" {
#endif

/* y[slab*nrows + i] = silu(gate_s[i] . x) * (up_s[i] . x), slab = 0..nslab-1.
 * type must be the SAME ggml type for gate and up (Q4_K in this model). */
int orn_moe_fused_swiglu(const mfl_ptrs *gsl, const mfl_ptrs *usl, int type,
                         const float *x, float *y, int nslab, int nrows, int ncols,
                         int rows_per_warp);

/* out[i] = ((out0[i] + w_0*d_0[i]) + w_1*d_1[i]) + ...   (ascending slab order)
 *   dsl[s] : down slab s, nrows x ncols
 *   xs     : nslab consecutive swiglu vectors, xs[s*ncols + i] feeds slab s
 *   wsl[s] : DEVICE pointer to that expert's scalar weight (mwsel + topk index)
 * accumulate = 1 -> out0[i] = out[i] (shared expert joining an existing sum). */
int orn_moe_fused_down(const mfl_ptrs *dsl, int type, const float *xs,
                       const mfl_ptrs *wsl, float *out, int nslab, int nrows,
                       int ncols, int accumulate, int rows_per_warp);

/* ===================== G8b: the same work with DEVICE-side selection ========
 * The expert choice is derived on the device (each card routes itself from its
 * replicated router weights, then mfl_dispatch_kernel turns the top-8 into this
 * card's slab list), so nothing here needs the ids on the host and the per-layer
 * blocking readback disappears.  `d_lo`/`d_w`/`d_cnt` are that device table:
 *
 *   d_cnt[0]              number of slabs this card serves (4 for EP2, top-8)
 *   d_lo[0..d_cnt-1]      slab index inside this card's arena (= e >> 1)
 *   d_w[0..d_cnt-1]       that expert's normalised top-k weight
 *
 * in ascending top-k order.  Fills it with ONE launch, 1 thread, no host data.
 */
int orn_moe_dispatch(const int32_t *idx, const float *wsel, int k, int card,
                     int nex_c, int *d_lo, float *d_w, int *d_cnt);

/* SwiGLU over this card's selected experts; slab s lives at
 * (char *)gbase + d_lo[s] * gslab and feeds y[s*nrows ...].  nslab = grid.y. */
int orn_moe_fused_swiglu_ind(const void *gbase, size_t gslab,
                             const void *ubase, size_t uslab, int type,
                             const int *d_lo, const int *d_cnt,
                             const float *x, float *y, int nslab,
                             int nrows, int ncols, int rows_per_warp);

/* down + weighted accumulate over the device-selected slabs. */
int orn_moe_fused_down_ind(const void *dbase, size_t dslab, int type,
                           const float *xs, float *out,
                           const int *d_lo, const float *d_w, const int *d_cnt,
                           int nrows, int ncols, int accumulate, int rows_per_warp);
/* G13: out[i] = sum_s fmaf(d_w[s], xs[s*n + i], ...) in slot-ascending order --
 * the device-table form of the per-expert `out += w*add` loop (identical
 * association, so identical numbers).  `out` must be zeroed by the caller. */
/* G27: the same two calls with WPB (warps per block) as an argument.  WPB is a
 * compile-time constant in this file (MFL_WARPS, it sizes both the block and the
 * static scale stash), so these are twins of the kernels above with that one
 * constant templated.  warps_per_block <= 0 or == 8 forwards to the original
 * function; a geometry outside the instantiated set (wpb {1,2,4} x r {1,2,4,8}
 * x nb {2,4,8}) prints one line and forwards as well -- never a silent no-op. */
int orn_moe_fused_swiglu_ind_w(const void *gbase, size_t gslab,
                               const void *ubase, size_t uslab, int type,
                               const int *d_lo, const int *d_cnt,
                               const float *x, float *y, int nslab,
                               int nrows, int ncols, int rows_per_warp,
                               int warps_per_block);

int orn_moe_fused_down_ind_w(const void *dbase, size_t dslab, int type,
                             const float *xs, float *out,
                             const int *d_lo, const float *d_w, const int *d_cnt,
                             int nrows, int ncols, int accumulate,
                             int rows_per_warp, int warps_per_block);

int orn_moe_wacc_ind(float *out, const float *xs, const float *d_w,
                     const int *d_cnt, int n);
#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_MOE_FUSED_CUH */


