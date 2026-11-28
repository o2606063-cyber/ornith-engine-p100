/* moe_batch.cuh -- G50: batched MoE helpers (top-8 -> expert segments).
 *
 * The pieces the engine's per-expert `_ind` path is missing for prefill:
 *
 *   1. orn_moe_group()  top-8 routing -> counting sort: a contiguous segment
 *      per local expert, `tok[off[e] .. off[e]+cnt[e])` (global token ids)
 *      plus the matching routing weights, so the expert GEMMs can be issued
 *      as ONE grid over all experts (orn_gemm_q4k_rows / _q6k_rows).
 *   2. orn_moe_swiglu()  elementwise silu(g)*u over the gathered buffers.
 *   3. orn_moe_scatter()  gathered expert output -> Y[token] += w * out.
 *   4. orn_moe_gather_x()  the contiguous per-expert gather the *reference*
 *      (one-launch-per-expert) path needs.
 *
 * All entry points are stream-ordered, allocate nothing, and return 0 / <0.
 * ASCII only.
 */
#ifndef ORN_MOE_BATCH_CUH
#define ORN_MOE_BATCH_CUH

#include <cuda_runtime.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* Row capacity per expert that makes the tile grid cover the batch: the caller
 * reads cnt[] back and rounds max_e cnt[e] up to the GEMM's BM.
 *
 * `tok[pos]`  = global token id of gathered row pos   (A of the FIRST GEMM)
 * `slot[pos]` = e*cap + r for gathered row pos         (A of every LATER GEMM,
 *               whose activation rows are expert-slot rows, not token rows)
 * `off[e]`/`cnt[e]` define pos = off[e] .. off[e]+cnt[e) for local expert e.
 */
/* G73: count only -- the padded prefix is built on the HOST from cnt[]. */
int orn_moe_count(const int32_t *idx, int M, int k, int e0, int nlocal,
                  int32_t *cnt, cudaStream_t stream);

/* G73: host-side padoff[] / off[] from a cnt[] readback.  padoff is the
 * per-expert PADDED PREFIX (rows in Gg/Ug/Dg), *rows = padoff[nlocal]. */
int orn_moe_pad_off(const int32_t *h_cnt, int nlocal, int32_t *h_padoff,
                    int32_t *h_off, int *rows);

/* G73: scatter into padoff-addressed segments and build the pair->row map. */
int orn_moe_fill_pad(const int32_t *idx, const float *wsel, int M, int k,
                     int e0, int nlocal, const int32_t *off,
                     const int32_t *padoff, int32_t *cursor, int32_t *tok,
                     int32_t *slot, int32_t *pdst, float *w,
                     cudaStream_t stream);

/* G73: Y[t] = sum_j fmaf(w[t*k+j], Dg[pdst[t*k+j]], .) in ASCENDING top-k
 * order, skipping pairs pdst == -1 (the other card owns them). */
int orn_moe_acc_rows(float *Y, const float *Dg, const int32_t *pdst,
                     const float *wsel, int n, int k, int ncol,
                     cudaStream_t stream);

int orn_moe_group(const int32_t *idx, const float *wsel, int M, int k,
                  int e0, int nlocal, int cap,
                  int32_t *cnt, int32_t *off, int32_t *cursor,
                  int32_t *tok, int32_t *slot, float *w, cudaStream_t stream);

int orn_moe_swiglu(const float *gate, const float *up, float *act,
                   size_t n, cudaStream_t stream);

/* Y[M][ncol] (must be zeroed by the caller) += w[r] * Dg[e*cap + r][:] */
int orn_moe_scatter(const float *Dg, const int32_t *tok, const float *w,
                    const int32_t *off, const int32_t *cnt,
                    float *Y, int nlocal, int cap, int M, int ncol,
                    cudaStream_t stream);

/* Xg[e*cap + r][:] = X[tok[off[e]+r]][:]  (reference path only) */
int orn_moe_gather_x(const float *X, const int32_t *tok, const int32_t *off,
                     const int32_t *cnt, float *Xg, int nlocal, int cap,
                     int K, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
#endif /* ORN_MOE_BATCH_CUH */
