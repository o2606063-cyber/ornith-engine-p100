/* gemm_q4k.cuh -- batched Q4_K / Q6_K GEMM (prefill) entry points.
 *
 * G49.  Y[M,N] = X[M,K] * W[N,K]^T  with W block-quantized, dequantized
 * inside the kernel, fp32 accumulate throughout (no half2, sm_60 safe).
 *
 * Weight memory layout expected -- this is exactly the layout the engine's
 * g6 packer produces and exactly the layout of a GGUF tensor:
 *
 *     W_q4k : N rows, each row = (K/256) consecutive block_q4_K (144 B)
 *     W_q6k : N rows, each row = (K/256) consecutive block_q6_K (210 B)
 *
 * Rows are contiguous and evenly spaced; `wrow_blocks` is the number of
 * 256-blocks between two consecutive rows (= K/256 for a plain tensor, and
 * also K/256 for every g6 slab, which is why no repack is needed).
 *
 * Requirements (return < 0 otherwise, nothing is launched):
 *     K % 256 == 0, K % 16 == 0, M >= 1, N >= 1, X is 16 B aligned.
 * N and M need not be multiples of the block tile (masks are applied).
 *
 * ASCII only.
 */
#ifndef ORN_GEMM_Q4K_CUH
#define ORN_GEMM_Q4K_CUH

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 0 on success, -1 on an unsupported shape, -2 on a launch failure. */
int orn_gemm_q4k(const void *W_q4k, const float *X, float *Y,
                 int M, int N, int K, cudaStream_t stream);
int orn_gemm_q6k(const void *W_q6k, const float *X, float *Y,
                 int M, int N, int K, cudaStream_t stream);

/* Same, with an explicit row stride in 256-blocks.  wrow_blocks == K/256
 * reproduces the plain contiguous case; a larger value addresses rows that
 * are padded or that live in a wider slab. */
int orn_gemm_q4k_ex(const void *W_q4k, int wrow_blocks, const float *X, float *Y,
                    int M, int N, int K, cudaStream_t stream);
int orn_gemm_q6k_ex(const void *W_q6k, int wrow_blocks, const float *X, float *Y,
                    int M, int N, int K, cudaStream_t stream);

/* Dynamic shared memory the kernel needs for the current tile config;
 * static, exposed so a caller can reason about occupancy. */
int orn_gemm_smem_bytes(void);

/* ---- G50: expert-batched, token-gathered variant ----------------------
 *
 * Same tile kernel.  The A rows are not contiguous: block (bx, by, bz) does
 * rows [by*BM, by*BM+BM) of expert bz's slice of the token list, where the
 * list is the counting-sort output
 *
 *     tok[off[e] .. off[e]+cnt[e])   = global token ids for local expert e
 *
 * so ONE launch covers all `ne` experts (grid.z = ne) and each expert's
 * weights are streamed once per M-tile instead of once per token.
 *
 * W must point at expert 0's slab and hold `ne` equal, contiguous slabs
 * (that is exactly what the g6 arena / a GGUF exps tensor is).
 * Y is a padded per-expert buffer: expert e writes to rows
 * e*cap + [0, cnt[e]); `cap` must be >= max_e cnt[e] and is rounded up to
 * a multiple of BM by the caller.  `mtiles` = ceil(max_e cnt[e] / BM).
 * Row order inside one expert is whatever the scatter produced; every
 * consumer must go through tok[] to know which token a row belongs to.
 */
int orn_gemm_q4k_rows(const void *W_q4k, int wrow_blocks, const float *X, float *Y,
                      const int *tok, const int *off, const int *cnt,
                      int ne, int cap, int mtiles, int N, int K, cudaStream_t stream);
int orn_gemm_q6k_rows(const void *W_q6k, int wrow_blocks, const float *X, float *Y,
                      const int *tok, const int *off, const int *cnt,
                      int ne, int cap, int mtiles, int N, int K, cudaStream_t stream);

/* G73: same as above, but the output row of expert e is padoff[e] + r instead
 * of e * cap + r.  padoff is the per-expert padded prefix (see orn_moe_pad_off);
 * the two functions above pass 0 and keep the uniform-stride layout. */
int orn_gemm_q4k_rows_pad(const void *W_q4k, int wrow_blocks, const float *X,
                          float *Y, const int *tok, const int *off,
                          const int *cnt, int ne, int cap, int mtiles, int N,
                          int K, const int *padoff, cudaStream_t stream);
int orn_gemm_q6k_rows_pad(const void *W_q6k, int wrow_blocks, const float *X,
                          float *Y, const int *tok, const int *off,
                          const int *cnt, int ne, int cap, int mtiles, int N,
                          int K, const int *padoff, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ORN_GEMM_Q4K_CUH */
