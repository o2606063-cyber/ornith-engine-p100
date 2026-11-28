/* common.cuh -- shared types/helpers for the G1 GPU kernels (sm_60 / P100).
 *
 * ASCII only.
 *
 * Contents
 *   1. fp16 <-> fp32 helpers (device and host)
 *   2. ggml block layouts: block_q4_K (144 B / 256 w), block_q6_K (210 B / 256 w)
 *   3. get_scale_min_k4(): llama.cpp's 6-bit scale/min unpack.  NOTE the two
 *      branches are DIFFERENT formulas (j < 4 vs j >= 4) -- see the comment.
 *   4. the extern "C" launch API shared by the kernel TUs and selftest.cu
 *
 * Hard constraints carried in the code, not in a doc:
 *   - sm_60 only, no sm_86 mixed objects
 *   - fp32 accumulation everywhere, never a sequential half2 accumulator
 *     (measured 2.2% logit error) and never the fp16 "magic number" (1024+n)
 *     PRMT path (measured bad=18/512, precision FAIL)
 */

#ifndef ORNITH_CUDA_COMMON_CUH
#define ORNITH_CUDA_COMMON_CUH

#include <cstdint>
#include <cuda_fp16.h>

#define QK_K          256
#define K_SCALE_SIZE  12

/* ------------------------------------------------------------------ types */

/* ggml-common.h block_q4_K.  144 bytes per 256 weights (0.5625 B/weight).
 * Layout: { fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128] }
 * 144 = 16 * 9 so every block base is 16-byte aligned whenever the tensor base
 * is, i.e. uint4 loads of {d,dmin,scales[0..11]} are legal. */
struct alignas(16) block_q4_K {
    __half  d;
    __half  dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

/* ggml-common.h block_q6_K.  210 bytes per 256 weights (0.8203 B/weight).
 * Layout: { uint8 ql[128], uint8 qh[64], int8 scales[16], fp16 d }
 * 210 is NOT a multiple of 4, so block / row bases are only 2-byte aligned:
 * every ql/qh/scales access below must be a byte (or 2-byte) load. */
struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    __half  d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

/* ------------------------------------------------------------- fp16 <-> f32 */

__device__ __forceinline__ float h2f(__half h)  { return __half2float(h); }
__device__ __forceinline__ __half f2h(float f)  { return __float2half_rn(f); }

/* Host side conversions that do not rely on F16C.  Half -> float is exact for
 * every one of the 65536 half values, so this agrees bit-for-bit with the
 * device __half2float and with the ornith_dequant_row oracle. */
static inline float host_f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            int shift = 0;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; shift++; }
            m &= 0x3FFu;
            bits = (sign << 31) | ((uint32_t)(113 - shift) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Round-to-nearest-even float -> half.  Used only to build test data. */
static inline uint16_t host_f32_to_f16(float f)
{
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant       = x & 0x7FFFFFu;
    if (exp == 255) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t q   = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) q++;
    const uint32_t out = ((uint32_t)e << 10) + q;
    if (out >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | out);
}

/* ------------------------------------------------ 6-bit scale/min unpack --- */

/* llama.cpp get_scale_min_k4().  THE TWO BRANCHES ARE NOT THE SAME FORMULA:
 *
 *   j <  4 :  d = q[j  ] & 63            m = q[j+4] & 63
 *   j >= 4 :  d = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
 *             m = (q[j+4] >>   4) | ((q[j  ] >> 6) << 4)
 *
 * i.e. for the first four groups both 6-bit fields live entirely inside one
 * byte, while for the last four the low 4 bits come from q[j+4] and the top 2
 * bits are shifted DOWN out of bits 6..7 of another byte.  Assuming one shared
 * formula made groups 0..3 / 4..7 wrong in W1 (bad=512/512).
 *
 * The hot Q4_K matvec does not call this; it uses the branchless PRMT form
 * (see matvec.cu).  This scalar version is the honest reference used by the
 * dequantize kernel and is checked against the CPU oracle in selftest. */
__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t *q,
                                                          uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

/* ------------------------------------------------------------------- API --
 * One extern "C" entry point per kernel.  Everything is batch = 1,
 * row-major, W[out, in] * x[in] -> y[out] and all accumulation is fp32. */

extern "C" {

/* ---- matvec.cu : dequantize ------------------------------------------- */
/* Dequantize nrows whole rows of a quantized matrix to fp32.
 * W: base of the matrix, row-major, ncols must be a multiple of 256.
 * out: [nrows, ncols] fp32, contiguous.  Bit-exact with ornith_dequant_row
 * when the C oracle is compiled with -ffp-contract=off (see Makefile). */
void orn_dequant_q4k_rows(const void *W, float *out, int nrows, int ncols);
void orn_dequant_q6k_rows(const void *W, float *out, int nrows, int ncols);

/* ---- matvec.cu : GEMV ------------------------------------------------- */
/* Q4_K / Q6_K: warp handles rows_per_warp rows (W1 structure, default 8).
 * ncols multiple of 256, x must be 16-byte aligned.
 * RETURNS 0 when a kernel was launched, -1 when the shape has no instantiation
 * (and y was NOT written).  G1-FIX: an uninstantiated ncols used to fall through
 * the dispatcher silently, leaving y at whatever was in the buffer -- that is
 * how a 4096-wide ssm_out produced a clean zero.  Callers that cannot use an
 * error must at least see it on stderr (MATVEC_ERR|...). */
int orn_matvec_q4k(const void *W, const float *x, float *y, int nrows, int ncols,
                   int rows_per_warp);
int orn_matvec_q6k(const void *W, const float *x, float *y, int nrows, int ncols,
                   int rows_per_warp);
/* G13: the SAME kernels, addressed from a DEVICE table so the host never has to
 * learn which experts were routed (that readback costs one pipeline drain per
 * layer).  grid.y = slot; slot s reads slab d_lo[s] and writes y + s*nrows.
 * The row bodies are the tracked kernels' text with three differences
 * (signature, the W derivation, the y offset); engine/cuda/matvec_sass_guard.sh
 * is the gate that keeps instr = 2766 / k_total = 5.402 and 7.207 intact.
 *   nslab     : grid.y (provision for the WORST case, unused slots exit)
 *   slab_bytes: bytes of ONE expert slab = rows_per_expert * row_bytes
 * RETURNS 0 launched, -1 no instantiation (y NOT written). */
int orn_matvec_q4k_ind(const void *base, size_t slab_bytes,
                       const int *d_lo, const int *d_cnt, int nslab,
                       int x_stride, const float *x, float *y, int nrows,
                       int ncols, int rows_per_warp);
int orn_matvec_q6k_ind(const void *base, size_t slab_bytes,
                       const int *d_lo, const int *d_cnt, int nslab,
                       int x_stride, const float *x, float *y, int nrows,
                       int ncols, int rows_per_warp);

/* F32 / F16: warp handles one row. */
void orn_matvec_f32(const float *W, const float *x, float *y, int nrows, int ncols);
void orn_matvec_f16(const void *W, const float *x, float *y, int nrows, int ncols);

/* ---- norm.cu ---------------------------------------------------------- */
/* y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]   (w may be NULL), fp32 accum.
 * x / y are [nrows, n]; n may be any size. */
void orn_rmsnorm(const float *x, const float *w, float *y, int nrows, int n,
                 float eps);

/* ---- rope.cu ---------------------------------------------------------- */
/* IMRoPE.  Only the first n_rot dims of every head rotate; the remaining
 * head_dim - n_rot dims are left untouched (the apply kernel never reads or
 * writes them).  Pairs are NEOX half-split: (j, j + n_rot/2).
 *
 * cs: table produced by orn_imrope_table, [n_tok][n_rot/2] float2(cos, sin)
 * pos4: [4][n_tok] int32 positions, rows = t / h / w / e.  Pair index j uses
 *       position row (j % 3): 0 -> t, 1 -> h, 2 -> w  (sections 11/11/10 over
 *       the 32 pairs).  Text-only input repeats the same pos in all four rows,
 *       so the three sectors degenerate to a plain NEOX rotation.
 * inv_freq: [n_rot/2] float, inv_freq[j] = freq_base^(-j/(n_rot/2)). */
void orn_imrope_table(float *cs, const int32_t *pos4, const float *inv_freq,
                      int n_tok, int n_rot);
/* v: [n_tok][n_head][head_dim] fp32, in place. */
void orn_imrope_apply(float *v, const float *cs, int n_tok, int n_head,
                      int head_dim, int n_rot);

/* ---- gating.cu -------------------------------------------------------- */
void orn_silu(const float *x, float *y, int n);       /* x * sigmoid(x)   */
void orn_sigmoid(const float *x, float *y, int n);    /* 1 / (1 + e^-x)   */
void orn_softplus(const float *x, float *y, int n);   /* log(1 + e^x)     */
void orn_swiglu(const float *g, const float *u, float *y, int n);  /* silu(g)*u */
void orn_mul(const float *a, const float *b, float *y, int n);     /* a*b */
void orn_add(const float *a, const float *b, float *y, int n);     /* a+b */

} /* extern "C" */

#endif /* ORNITH_CUDA_COMMON_CUH */



