// W1-R: Q4_K GEMV microbenchmark kernel -- ONE WARP HANDLES R ROWS.
//   W[nrows, 2048] (Q4_K) * x[2048] (fp32) -> y[nrows] (fp32), batch = 1
//
// Q4_K block (144 B / 256 weights): { fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128] }
// dequant:  w_j = d*sc_g * q_j - dmin*m_g   (32 weights share one (sc,m))
// fp32 accumulation everywhere (hard constraint: no half2/int accumulate).
//
// W1-R changes vs W1:
//   1. one warp processes R rows (R = 1/2/4/8 chosen at launch).  The x[] loads
//      (2x LDG.128) and the per-group sum_x (6x FADD) are now shared by all R
//      rows: they are hoisted out of the per-row inner loop.  That is the whole
//      amortisation win -- the dequant/FFMA work itself is per row and stays.
//   2. the 6-bit scale unpack is done ONCE per row into shared memory
//      (float4 (s0,t0,s1,t1) per (block, group-pair)), so the block loop only
//      pays one LDS.128 per row-block.  The decode is now branchless (PRMT with a
//      per-lane selector), which is what drops the old 130-instruction prologue.
//   3. VARIANT 1 (half magic) is the DEFAULT: PRMT builds the fp16 pattern
//      (1024+n) via y=0x6400, __half2float -> HADD2.F32 (FMA pipe), and the
//      -1024 is folded into the min term (t' = dmin*m + 1024*d*sc).
//      VARIANT 0 (PRMT + I2F.F32.S32) is kept for comparison.
//
// build: ./build.sh   (no GPU needed)
// run  : see W1-runbook.md -- ./bench needs a Router-approved GPU window.

#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>

#define QK_K            256
#define K_SCALE_SIZE    12
#define NCOLS           2048
#define BLOCKS_PER_ROW  (NCOLS / QK_K)          /* 8 */
#define ROW_BYTES       (BLOCKS_PER_ROW * 144)  /* 1152 */
#define WARPS_PER_BLOCK 8
#define MAX_R           8

struct alignas(16) block_q4_K {
    __half  d;
    __half  dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

template <int MAGIC, int K>
__device__ __forceinline__ float nib(uint32_t v) {
    if (MAGIC) {
        /* fp16 bit pattern 0x6400|n == (1024+n), exact for 0<=n<16 (n already
         * carries its own scale factor: lo nibble -> n, hi nibble -> 16q) */
        const uint32_t t = __byte_perm(v, 0x6400u, 0x4450u | (uint32_t)K);
        return __half2float(__ushort_as_half((unsigned short)t));
    }
    const uint32_t t = __byte_perm(v, 0u, 0x4440u | (uint32_t)K);
    return (float)(int)t;
}

/* VARIANT 1 only: build TWO fp16 magic numbers (1024+n0, 1024+n1) with ONE PRMT
 * and convert both with the pair converter.  SEL selects source bytes {0,1} or
 * {2,3} of the masked qs word; y=0x64006400 supplies the two 0x64 exponent
 * bytes (register bytes 1 and 3 of y -> source nibbles 5 and 7). */
template <int SEL0, int SEL1, int SEL2, int SEL3>
__device__ __forceinline__ float2 nib2(uint32_t v) {
    const uint32_t t = __byte_perm(v, 0x64006400u, SEL0 | (SEL1 << 4) | (SEL2 << 8) | (SEL3 << 12));
    return __half22float2(*reinterpret_cast<const __half2 *>(&t));
}

// ---------------------------------------------------------------- kernel ----
// one warp == R rows; each lane owns 4 bytes of qs per block = 8 weights/block,
// the SAME 4 bytes worth of x is reused by all R rows.
template <int MAGIC, int R>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void q4k_gemv_r(const block_q4_K *__restrict__ W,
                const float4     *__restrict__ x4,
                float            *__restrict__ y,
                int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WARPS_PER_BLOCK][R][BLOCKS_PER_ROW][4];

    const float S1S = 0.0625f;   /* hi nibbles carry 16*q */

    /* ----- per-lane 6-bit decode geometry (loop invariant) ------------------ */
    const int b  = lane >> 2;              /* block 0..7               */
    const int gp = (lane & 3) * 2;         /* group pair 0,2,4,6       */
    /* PRMT selector, source bytes {A(=scales[0..3]) : C(=scales[8..11])}:
     *   byte0 <- element gp   -> A[gp] for gp<4, C[gp-4] for gp>=4
     *   byte1 <- element gp+1 -> likewise
     * i.e. the packed 6-bit words A[0..3] and C[0..3] are indexed by the same
     * nibble value gp / gp+1, in one PRMT. bytes2,3 are zeroed (nibble 4). */
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    /* min-side: for gp<4 the low nibble of B[j], for gp>=4 the high nibble of C[k] */
    const int msh = (gp < 4) ? 0 : 4;
    /* the two high bits of the 6-bit field come from a DIFFERENT place in the
     * two cases, and they do NOT land in the same bit positions:
     *   j<4 : sc = A[j] & 63            -> bits 4,5 stay put   (mask 0x30, >>0)
     *   j>=4: sc = (C[k]&0x0F)|((A[k]&0xC0)>>2) -> bits 6,7 move to 4,5 (mask 0xC0, >>2)
     * Both cases read that byte from A (aw) / B (bw): for j<4 aw/bw ARE the same
     * byte as the low nibble source, so one PRMT per operand still covers both. */
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    /* rows this warp owns (clamped: out-of-range rows read the last valid row
     * and are simply not stored -- no OOB access, no special-case branch in the
     * hot loop) */
    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * BLOCKS_PER_ROW;   /* IMNMX, no branch */
        acc[r] = 0.f;
    }

    /* ---------- prologue: branchless 6-bit scale decode -> shared ----------- */
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
        const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
        const float d    = __low2float(dm);
        const float dmin = __high2float(dm);
        const float dh   = d * S1S;
        const uint32_t A = h.y, B = h.z, C = h.w;

        const uint32_t scw = __byte_perm(A, C, sel);   /* scale low nibbles (2 groups) */
        const uint32_t smw = __byte_perm(B, C, sel);   /* min low nibbles   (2 groups) */
        const uint32_t aw  = __byte_perm(A, A, sel);   /* A[j] top bits     (2 groups) */
        const uint32_t bw  = __byte_perm(B, B, sel);   /* B[j] top bits     (2 groups) */

        /* 6 bits = 4 packed low bits + 2 high bits taken from A[] / B[]:
         *   j<4 : (A[j]&0x0F) | ((A[j]&0x30))            == A[j] & 63
         *   j>=4: (C[k]&0x0F) | ((A[k]&0xC0) >> 2)       k = j-4
         * (2026-11-26 window: two bugs here -- first reading the top bits out of
         *  C instead of A, then assuming both halves share one formula. Both
         *  made groups 0..3/4..7 wrong -> bad=512/512. Now verified against the
         *  reference get_scale_min_k4 by exhaustive PRMT emulation, 4000/4000.) */
        const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
        const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

        const float s0 = d    * (float)( sb        & 0xFFu);
        const float s1 = dh   * (float)((sb >> 8)  & 0xFFu);
        float       t0 = dmin * (float)( mb        & 0xFFu);
        float       t1 = dmin * (float)((mb >> 8)  & 0xFFu);
        if (MAGIC) { t0 = fmaf(1024.0f, s0, t0); t1 = fmaf(1024.0f, s1, t1); }

        stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
    }
    __syncwarp();

    /* ------------------------------ main loop ------------------------------- */
    const int gp8 = lane >> 3;    /* group pair index for the shared float4      */
    const int e   = lane & 7;     /* element chunk inside a 32-float group       */
    const float4 *xp = x4 + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < BLOCKS_PER_ROW; ++b2) {
        /* ---- x side: loaded ONCE, reused by all R rows (the amortisation) --- */
        const float4 xa = xp[0];
        const float4 xb = xp[8];
        const float  ax0 = (xa.x + xa.y) + (xa.z + xa.w);
        const float  ax1 = (xb.x + xb.y) + (xb.z + xb.w);
        xp += 64;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 st = stab[warp][r][b2][gp8];          /* s0,t0,s1,t1 */
            const uint32_t p = reinterpret_cast<const uint32_t *>(rp[r][b2].qs)[lane];
            const uint32_t lo = p & 0x0F0F0F0Fu;
            const uint32_t hi = p & 0xF0F0F0F0u;

            float aq0, aq1;
            if (MAGIC) {
                const float2 l0 = nib2<0, 5, 1, 7>(lo);
                const float2 l1 = nib2<2, 5, 3, 7>(lo);
                const float2 h0 = nib2<0, 5, 1, 7>(hi);
                const float2 h1 = nib2<2, 5, 3, 7>(hi);
                aq0 = l0.x * xa.x + l0.y * xa.y + l1.x * xa.z + l1.y * xa.w;
                aq1 = h0.x * xb.x + h0.y * xb.y + h1.x * xb.z + h1.y * xb.w;
            } else {
                aq0 = nib<MAGIC, 0>(lo) * xa.x + nib<MAGIC, 1>(lo) * xa.y
                    + nib<MAGIC, 2>(lo) * xa.z + nib<MAGIC, 3>(lo) * xa.w;
                aq1 = nib<MAGIC, 0>(hi) * xb.x + nib<MAGIC, 1>(hi) * xb.y
                    + nib<MAGIC, 2>(hi) * xb.z + nib<MAGIC, 3>(hi) * xb.w;
            }
            acc[r] = fmaf(st.x, aq0, acc[r]);
            acc[r] = fmaf(-st.y, ax0, acc[r]);
            acc[r] = fmaf(st.z, aq1, acc[r]);
            acc[r] = fmaf(-st.w, ax1, acc[r]);
        }
    }

    /* ------------------------------- epilogue ------------------------------- */
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[rowbase + r] = a;
    }
}

// ---------------------------------------------------------------- launcher --
template <int MAGIC>
static inline void launch_r(const block_q4_K *W, const float4 *x4, float *y,
                            int nrows, int R)
{
    const dim3 block(WARPS_PER_BLOCK * 32);
    switch (R) {
        case 1: q4k_gemv_r<MAGIC, 1><<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, block>>>(W, x4, y, nrows); break;
        case 2: q4k_gemv_r<MAGIC, 2><<<(nrows + 2 * WARPS_PER_BLOCK - 1) / (2 * WARPS_PER_BLOCK), block>>>(W, x4, y, nrows); break;
        case 8: q4k_gemv_r<MAGIC, 8><<<(nrows + 8 * WARPS_PER_BLOCK - 1) / (8 * WARPS_PER_BLOCK), block>>>(W, x4, y, nrows); break;
        default: q4k_gemv_r<MAGIC, 4><<<(nrows + 4 * WARPS_PER_BLOCK - 1) / (4 * WARPS_PER_BLOCK), block>>>(W, x4, y, nrows); break;
    }
}

extern "C" void launch_q4k_gemv(const void *W, const float *x, float *y,
                                int nrows, int variant, int rows_per_warp)
{
    const block_q4_K *Wk = reinterpret_cast<const block_q4_K *>(W);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    if (variant == 1) launch_r<1>(Wk, x4, y, nrows, rows_per_warp);
    else              launch_r<0>(Wk, x4, y, nrows, rows_per_warp);
}
