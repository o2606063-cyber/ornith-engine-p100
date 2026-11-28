/* matvec.cu -- G1 GEMV kernels: Q4_K / Q6_K / F32 / F16, batch = 1.
 *
 *   y[out] = W[out, in] . x[in]        (row-major weights, fp32 x and y)
 *
 * The Q4_K kernel is bench/micro/q4k_gemv.cu (W1-R, 406 GB/s, k_total = 5.402
 * on P100) carried over unchanged except that
 *   - the MAGIC/half-magic variant is gone.  VARIANT 0 (PRMT + I2F.F32.S32) is
 *     the only path: the half magic path (fp16 pattern 1024+n) measured
 *     bad=18/512 and is forbidden for the gate numbers.
 *   - BLOCKS_PER_ROW became the template parameter NB so the same kernel can
 *     serve 2048- and 512-wide matrices.  With NB = 8, R = 8 the emitted SASS
 *     is expected to be the W1 binary: 2766 instructions, k_total = 5.402.
 *   - G1-FIX: the prologue block index used to be the literal `lane >> 2`, so
 *     every row was decoded as if NB were 8 (OOB global read + OOB shared store
 *     for NB < 8, which is what killed MoE ffn_down_exps, ncols = 512).  It is
 *     now bounded by NB, and NB = 16 (the 4096-wide ssm_out / attn_output) is
 *     instantiated for R <= 4.  The NB = 8 guard folds away at compile time, so
 *     the W1 numbers above are unchanged.
 *   - unsupported (ncols, rows_per_warp) pairs are a loud non-zero return, never
 *     a silent no-op: y left untouched once cost a whole chain of zeros.
 * Do not "clean up" the hot loop: the 6-bit scale decode, the shared-memory
 * scale stash, the x-side hoisting and the min(rr, nrows-1) row clamp are all
 * load-bearing (k and register pressure were measured, see bench/micro/W1-sass.md).
 *
 * Q6_K uses the same one-warp-R-rows structure.  Its 210-byte block stride
 * means every ql/qh access must stay a byte load (2-byte alignment only).
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>

#include "common.cuh"

#define WARPS_PER_BLOCK 8
#define MAX_R           8

/* G14: the exact row count this work is about -- the router (ffn_gate_inp,
 * 256 x 2048 F32) and the shared-expert gate/up (256 x 2048 Q4_K).  Kept to that
 * one value on purpose: the 512-row expert projections and the 2048-row down
 * projections are already close to their arithmetic (moe_gu 25 us, moe_down
 * unchanged) and re-shaping them is a different measurement. */
#define SMALLGEMV_MAXROWS 256

/* ====================================================== dequantize (rows) ==
 * Reference-oriented, one thread per weight.  Mirrors ornith_dequant_row
 * operation for operation, with explicit __fmul_rn / __fsub_rn so that no FMA
 * contraction can move the rounding: the C oracle is compiled with
 * -ffp-contract=off, hence the two agree bit-for-bit (the selftest asserts
 * max ULP difference == 0).
 */

__global__ void dequant_q4k_kernel(const block_q4_K *__restrict__ W,
                                   float *__restrict__ out,
                                   int nbpr)      /* blocks (256 w) per row */
{
    const int e   = threadIdx.x;                  /* element inside the block */
    const int blk = blockIdx.x;                   /* blk = row * nbpr + b       */
    if (e >= QK_K) return;

    const uint8_t *bp = reinterpret_cast<const uint8_t *>(W + blk);
    const float d    = __half2float(reinterpret_cast<const __half *>(bp)[0]);
    const float dmin = __half2float(reinterpret_cast<const __half *>(bp)[1]);
    const uint8_t *scales = bp + 4;
    const uint8_t *qs     = bp + 16;

    const int g = e >> 5;                         /* group 0..7 (32 w each)   */
    const int l = e & 31;
    uint8_t sc, m;
    get_scale_min_k4(g, scales, &sc, &m);

    const float d1 = __fmul_rn(d,    (float)sc);
    const float m1 = __fmul_rn(dmin, (float)m);
    /* groups come in pairs packed in one qs byte: even group = low nibble,
     * odd group = high nibble, and the pair index is g/2 (32 bytes per pair) */
    const uint8_t qv = qs[(g >> 1) * 32 + l];
    const float nib  = (float)((g & 1) ? (qv >> 4) : (qv & 0x0Fu));
    out[(size_t)blk * QK_K + e] = __fsub_rn(__fmul_rn(d1, nib), m1);
}

__global__ void dequant_q6k_kernel(const block_q6_K *__restrict__ W,
                                   float *__restrict__ out,
                                   int nbpr)
{
    const int e   = threadIdx.x;
    const int blk = blockIdx.x;
    if (e >= QK_K) return;

    const uint8_t *bp = reinterpret_cast<const uint8_t *>(W + blk);
    const float d = __half2float(reinterpret_cast<const __half *>(bp + 208)[0]);

    const int nh = e >> 7;                        /* half 0 / 1 (128 w each)  */
    const int p  = e & 127;
    const int q  = p >> 5;                        /* quarter 0..3             */
    const int l  = p & 31;
    const int is = l >> 4;

    const uint8_t *ql = bp + nh * 64;
    const uint8_t *qh = bp + 128 + nh * 32;
    const int8_t  *sc = reinterpret_cast<const int8_t *>(bp + 192) + nh * 8;

    const uint8_t byte = ql[l + ((q & 1) ? 32 : 0)];
    const int nib = (q >= 2) ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
    const int hi  = (int)((qh[l] >> (2 * q)) & 3u) << 4;
    const int qi  = (nib | hi) - 32;

    out[(size_t)blk * QK_K + e] =
        __fmul_rn(__fmul_rn(d, (float)sc[is + 2 * q]), (float)qi);
}

extern "C" void orn_dequant_q4k_rows(const void *W, float *out, int nrows, int ncols)
{
    if (ncols % QK_K != 0) { fprintf(stderr, "dequant_q4k: ncols %d %% 256 != 0\n", ncols); return; }
    const int nbpr = ncols / QK_K;
    dequant_q4k_kernel<<<nrows * nbpr, QK_K>>>(reinterpret_cast<const block_q4_K *>(W),
                                              out, nbpr);
}

extern "C" void orn_dequant_q6k_rows(const void *W, float *out, int nrows, int ncols)
{
    if (ncols % QK_K != 0) { fprintf(stderr, "dequant_q6k: ncols %d %% 256 != 0\n", ncols); return; }
    const int nbpr = ncols / QK_K;
    dequant_q6k_kernel<<<nrows * nbpr, QK_K>>>(reinterpret_cast<const block_q6_K *>(W),
                                              out, nbpr);
}

/* ================================================================== Q4_K ==
 * One warp handles R rows.  Each lane owns 4 bytes of qs per block (= 8
 * weights) and the same 4 bytes worth of x is reused by all R rows: the x
 * loads (2x LDG.128) and the per-group sum_x (6x FADD) are hoisted out of the
 * per-row loop.  The 6-bit scale decode is done once per (row, block) into
 * shared memory, branchless, via one PRMT per operand.
 */

/* PRMT + I2F.F32.S32: extract nibble K of a masked qs word as an integer. */
template <int K>
__device__ __forceinline__ float nibf(uint32_t v)
{
    const uint32_t t = __byte_perm(v, 0u, 0x4440u | (uint32_t)K);
    return (float)(int)t;
}

template <int R, int NB>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void q4k_matvec_r(const block_q4_K *__restrict__ W,
                  const float4     *__restrict__ x4,
                  float            *__restrict__ y,
                  int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WARPS_PER_BLOCK][R][NB][4];

    const float S1S = 0.0625f;   /* hi nibbles carry 16*q */

    /* ----- per-lane 6-bit decode geometry (loop invariant) ------------------ */
    /* Four lanes decode one 256-weight block (lane & 3 picks one of the four
     * float4 scale slots of that block), so one 32-lane warp covers 8 blocks per
     * pass and the pass count is a compile-time (NB + 7) / 8.
     *
     * NB IS A HARD BOUND, NOT 8.  Until G1-FIX the block index was the literal
     * `lane >> 2`, i.e. always 0..7, so the prologue decoded each row as if it
     * had 8 blocks: with NB < 8 that read past the end of the row -- and past
     * the end of the last slab, hence "illegal memory access" on
     * blk.5.ffn_down_exps, ncols = 512, NB = 2 -- and stored past the third
     * dimension of stab.  The guard below is the fix: a lane whose block index
     * falls outside NB neither loads nor stores.
     *
     * For NB = 8 (the W1 shape) and NB = 16 (an exact multiple of 8) the guard
     * folds away at compile time, so the R=8 NB=8 kernel still measures the
     * tracked 2766 instructions / k_total = 5.402. */
    constexpr int PRO_PASSES = (NB + 7) / 8;   /* 1 for NB <= 8, 2 for NB=16 */
    const int gp = (lane & 3) * 2;         /* group pair 0,2,4,6       */
    /* PRMT selector, source bytes {A(=scales[0..3]) : C(=scales[8..11])}:
     *   byte0 <- element gp   -> A[gp] for gp<4, C[gp-4] for gp>=4
     *   byte1 <- element gp+1 -> likewise
     * so the packed 6-bit words A[0..3] and C[0..3] are indexed by the same
     * nibble value gp / gp+1, in one PRMT. bytes 2,3 are zeroed (nibble 4). */
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    /* min side: for gp<4 the low nibble of B[j], for gp>=4 the high nibble of C */
    const int msh = (gp < 4) ? 0 : 4;
    /* The two high bits of the 6-bit field come from a DIFFERENT place in the
     * two cases and do NOT land in the same bit positions:
     *   j<4 : sc = A[j] & 63 -> bits 4,5 stay    (mask 0x30, >>0)
     *   j>=4: sc = (C[k]&0x0F)|((A[k]&0xC0)>>2) -> bits 6,7 move to 4,5
     * Both cases read that byte from A (aw) / B (bw). */
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    /* rows this warp owns (clamped: out-of-range rows read the last valid row
     * and are simply not stored -- no OOB access, no special case in the loop) */
    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * NB;
        acc[r] = 0.f;
    }

    /* ---------- prologue: branchless 6-bit scale decode -> shared -----------
     * `b` is the block index INSIDE this row and is bounded by NB (see the
     * geometry note above).  The `(NB % 8) == 0` term is a compile-time true for
     * NB = 8 / NB = 16, so those two kernels keep an unconditional prologue with
     * no extra instruction. */
#pragma unroll
    for (int pp = 0; pp < PRO_PASSES; ++pp) {
        const int b = (lane >> 2) + pp * 8;        /* block index 0 .. NB-1 */
        if ((NB % 8) == 0 || b < NB) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * S1S;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);  /* scale low nibbles */
                const uint32_t smw = __byte_perm(B, C, sel);  /* min low nibbles   */
                const uint32_t aw  = __byte_perm(A, A, sel);  /* A[j] top bits     */
                const uint32_t bw  = __byte_perm(B, B, sel);  /* B[j] top bits     */

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d  * (float)( sb        & 0xFFu);
                const float s1 = dh * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
    }
    __syncwarp();

    /* ------------------------------ main loop ------------------------------- */
    const int gp8 = lane >> 3;    /* group pair index for the shared float4      */
    const int e   = lane & 7;     /* element chunk inside a 32-float group       */
    const float4 *xp = x4 + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < NB; ++b2) {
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

            const float aq0 = nibf<0>(lo) * xa.x + nibf<1>(lo) * xa.y
                            + nibf<2>(lo) * xa.z + nibf<3>(lo) * xa.w;
            const float aq1 = nibf<0>(hi) * xb.x + nibf<1>(hi) * xb.y
                            + nibf<2>(hi) * xb.z + nibf<3>(hi) * xb.w;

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

/* ================================================================== Q6_K ==
 * Quarter-major lane map (G9).  One warp owns R rows.  Each lane owns FOUR
 * CONSECUTIVE l' (l = 4c .. 4c+3) inside ONE quarter pair {p, p+2} of one
 * half: 8 weights per block, and 2 halves x 2 pairs x 8 chunks = 32 lanes
 * cover a 256-weight block exactly once.  Lane = nh*16 + p*8 + c.
 *
 * ggml element index inside a block (checked against ornith_dequant_row):
 *   e = 128*nh + 32*q + l, is = l/16
 *     code  = nib4(ql[nh*64 + 32*(q&1) + l]) | 2bit(qh[nh*32 + l], 2q), -32
 *     scale = sc[nh*8 + 2*q + is]                       (d fused in)
 *   nib4 = low nibble of ql for q < 2, high nibble for q >= 2.
 *
 * Why this map:
 *   - q = p and q = p+2 read the SAME 4 ql bytes (low / high nibble) and the
 *     SAME 4 qh bytes (2-bit fields 2p and 2p+4), so the 6-bit assembly is a
 *     word-level operation on FOUR weights at a time instead of one;
 *   - a lane needs only TWO scales (sc[is + 2p], sc[is + 2p + 4]) instead of
 *     eight, and l = 4c..4c+3 never crosses a 16-value run (is = c >> 2), so
 *     the scale is fetched once per (row, block, quarter) and not per weight;
 *   - x is four CONSECUTIVE floats per quarter and 16-byte aligned, so the x
 *     side is 2x LDG.128 (hoisted out of the R-row loop) instead of 8x LDG.32.
 *
 * 210-byte block stride: block bases are only 2-byte aligned, so the 4-byte ql
 * and qh words are fetched as 2x U16 + one PRMT (0x5410).  A plain U32 load
 * would fault on every odd block.
 *
 * Bit assembly, four weights per pass (p is a per-lane runtime constant, so
 * the two shifts are register shifts: same cost as immediates, but they cannot
 * be folded away when the amount is 0 -- 1 instruction, not worth a variant):
 *   cA = (qlw & 0x0F0F0F0F) | ((qhw << (4-2p)) & 0x30303030)   field 2p  -> 4,5
 *   cB = ((qlw >> 4) & 0x0F0F0F0F) | ((qhw >> 2p) & 0x30303030) field 2p+4 -> 4,5
 * The 32-bit shifts DO cross byte boundaries; masking with 0x30303030 keeps
 * exactly the bits that came from the wanted field, so the result is exact.
 *
 * Zero point: (c - 32) is never materialised per weight.  sum_j (c_j - 32) x_j
 * = sum_j c_j x_j - 32 sum_j x_j, and -32*sum_j x_j is just the FIRST FFMA's
 * addend for that quarter -- computed once per (block, lane) OUTSIDE the R-row
 * loop because the x side is shared by all R rows.  That removes one integer
 * add per weight; every accumulation stays fp32 and per-weight independent, so
 * the dot product is only reassociated (well inside the 1e-5 vector gate).
 *
 * Scales: still fused with d in the transposed shared stash, but the slot map
 * changes from q to 2*(q&1) + (q>>1) == (0,2,1,3), so that the two quarters a
 * lane owns (q = p and q = p+2) are ADJACENT:
 *     stab[warp][r][bb][nh*8 + is*4 + 2*p + {0,1}] = d * sc[nh*8 + 2q + is]
 * One LDS.64 per row-block fetches both.  (The old map needed four quarters per
 * lane, hence the q-ordered layout and two LDS.128; the transposition itself --
 * native order is sc[2q+is], a lane wants the quarters of its OWN is -- is
 * still required and is kept.  Verified against the oracle by tmp/g9_mirror.py.)
 *
 * Address arithmetic: each lane's ql and qh byte offsets (nh*64 + p*32 + 4c and
 * nh*32 + 4c) differ by 32*(nh+p), so ONE per-row base pointer cannot serve
 * both.  Two per-row pointers with the lane offset folded in (pqr, phr) are
 * hoisted before the loops; every access inside the unrolled block loop is then
 * a pure immediate offset.  Writing it as `base[r] + bb*210 + o_ql` instead
 * makes ptxas rebuild a 64-bit address per access (measured: +1956 XMAD,
 * 128 registers, k_total 13.4 -- worse than the old kernel).  A LANE-UNIFORM
 * per-row base (pub[]) is used for the prologue for the same reason.
 *
 * MEASURED (nvcc 12.9, -arch=sm_60, ptxas -O3, no GPU used):
 *     old map : instr=4884  k_total=9.539   (ncols=2048, R=8, NB=8)
 *     new map : instr=3690  k_total=7.207   0 spill, 128 reg, 32 KB smem
 *   i.e. -1194 instructions / -1.43 per weight.  This is NOT the 4-5 that the
 *   G1 note projected; the measured body is already ~5.0/weight (8 PRMT + 8
 *   I2F + 10 FFMA + 7 mask/blend + 4 LDG + 1 LDS = 38 per 8 weights) and the
 *   remaining ~2.2/weight is prologue (6), address arithmetic (~6), x side
 *   (1.25) and epilogue (1.25) per row-block.  The projection assumed the
 *   6-bit code could be assembled without a per-weight extract; it cannot:
 *   PRMT(or BFE) + I2F + FFMA = 3 instructions per weight is the floor for
 *   fp32 accumulation on sm_60, and Q6_K additionally needs 8 bytes per lane
 *   per block (vs Q4_K's 4.5) fetched through 2-byte alignment.
 *
 * G9a BUG (first drop, caught on the GPU by matvec_q6k / g4): `o_qh` was
 * `nh*32 + 4*c`, i.e. qh relative to qh[0], and the pointer was built as
 * `base + o_qh` -- the 128-byte ql[] prefix was missing, so the 2-bit fields
 * were read out of the ql region.  dequant_q6k stayed bit-exact because it is a
 * different kernel, which is exactly why the failure looked like a pure
 * "lane/output mismatch": values matched, index pairing did not.  The lesson is
 * the check, not the constant: tmp/g9_mirror.py v1 compared weight VALUES only
 * and passed; v2 copies the kernel's offset expressions verbatim, models the
 * shared stash, and asserts per weight that the ql byte, the qh byte, the int8
 * scale (through the transposition) and the x element all equal the oracle's
 * for the SAME linear element index -- and it re-runs with the two bugs above
 * injected to prove it can fail.  Keep that property if the map is ever touched.
 */

/* byte K of a packed 4-code word -> float.  PRMT moves the byte to bit 0-7,
 * I2F.F32.S32 converts; the code word has bits 6,7 clear, so no mask needed. */
template <int K>
__device__ __forceinline__ float u8f(uint32_t v)
{
    return (float)(int)__byte_perm(v, 0u, 0x4440u | (uint32_t)K);
}

/* 4 consecutive bytes at a 2-byte-aligned address, assembled with one PRMT. */
__device__ __forceinline__ uint32_t ld4u16(const uint8_t *p)
{
    const uint32_t a = (uint32_t)*reinterpret_cast<const uint16_t *>(p);
    const uint32_t b = (uint32_t)*reinterpret_cast<const uint16_t *>(p + 2);
    return __byte_perm(a, b, 0x5410u);
}

template <int R, int NB>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void q6k_matvec_r(const block_q6_K *__restrict__ W,
                  const float      *__restrict__ x,
                  float            *__restrict__ y,
                  int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    /* --------------------- lane geometry (loop invariant) ------------------ */
    const int nh  = lane >> 4;          /* half 0 / 1                            */
    const int pq  = (lane >> 3) & 1;    /* quarter pair: 0 -> {0,2}, 1 -> {1,3}  */
    const int c   = lane & 7;           /* l' chunk: l = 4c .. 4c+3              */
    const int is  = c >> 2;             /* 16-value scale run of that chunk      */

    /* o_qh is the offset INSIDE qh[]; the qh array itself starts at byte 128 of
     * the block (ql[128] comes first).  Dropping that +128 makes the kernel read
     * the 2-bit fields out of the ql region: dequant_q6k stays bit-exact (it is
     * a different kernel) while matvec_q6k goes wildly wrong -- exactly how the
     * first G9 drop failed (vec_rel 1.65, g4 red).  Keep the offset in one
     * place, with the 128 spelled out. */
    const int o_ql = nh * 64 + pq * 32 + 4 * c;    /* 4 ql bytes              */
    const int o_qh = QK_K / 2 + nh * 32 + 4 * c;   /* 4 qh bytes == 128 + ... */
    const int shA  = 4 - 2 * pq;                   /* field 2p   -> bits 4,5  */
    const int shB  = 2 * pq;                       /* field 2p+4 -> bits 4,5  */

    /* x side: four consecutive floats per quarter, both 16-byte aligned.
     * Element index inside the block is 128*nh + 32*q + l (q = pq or pq+2),
     * so in float4 units the two quarter bases are 32*nh + 8*pq + c and +16. */
    const float4 *xp4 = reinterpret_cast<const float4 *>(x) + 32 * nh + 8 * pq + c;

    /* shared scale stash, slot map 2*(q&1)+(q>>1) = (0,2,1,3) */
    const int warm = (lane >> 1) & 3;                       /* prologue lane -> q */
    const int slidx = (lane >> 3) * 8 + (lane & 1) * 4 + (((warm & 1) << 1) | (warm >> 1));
    const int sbase = nh * 8 + is * 4 + 2 * pq;             /* this lane's float2 */

    __shared__ __align__(16) float stab[WARPS_PER_BLOCK][R][NB][16];

    const int      rowstride = NB * (int)sizeof(block_q6_K);
    const uint8_t *Wb = reinterpret_cast<const uint8_t *>(W);

    /* prologue: fuse d with the 16 int8 scales of every (row, block).
     * pub[] is the LANE-UNIFORM block base of each row, so `d` (offset 208) and
     * the scale byte (offset 192 + lane, the lane part hoisted into kqc once)
     * are both pure immediate offsets off one register pair per row.  Writing
     * `base[r] + o + lane` instead rebuilds a 64-bit address per (row, block):
     * measured +128 XMAD / 3700 instructions. */
    const uint8_t *pqr[R], *phr[R];
    {
        const uint8_t *pub[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            pub[r] = Wb + (size_t)min(rowbase + r, nrows - 1) * rowstride;
        const int kqc = 192 + lane;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *qb = pub[r] + kqc;
#pragma unroll
            for (int bb = 0; bb < NB; ++bb) {
                const int o = bb * (int)sizeof(block_q6_K);
                const float d = __half2float(*reinterpret_cast<const __half *>(pub[r] + o + 208));
                if (lane < 16)
                    stab[warp][r][bb][slidx] = d * (float)(int)((const int8_t *)qb)[o];
            }
        }

        /* reuse pub[]'s registers for the main-loop pointers (it is dead here) */
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *base = pub[r];
            pqr[r] = base + o_ql;
            phr[r] = base + o_qh;
        }
    }
    __syncwarp();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        /* ---- x side: loaded ONCE per block, reused by all R rows --------- */
        const float4 xa = xp4[0];
        const float4 xb = xp4[16];
        const int    bo = bb * (int)sizeof(block_q6_K);
        xp4 += 64;

        /* -32 * sum(x) of each quarter: the zero point of the 6-bit code,
         * paid once per (block, quarter) instead of once per weight. */
        const float Ka = -32.f * ((xa.x + xa.y) + (xa.z + xa.w));
        const float Kb = -32.f * ((xb.x + xb.y) + (xb.z + xb.w));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            /* 8 weights = one quarter pair, 4 ql + 4 qh bytes */
            const uint32_t qlw = ld4u16(pqr[r] + bo);
            const uint32_t qhw = ld4u16(phr[r] + bo);

            const uint32_t cA = (qlw & 0x0F0F0F0Fu) | ((qhw << shA) & 0x30303030u);
            const uint32_t cB = ((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> shB) & 0x30303030u);

            const float2 s2 = *reinterpret_cast<const float2 *>(&stab[warp][r][bb][sbase]);

            /* one FFMA per weight: the -32 zero point is the chain's addend */
            float ta = fmaf(u8f<0>(cA), xa.x, Ka);
            ta = fmaf(u8f<1>(cA), xa.y, ta);
            ta = fmaf(u8f<2>(cA), xa.z, ta);
            ta = fmaf(u8f<3>(cA), xa.w, ta);

            float tb = fmaf(u8f<0>(cB), xb.x, Kb);
            tb = fmaf(u8f<1>(cB), xb.y, tb);
            tb = fmaf(u8f<2>(cB), xb.z, tb);
            tb = fmaf(u8f<3>(cB), xb.w, tb);

            acc[r] = fmaf(s2.x, ta, acc[r]);
            acc[r] = fmaf(s2.y, tb, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[rowbase + r] = a;
    }
}

/* ============================================================ F32 / F16 ==
 * One warp per row, float4 / uint4 wide.  Not on the hot path for decode but
 * needed for the router (F32), output_norm-style vectors and the selftest.
 */

__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void f32_matvec_kernel(const float *__restrict__ W, const float *__restrict__ x,
                       float *__restrict__ y, int nrows, int ncols)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= nrows) return;

    const float *w = W + (size_t)row * ncols;
    float acc = 0.f;

    if ((ncols & 3) == 0) {
        const float4 *w4 = reinterpret_cast<const float4 *>(w);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const int n4 = ncols >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 a = w4[i];
            const float4 b = x4[i];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (int i = lane; i < ncols; i += 32) acc = fmaf(w[i], x[i], acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void f16_matvec_kernel(const __half *__restrict__ W, const float *__restrict__ x,
                       float *__restrict__ y, int nrows, int ncols)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= nrows) return;

    const __half *w = W + (size_t)row * ncols;
    float acc = 0.f;

    if ((ncols & 7) == 0) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(w);   /* 8 halves */
        const int n8 = ncols >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4 v = w4[i];
            const int base = i * 8;
            const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&v.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&v.y));
            const float2 c = __half22float2(*reinterpret_cast<const __half2 *>(&v.z));
            const float2 d = __half22float2(*reinterpret_cast<const __half2 *>(&v.w));
            acc = fmaf(a.x, x[base + 0], acc);
            acc = fmaf(a.y, x[base + 1], acc);
            acc = fmaf(b.x, x[base + 2], acc);
            acc = fmaf(b.y, x[base + 3], acc);
            acc = fmaf(c.x, x[base + 4], acc);
            acc = fmaf(c.y, x[base + 5], acc);
            acc = fmaf(d.x, x[base + 6], acc);
            acc = fmaf(d.y, x[base + 7], acc);
        }
    } else {
        for (int i = lane; i < ncols; i += 32) acc = fmaf(__half2float(w[i]), x[i], acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

/* ======================================================== G14 SMALLGEMV ==
 * WHY THIS EXISTS (read before touching it)
 * ------------------------------------------
 * The two MoE stages that were 16x / 4x slower than their arithmetic are both
 * 256-ROW outputs:
 *     router            ffn_gate_inp   256 x 2048 F32     (2 MB of weights)
 *     shared expert gu  ffn_{gate,up}_shexp 256 x 2048 Q4_K (2 x 288 KB)
 * The W1 kernel shape is "one warp owns R rows, 8 warps per block", i.e. 64
 * rows per block.  For nrows = 256 that is FOUR blocks on a 56-SM P100 (7% of
 * the machine) and `f32_matvec_kernel` is not better: one warp per row with 8
 * warps per block is 32 blocks and 12.5% warp occupancy per SM.  Both kernels
 * are pure streaming reads, so at that occupancy they are latency bound and
 * take an order of magnitude longer than the bytes deserve.
 *
 * Two fixes, and NEITHER ONE TOUCHES A HOT LOOP:
 *
 *   1. F32 (router): `f32_matvec_sk_kernel` -- ONE BLOCK PER ROW, WPB warps
 *      splitting the reduction over WPB CONTIGUOUS float4 chunks, then a
 *      per-block reduction over the WPB partials.  nrows = 256 gives 256
 *      blocks wide, i.e. ~4.6 blocks and ~37 warps per SM.
 *      Determinism: the chunk of every warp is a compile-time function of
 *      (n4, WPB, warp) and the final reduction is a fixed binary tree over
 *      the warp ids in ascending order -- never an atomicAdd.  Same input ->
 *      same output bits, on every run, on every card.  The only thing that
 *      moves versus `f32_matvec_kernel` is the ASSOCIATION of the fp32 sum,
 *      which is exactly what the "variant vs original, vec_rel < 1e-5" item in
 *      the G14 self-check measures (g14_selftest.cu).
 *
 *   2. Q4_K / Q6_K (shared-expert gate/up, 256 x 2048): the tracked kernels
 *      already have an R = 1 instantiation, and the row arithmetic is
 *      IDENTICAL for every R (the block loop is outermost and each row's FMA
 *      chain is untouched by R), so dropping rows_per_warp 8 -> 1 for a
 *      256-row launch multiplies the block count by 8 (4 -> 32) and is
 *      BIT-IDENTICAL, not merely close.  The dispatch below therefore picks
 *      R = 1 from the SHAPE; the tracked `q4k_matvec_r<8,8>` /
 *      `q6k_matvec_r<8,8>` instantiations and their SASS are not touched
 *      (matvec_sass_guard.sh still sees 2766 / 5.402 and 3690 / 7.207).
 *
 * Escape hatch: ORNITH_SMALLGEMV=0 restores the pre-G14 behaviour exactly
 * (f32_matvec_kernel + the caller's rows_per_warp).  This change sits on the
 * DEFAULT correct path, so it must be reversible without a rebuild.
 */
static int smallgemv_on(void)
{
    static int state = -1;
    if (state < 0) {
        const char *e = getenv("ORNITH_SMALLGEMV");
        state = (e && e[0] == '0') ? 0 : 1;
    }
    return state;
}

/* Reported once at startup so a run's log says which shape it used. */
extern "C" int orn_smallgemv_on(void) { return smallgemv_on(); }
extern "C" int orn_smallgemv_rows(void) { return SMALLGEMV_MAXROWS; }

/* One block per row; WPB warps split the reduction; fixed tree at the end. */
template <int WPB>
__global__ __launch_bounds__(WPB * 32, 4)
void f32_matvec_sk_kernel(const float *__restrict__ W, const float *__restrict__ x,
                          float *__restrict__ y, int nrows, int ncols)
{
    __shared__ float red[WPB];

    const int row  = blockIdx.x;                 /* one block == one row       */
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    const float4 *w4 = reinterpret_cast<const float4 *>(W + (size_t)row * (size_t)ncols);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int n4 = ncols >> 2;

    /* CONTIGUOUS chunk per warp: a warp's LDG.128 stream stays coalesced, and
     * the split point is a compile-time function of (n4, WPB, warp). */
    const int per = (n4 + WPB - 1) / WPB;
    const int i0  = warp * per;
    int       i1  = i0 + per;
    if (i0 > n4) return;                         /* nothing to add (degenerate) */
    if (i1 > n4) i1 = n4;

    float acc = 0.f;
    for (int i = i0 + lane; i < i1; i += 32) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        /* Fixed binary tree over warp ids 0..WPB-1, ascending.  A tree, not a
         * serial loop, only because it is the same order on every run; an
         * atomicAdd over blocks would NOT be, which is why none is used. */
        float a = (lane < WPB) ? red[lane] : 0.f;
#pragma unroll
        for (int off = WPB / 2; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) y[row] = a;
    }
}

/* split-K F32 launch.  wpb <= 0 selects the default.  Returns -1 for a shape
 * the kernel cannot serve (caller falls back to f32_matvec_kernel). */
extern "C" int orn_matvec_f32_sk(const float *W, const float *x, float *y,
                                 int nrows, int ncols, int wpb)
{
    if (!W || !x || !y || nrows <= 0 || ncols <= 0) return -1;
    if ((ncols & 3) != 0) return -1;
    const int n4 = ncols >> 2;
    if (wpb <= 0) wpb = (n4 >= 8 * 32) ? 8 : ((n4 >= 4 * 32) ? 4 : 2);
    const dim3 grd(nrows);
    switch (wpb) {
        case 2:  f32_matvec_sk_kernel<2><<<grd, 2 * 32>>>(W, x, y, nrows, ncols); return 0;
        case 4:  f32_matvec_sk_kernel<4><<<grd, 4 * 32>>>(W, x, y, nrows, ncols); return 0;
        case 8:  f32_matvec_sk_kernel<8><<<grd, 8 * 32>>>(W, x, y, nrows, ncols); return 0;
        case 16: f32_matvec_sk_kernel<16><<<grd, 16 * 32>>>(W, x, y, nrows, ncols); return 0;
        default: return -1;
    }
}

/* ================================================================ launch ==
 * Both dispatchers return 0 when a kernel was launched and -1 when nothing was
 * launched.  A silent no-op is the worst possible outcome here (it leaves y
 * holding whatever was there before, i.e. zeros on a fresh buffer, and the
 * corruption travels the whole chain without an error), so EVERY unsupported
 * shape is a loud, non-zero return.
 *
 * rows_per_warp: R = 1, 2, 4, 8.  NB = 16 doubles the static shared stash, so
 * its row unroll stops at 4 (R = 8 would need 64 KB per block, over the 48 KB
 * static shared limit); a larger R is clamped to 4 rather than refused, the
 * result is identical either way.
 */

/* Map a requested rows-per-warp onto an instantiated unroll.  Rounding DOWN is
 * always correct (a warp then owns fewer rows than it could, the grid is sized
 * from the unroll that is actually used); R <= 0 is the only invalid request.
 * NB = 16 caps the unroll at 4 (see above). */
template <int NB>
static inline int unroll_for(int R)
{
    if (R <= 0) return -1;
    if (NB > 8) return (R >= 4) ? 4 : ((R >= 2) ? 2 : 1);
    return (R >= 8) ? 8 : ((R >= 4) ? 4 : ((R >= 2) ? 2 : 1));
}

/* R = 8 exists for NB <= 8 only: at NB = 16 the static scale stash would be
 * 8 warps * 8 rows * 16 blocks * 16 B = 64 KB per block, and sm_60 refuses more
 * than 48 KB of static shared memory (ptxas: "uses too much shared data
 * (0x10000 bytes, 0xc000 max)").  A plain `if (NB <= 8)` is not enough -- the
 * kernel is still odr-used and still instantiated -- so the instantiation itself
 * is selected by a template partial specialisation. */
template <int NB, bool OK = (NB <= 8)>
struct q4k_r8_launcher
{
    static inline int launch(const block_q4_K *, const float4 *, float *, int)
    {
        fprintf(stderr, "MATVEC_ERR|step=launch_q4k|R=8 is only instantiated for"
                        " NB <= 8 (NB=%d would need 64 KB of static shared)\n", NB);
        return -1;
    }
};

template <int NB>
struct q4k_r8_launcher<NB, true>
{
    static inline int launch(const block_q4_K *W, const float4 *x4, float *y, int nrows)
    {
        const dim3 blk(WARPS_PER_BLOCK * 32);
        q4k_matvec_r<8, NB><<<(nrows + 8 * WARPS_PER_BLOCK - 1) / (8 * WARPS_PER_BLOCK),
                              blk>>>(W, x4, y, nrows);
        return 0;
    }
};

template <int NB>
static inline int launch_q4k(const block_q4_K *W, const float4 *x4, float *y,
                             int nrows, int R)
{
    const dim3 blk(WARPS_PER_BLOCK * 32);
    const int rr = unroll_for<NB>(R);
    switch (rr) {
        case 1: q4k_matvec_r<1, NB><<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, blk>>>(W, x4, y, nrows); break;
        case 2: q4k_matvec_r<2, NB><<<(nrows + 2 * WARPS_PER_BLOCK - 1) / (2 * WARPS_PER_BLOCK), blk>>>(W, x4, y, nrows); break;
        case 4: q4k_matvec_r<4, NB><<<(nrows + 4 * WARPS_PER_BLOCK - 1) / (4 * WARPS_PER_BLOCK), blk>>>(W, x4, y, nrows); break;
        case 8: return q4k_r8_launcher<NB>::launch(W, x4, y, nrows);
        default:
            /* never silent: an uninstantiated (NB, R) pair must not look like a
             * successful launch that wrote nothing */
            fprintf(stderr, "MATVEC_ERR|step=launch_q4k|NB=%d rows_per_warp=%d"
                            " -> unroll %d not instantiated -- no kernel launched\n",
                    NB, R, rr);
            return -1;
    }
    return 0;
}

template <int NB>
static inline int launch_q6k(const block_q6_K *W, const float *x, float *y,
                             int nrows, int R)
{
    const dim3 blk(WARPS_PER_BLOCK * 32);
    const int rr = unroll_for<NB>(R);
    switch (rr) {
        case 1: q6k_matvec_r<1, NB><<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, blk>>>(W, x, y, nrows); break;
        case 2: q6k_matvec_r<2, NB><<<(nrows + 2 * WARPS_PER_BLOCK - 1) / (2 * WARPS_PER_BLOCK), blk>>>(W, x, y, nrows); break;
        case 4: q6k_matvec_r<4, NB><<<(nrows + 4 * WARPS_PER_BLOCK - 1) / (4 * WARPS_PER_BLOCK), blk>>>(W, x, y, nrows); break;
        case 8: q6k_matvec_r<8, NB><<<(nrows + 8 * WARPS_PER_BLOCK - 1) / (8 * WARPS_PER_BLOCK), blk>>>(W, x, y, nrows); break;
        default:
            fprintf(stderr, "MATVEC_ERR|step=launch_q6k|NB=%d rows_per_warp=%d"
                            " -> unroll %d not instantiated -- no kernel launched\n",
                    NB, R, rr);
            return -1;
    }
    return 0;
}

extern "C" int orn_matvec_q4k(const void *W, const float *x, float *y,
                              int nrows, int ncols, int rows_per_warp)
{
    if (!W || !x || !y || nrows <= 0 || ncols <= 0) {
        fprintf(stderr, "MATVEC_ERR|step=matvec_q4k|null or empty shape W=%p x=%p y=%p"
                        " nrows=%d ncols=%d -- y NOT written\n",
                W, (const void *)x, (void *)y, nrows, ncols);
        return -1;
    }
    if (ncols % QK_K != 0) {
        fprintf(stderr, "MATVEC_ERR|step=matvec_q4k|ncols=%d %% 256 != 0 -- y NOT written\n",
                ncols);
        return -1;
    }
    const block_q4_K *Wk = reinterpret_cast<const block_q4_K *>(W);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int nb = ncols / QK_K;
    /* G14: for a small-row launch the W1 shape (8 warps x R rows = 8R rows per
     * block) leaves most of the machine empty -- 256 rows at R = 8 is 4 blocks
     * on 56 SMs.  Dropping to R = 1 multiplies the block count by 8 and is
     * BIT-IDENTICAL: the block loop is outermost and each row's FMA chain, its
     * epilogue tree and its lane map are all independent of R, so the row
     * arithmetic is literally the same instruction sequence.  Only the grid and
     * the per-warp row count change.  (See G14 above; ORNITH_SMALLGEMV=0 opts
     * out and restores the caller's rows_per_warp.) */
    int rpw = rows_per_warp;
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS && rpw > 1) rpw = 1;
    /* Instantiated NB set: 1, 2, 4, 8, 16.  NB = 16 is the 4096-wide case
     * (ssm_out / attn_output / nextn.eh_proj); it used to fall through this
     * switch silently, i.e. y was left at 0. */
    switch (nb) {
        case 1:  return launch_q4k<1>(Wk, x4, y, nrows, rpw);
        case 2:  return launch_q4k<2>(Wk, x4, y, nrows, rpw);
        case 4:  return launch_q4k<4>(Wk, x4, y, nrows, rpw);
        case 8:  return launch_q4k<8>(Wk, x4, y, nrows, rpw);
        case 16: return launch_q4k<16>(Wk, x4, y, nrows, rpw);
        default:
            fprintf(stderr, "MATVEC_ERR|step=matvec_q4k|nb=%d (ncols=%d) has no"
                            " instantiation; supported nb = 1,2,4,8,16 -- y NOT written\n",
                    nb, ncols);
            return -1;
    }
}

extern "C" int orn_matvec_q6k(const void *W, const float *x, float *y,
                              int nrows, int ncols, int rows_per_warp)
{
    if (!W || !x || !y || nrows <= 0 || ncols <= 0) {
        fprintf(stderr, "MATVEC_ERR|step=matvec_q6k|null or empty shape W=%p x=%p y=%p"
                        " nrows=%d ncols=%d -- y NOT written\n",
                W, (const void *)x, (void *)y, nrows, ncols);
        return -1;
    }
    if (ncols % QK_K != 0) {
        fprintf(stderr, "MATVEC_ERR|step=matvec_q6k|ncols=%d %% 256 != 0 -- y NOT written\n",
                ncols);
        return -1;
    }
    const block_q6_K *Wk = reinterpret_cast<const block_q6_K *>(W);
    const int nb = ncols / QK_K;
    /* G14: same shape rule as orn_matvec_q4k -- see the note there.  R does not
     * enter the row arithmetic, so this is bit-identical by construction. */
    int rpw = rows_per_warp;
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS && rpw > 1) rpw = 1;
    switch (nb) {
        case 1: case 2: case 4: case 8: break;   /* instantiated below */
        default:
            fprintf(stderr, "MATVEC_ERR|step=matvec_q6k|nb=%d (ncols=%d) has no"
                            " instantiation; supported nb = 1,2,4,8 -- y NOT written\n",
                    nb, ncols);
            return -1;
    }
    switch (nb) {
        case 1: return launch_q6k<1>(Wk, x, y, nrows, rpw);
        case 2: return launch_q6k<2>(Wk, x, y, nrows, rpw);
        case 4: return launch_q6k<4>(Wk, x, y, nrows, rpw);
        default: return launch_q6k<8>(Wk, x, y, nrows, rpw);
    }
}

extern "C" void orn_matvec_f32(const float *W, const float *x, float *y,
                               int nrows, int ncols)
{
    /* G14: a small-row F32 GEMV (the 256 x 2048 router) is latency bound at one
     * warp per row, so it is served by the one-block-per-row split-K kernel.
     * Anything bigger (or a non-float4 width, or ORNITH_SMALLGEMV=0) keeps the
     * pre-G14 shape.  Both kernels write y[nrows] and neither is a no-op. */
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS && (ncols & 3) == 0) {
        if (orn_matvec_f32_sk(W, x, y, nrows, ncols, 0) == 0) return;
    }
    f32_matvec_kernel<<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
                        WARPS_PER_BLOCK * 32>>>(W, x, y, nrows, ncols);
}

/* The pre-G14 launching of the pre-G14 kernel, kept addressable so the G14
 * self-check can compare "new variant" against "original kernel" on the same
 * weights and the same x without an environment variable deciding which one it
 * accidentally measured. */
extern "C" void orn_matvec_f32_orig(const float *W, const float *x, float *y,
                                    int nrows, int ncols)
{
    f32_matvec_kernel<<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
                        WARPS_PER_BLOCK * 32>>>(W, x, y, nrows, ncols);
}

extern "C" void orn_matvec_f16(const void *W, const float *x, float *y,
                               int nrows, int ncols)
{
    f16_matvec_kernel<<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
                        WARPS_PER_BLOCK * 32>>>(reinterpret_cast<const __half *>(W),
                                               x, y, nrows, ncols);
}
template <int R, int NB>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void q4k_matvec_ind_kernel(
                  const void *__restrict__ base, size_t slab_bytes,
                  const int *__restrict__ d_lo, const int *__restrict__ d_cnt,
                  int nslab,
                  int x_stride,          /* floats per slot in x; 0 = shared */
                  const float4     *__restrict__ x4,
                  float            *__restrict__ y,
                  int               nrows)
{
    /* ---- _ind: the slab address comes from the DEVICE table -------------
     * ONE change vs the tracked kernel: W is base + slot*slab_bytes, with the
     * slot read from d_lo[] (written by the dispatch kernel).  Everything below
     * -- prologue, main loop, epilogue -- is the tracked kernel's text, and the
     * output is indexed by slot so one launch can serve several experts. */
    const int slot = blockIdx.y;
    if (slot >= nslab || slot >= d_cnt[0]) return;
    /* THE SECOND ADDRESSING EDIT: each slot has its OWN x.  gate/up share one
     * input (x_stride = 0); the DOWN projection consumes that slot's own swiglu
     * vector, so x advances by x_stride floats per slot.  Without this every
     * slot projected slot 0's x -- each kernel bit-exact on its own, the
     * assembled chain wrong, and no single-slot comparison can see it. */
    const float4 *__restrict__ xr = x4 + (size_t)slot * (size_t)(x_stride >> 2);
    const block_q4_K *__restrict__ W =
        (const block_q4_K *)((const char *)base + (size_t)d_lo[slot] * slab_bytes);
    const size_t ybase = (size_t)slot * (size_t)nrows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WARPS_PER_BLOCK][R][NB][4];

    const float S1S = 0.0625f;   /* hi nibbles carry 16*q */

    /* ----- per-lane 6-bit decode geometry (loop invariant) ------------------ */
    /* Four lanes decode one 256-weight block (lane & 3 picks one of the four
     * float4 scale slots of that block), so one 32-lane warp covers 8 blocks per
     * pass and the pass count is a compile-time (NB + 7) / 8.
     *
     * NB IS A HARD BOUND, NOT 8.  Until G1-FIX the block index was the literal
     * `lane >> 2`, i.e. always 0..7, so the prologue decoded each row as if it
     * had 8 blocks: with NB < 8 that read past the end of the row -- and past
     * the end of the last slab, hence "illegal memory access" on
     * blk.5.ffn_down_exps, ncols = 512, NB = 2 -- and stored past the third
     * dimension of stab.  The guard below is the fix: a lane whose block index
     * falls outside NB neither loads nor stores.
     *
     * For NB = 8 (the W1 shape) and NB = 16 (an exact multiple of 8) the guard
     * folds away at compile time, so the R=8 NB=8 kernel still measures the
     * tracked 2766 instructions / k_total = 5.402. */
    constexpr int PRO_PASSES = (NB + 7) / 8;   /* 1 for NB <= 8, 2 for NB=16 */
    const int gp = (lane & 3) * 2;         /* group pair 0,2,4,6       */
    /* PRMT selector, source bytes {A(=scales[0..3]) : C(=scales[8..11])}:
     *   byte0 <- element gp   -> A[gp] for gp<4, C[gp-4] for gp>=4
     *   byte1 <- element gp+1 -> likewise
     * so the packed 6-bit words A[0..3] and C[0..3] are indexed by the same
     * nibble value gp / gp+1, in one PRMT. bytes 2,3 are zeroed (nibble 4). */
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    /* min side: for gp<4 the low nibble of B[j], for gp>=4 the high nibble of C */
    const int msh = (gp < 4) ? 0 : 4;
    /* The two high bits of the 6-bit field come from a DIFFERENT place in the
     * two cases and do NOT land in the same bit positions:
     *   j<4 : sc = A[j] & 63 -> bits 4,5 stay    (mask 0x30, >>0)
     *   j>=4: sc = (C[k]&0x0F)|((A[k]&0xC0)>>2) -> bits 6,7 move to 4,5
     * Both cases read that byte from A (aw) / B (bw). */
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    /* rows this warp owns (clamped: out-of-range rows read the last valid row
     * and are simply not stored -- no OOB access, no special case in the loop) */
    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * NB;
        acc[r] = 0.f;
    }

    /* ---------- prologue: branchless 6-bit scale decode -> shared -----------
     * `b` is the block index INSIDE this row and is bounded by NB (see the
     * geometry note above).  The `(NB % 8) == 0` term is a compile-time true for
     * NB = 8 / NB = 16, so those two kernels keep an unconditional prologue with
     * no extra instruction. */
#pragma unroll
    for (int pp = 0; pp < PRO_PASSES; ++pp) {
        const int b = (lane >> 2) + pp * 8;        /* block index 0 .. NB-1 */
        if ((NB % 8) == 0 || b < NB) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * S1S;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);  /* scale low nibbles */
                const uint32_t smw = __byte_perm(B, C, sel);  /* min low nibbles   */
                const uint32_t aw  = __byte_perm(A, A, sel);  /* A[j] top bits     */
                const uint32_t bw  = __byte_perm(B, B, sel);  /* B[j] top bits     */

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d  * (float)( sb        & 0xFFu);
                const float s1 = dh * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
    }
    __syncwarp();

    /* ------------------------------ main loop ------------------------------- */
    const int gp8 = lane >> 3;    /* group pair index for the shared float4      */
    const int e   = lane & 7;     /* element chunk inside a 32-float group       */
    const float4 *xp = xr + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < NB; ++b2) {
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

            const float aq0 = nibf<0>(lo) * xa.x + nibf<1>(lo) * xa.y
                            + nibf<2>(lo) * xa.z + nibf<3>(lo) * xa.w;
            const float aq1 = nibf<0>(hi) * xb.x + nibf<1>(hi) * xb.y
                            + nibf<2>(hi) * xb.z + nibf<3>(hi) * xb.w;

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
        if (lane == 0 && rowbase + r < nrows) y[ybase + rowbase + r] = a;
    }
}


template <int R, int NB>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void q6k_matvec_ind_kernel(
                  const void *__restrict__ base, size_t slab_bytes,
                  const int *__restrict__ d_lo, const int *__restrict__ d_cnt,
                  int nslab,
                  int x_stride,          /* floats per slot in x; 0 = shared */
                  const float      *__restrict__ x,
                  float            *__restrict__ y,
                  int               nrows)
{
    /* ---- _ind: the slab address comes from the DEVICE table -------------
     * ONE change vs the tracked kernel: W is base + slot*slab_bytes, with the
     * slot read from d_lo[] (written by the dispatch kernel).  Everything below
     * -- prologue, main loop, epilogue -- is the tracked kernel's text, and the
     * output is indexed by slot so one launch can serve several experts. */
    const int slot = blockIdx.y;
    if (slot >= nslab || slot >= d_cnt[0]) return;
    /* see the Q4_K note: a slot's x advances by x_stride floats */
    const float *__restrict__ xr = x + (size_t)slot * (size_t)x_stride;
    const block_q6_K *__restrict__ W =
        (const block_q6_K *)((const char *)base + (size_t)d_lo[slot] * slab_bytes);
    const size_t ybase = (size_t)slot * (size_t)nrows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    /* --------------------- lane geometry (loop invariant) ------------------ */
    const int nh  = lane >> 4;          /* half 0 / 1                            */
    const int pq  = (lane >> 3) & 1;    /* quarter pair: 0 -> {0,2}, 1 -> {1,3}  */
    const int c   = lane & 7;           /* l' chunk: l = 4c .. 4c+3              */
    const int is  = c >> 2;             /* 16-value scale run of that chunk      */

    /* o_qh is the offset INSIDE qh[]; the qh array itself starts at byte 128 of
     * the block (ql[128] comes first).  Dropping that +128 makes the kernel read
     * the 2-bit fields out of the ql region: dequant_q6k stays bit-exact (it is
     * a different kernel) while matvec_q6k goes wildly wrong -- exactly how the
     * first G9 drop failed (vec_rel 1.65, g4 red).  Keep the offset in one
     * place, with the 128 spelled out. */
    const int o_ql = nh * 64 + pq * 32 + 4 * c;    /* 4 ql bytes              */
    const int o_qh = QK_K / 2 + nh * 32 + 4 * c;   /* 4 qh bytes == 128 + ... */
    const int shA  = 4 - 2 * pq;                   /* field 2p   -> bits 4,5  */
    const int shB  = 2 * pq;                       /* field 2p+4 -> bits 4,5  */

    /* x side: four consecutive floats per quarter, both 16-byte aligned.
     * Element index inside the block is 128*nh + 32*q + l (q = pq or pq+2),
     * so in float4 units the two quarter bases are 32*nh + 8*pq + c and +16. */
    const float4 *xp4 = reinterpret_cast<const float4 *>(xr) + 32 * nh + 8 * pq + c;

    /* shared scale stash, slot map 2*(q&1)+(q>>1) = (0,2,1,3) */
    const int warm = (lane >> 1) & 3;                       /* prologue lane -> q */
    const int slidx = (lane >> 3) * 8 + (lane & 1) * 4 + (((warm & 1) << 1) | (warm >> 1));
    const int sbase = nh * 8 + is * 4 + 2 * pq;             /* this lane's float2 */

    __shared__ __align__(16) float stab[WARPS_PER_BLOCK][R][NB][16];

    const int      rowstride = NB * (int)sizeof(block_q6_K);
    const uint8_t *Wb = reinterpret_cast<const uint8_t *>(W);

    /* prologue: fuse d with the 16 int8 scales of every (row, block).
     * pub[] is the LANE-UNIFORM block base of each row, so `d` (offset 208) and
     * the scale byte (offset 192 + lane, the lane part hoisted into kqc once)
     * are both pure immediate offsets off one register pair per row.  Writing
     * `base[r] + o + lane` instead rebuilds a 64-bit address per (row, block):
     * measured +128 XMAD / 3700 instructions. */
    const uint8_t *pqr[R], *phr[R];
    {
        const uint8_t *pub[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            pub[r] = Wb + (size_t)min(rowbase + r, nrows - 1) * rowstride;
        const int kqc = 192 + lane;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *qb = pub[r] + kqc;
#pragma unroll
            for (int bb = 0; bb < NB; ++bb) {
                const int o = bb * (int)sizeof(block_q6_K);
                const float d = __half2float(*reinterpret_cast<const __half *>(pub[r] + o + 208));
                if (lane < 16)
                    stab[warp][r][bb][slidx] = d * (float)(int)((const int8_t *)qb)[o];
            }
        }

        /* reuse pub[]'s registers for the main-loop pointers (it is dead here) */
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *base = pub[r];
            pqr[r] = base + o_ql;
            phr[r] = base + o_qh;
        }
    }
    __syncwarp();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        /* ---- x side: loaded ONCE per block, reused by all R rows --------- */
        const float4 xa = xp4[0];
        const float4 xb = xp4[16];
        const int    bo = bb * (int)sizeof(block_q6_K);
        xp4 += 64;

        /* -32 * sum(x) of each quarter: the zero point of the 6-bit code,
         * paid once per (block, quarter) instead of once per weight. */
        const float Ka = -32.f * ((xa.x + xa.y) + (xa.z + xa.w));
        const float Kb = -32.f * ((xb.x + xb.y) + (xb.z + xb.w));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            /* 8 weights = one quarter pair, 4 ql + 4 qh bytes */
            const uint32_t qlw = ld4u16(pqr[r] + bo);
            const uint32_t qhw = ld4u16(phr[r] + bo);

            const uint32_t cA = (qlw & 0x0F0F0F0Fu) | ((qhw << shA) & 0x30303030u);
            const uint32_t cB = ((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> shB) & 0x30303030u);

            const float2 s2 = *reinterpret_cast<const float2 *>(&stab[warp][r][bb][sbase]);

            /* one FFMA per weight: the -32 zero point is the chain's addend */
            float ta = fmaf(u8f<0>(cA), xa.x, Ka);
            ta = fmaf(u8f<1>(cA), xa.y, ta);
            ta = fmaf(u8f<2>(cA), xa.z, ta);
            ta = fmaf(u8f<3>(cA), xa.w, ta);

            float tb = fmaf(u8f<0>(cB), xb.x, Kb);
            tb = fmaf(u8f<1>(cB), xb.y, tb);
            tb = fmaf(u8f<2>(cB), xb.z, tb);
            tb = fmaf(u8f<3>(cB), xb.w, tb);

            acc[r] = fmaf(s2.x, ta, acc[r]);
            acc[r] = fmaf(s2.y, tb, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[ybase + rowbase + r] = a;
    }
}


/* ============================================================ _ind launch ===
 * G8/G13: the same GEMV, addressed from a DEVICE table so the host never has to
 * learn which experts were routed (that readback is one pipeline drain per
 * layer).  grid.y indexes the slot; unused slots exit immediately, so the grid
 * is provisioned for the WORST case (all k experts on one card).
 *
 * The row bodies above are the tracked kernels' text with exactly three
 * differences (signature, the W derivation, the y offset); the inner loop is
 * untouched, which is what keeps instr = 2766 / k_total = 5.402 (Q4_K) and
 * 7.207 (Q6_K) intact -- see engine/cuda/matvec_sass_guard.sh.
 */
template <int NB>
static inline int launch_q4k_ind(const void *base, size_t slab_bytes,
                                 const int *d_lo, const int *d_cnt, int nslab,
                                 int x_stride, const float *x, float *y,
                                 int nrows, int R)
{
    const dim3 blk(WARPS_PER_BLOCK * 32);
    /* rows per block must follow the unroll that is actually selected: with
     * rpw = 8 this is 64 (the shape W1 was tuned for), but rpw = 4/2/1 would
     * silently compute only a FRACTION of the rows -- a silent-wrong landmine,
     * fixed here by deriving the grid per case like the tracked launchers do. */
    const int rr_ = unroll_for<NB>(R);
    const dim3 grd((nrows + rr_ * WARPS_PER_BLOCK - 1) / (rr_ * WARPS_PER_BLOCK), nslab);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    switch (unroll_for<NB>(R)) {
        case 1: q4k_matvec_ind_kernel<1, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x4, y, nrows); return 0;
        case 2: q4k_matvec_ind_kernel<2, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x4, y, nrows); return 0;
        case 4: q4k_matvec_ind_kernel<4, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x4, y, nrows); return 0;
        case 8: q4k_matvec_ind_kernel<8, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x4, y, nrows); return 0;
        default:
            fprintf(stderr, "MATVEC_ERR|step=launch_q4k_ind|NB=%d rows_per_warp=%d"
                            " -> unroll not instantiated -- no kernel launched\n", NB, R);
            return -1;
    }
}

template <int NB>
static inline int launch_q6k_ind(const void *base, size_t slab_bytes,
                                 const int *d_lo, const int *d_cnt, int nslab,
                                 int x_stride, const float *x, float *y,
                                 int nrows, int R)
{
    const dim3 blk(WARPS_PER_BLOCK * 32);
    /* rows per block must follow the unroll that is actually selected: with
     * rpw = 8 this is 64 (the shape W1 was tuned for), but rpw = 4/2/1 would
     * silently compute only a FRACTION of the rows -- a silent-wrong landmine,
     * fixed here by deriving the grid per case like the tracked launchers do. */
    const int rr_ = unroll_for<NB>(R);
    const dim3 grd((nrows + rr_ * WARPS_PER_BLOCK - 1) / (rr_ * WARPS_PER_BLOCK), nslab);
    switch (unroll_for<NB>(R)) {
        case 1: q6k_matvec_ind_kernel<1, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows); return 0;
        case 2: q6k_matvec_ind_kernel<2, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows); return 0;
        case 4: q6k_matvec_ind_kernel<4, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows); return 0;
        case 8: q6k_matvec_ind_kernel<8, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows); return 0;
        default:
            fprintf(stderr, "MATVEC_ERR|step=launch_q6k_ind|NB=%d rows_per_warp=%d"
                            " -> unroll not instantiated -- no kernel launched\n", NB, R);
            return -1;
    }
}

extern "C" int orn_matvec_q4k_ind(const void *base, size_t slab_bytes,
                                  const int *d_lo, const int *d_cnt, int nslab,
                                  int x_stride, const float *x, float *y, int nrows,
                                  int ncols, int rows_per_warp)
{
    if (!base || !x || !y || !d_lo || !d_cnt) {
        fprintf(stderr, "MATVEC_ERR|step=q4k_ind|null argument -- y NOT written\n");
        return -1;
    }
    if (nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0 || nslab <= 0 || slab_bytes == 0) {
        fprintf(stderr, "MATVEC_ERR|step=q4k_ind|bad shape nrows=%d ncols=%d nslab=%d"
                        " slab=%zu -- y NOT written\n", nrows, ncols, nslab, slab_bytes);
        return -1;
    }
    switch (ncols / QK_K) {
        case 1: return launch_q4k_ind<1>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        case 2: return launch_q4k_ind<2>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        case 4: return launch_q4k_ind<4>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        case 8: return launch_q4k_ind<8>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        default:
            fprintf(stderr, "MATVEC_ERR|step=q4k_ind|nb=%d has no instantiation"
                            " (1,2,4,8) -- y NOT written\n", ncols / QK_K);
            return -1;
    }
}

extern "C" int orn_matvec_q6k_ind(const void *base, size_t slab_bytes,
                                  const int *d_lo, const int *d_cnt, int nslab,
                                  int x_stride, const float *x, float *y, int nrows,
                                  int ncols, int rows_per_warp)
{
    if (!base || !x || !y || !d_lo || !d_cnt) {
        fprintf(stderr, "MATVEC_ERR|step=q6k_ind|null argument -- y NOT written\n");
        return -1;
    }
    if (nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0 || nslab <= 0 || slab_bytes == 0) {
        fprintf(stderr, "MATVEC_ERR|step=q6k_ind|bad shape nrows=%d ncols=%d nslab=%d"
                        " slab=%zu -- y NOT written\n", nrows, ncols, nslab, slab_bytes);
        return -1;
    }
    switch (ncols / QK_K) {
        case 1: return launch_q6k_ind<1>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        case 2: return launch_q6k_ind<2>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        case 4: return launch_q6k_ind<4>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        /* G22: NB = 8 was never instantiated, so a 4096-wide Q6_K tensor (the
         * S4 shape) could not use the slab path at all -- it returned
         * MATVEC_ERR and wrote no y.  The static footprint is
         * WPB*R*NB*64 = 8*8*8*64 = 32 KB at the production geometry, the same
         * one q4k_ind already runs at NB = 8, so this is an instantiation that
         * was simply missing, not a new shape. */
        case 8: return launch_q6k_ind<8>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows, rows_per_warp);
        default:
            fprintf(stderr, "MATVEC_ERR|step=q6k_ind|nb=%d has no instantiation"
                            " (1,2,4,8) -- y NOT written\n", ncols / QK_K);
            return -1;
    }
}



/* ============================================================ G22: WPB axis ==
 * G21 closed the R axis and found that the shapes that matter are NOT served at
 * the production WPB = 8.  WPB is a compile-time constant in this file, so
 * "wpb = 2" is not a knob, it is a kernel -- these are those kernels.
 *
 * WHY A COPY AND NOT A TEMPLATE PARAMETER ON THE TRACKED KERNEL
 *   `q4k_matvec_r` / `q6k_matvec_r` are SASS-gated (q4k r<8,8> = 2766 instr /
 *   k_total 5.402, q6k r<8,8> = 3690 / 7.207, engine/cuda/matvec_sass_guard.sh).
 *   Turning WARPS_PER_BLOCK into a template parameter would recompile them and
 *   could perturb the emitted code even at the same value.  Instead the two
 *   kernels below are the tracked kernel's text with ONE token changed --
 *   `WARPS_PER_BLOCK` -> `WPB` -- generated by tmp/g22/add_instances.py, which
 *   asserts the substitution count.  The tracked kernels are untouched, so the
 *   guard numbers cannot move; the new family is a different mangled name.
 *
 * GEOMETRY / STATIC SHARED MEMORY
 *   smem(WPB, R, NB) = WPB * R * NB * 64 B.  The instantiated set is
 *       WPB in {1,2,4}  x  R in {1,2,4,8,16}  x  NB in {4,8}
 *   whose largest block is 4*16*8*64 = 32 KB, i.e. inside sm_60's 48 KB static
 *   limit.  WPB = 8 at R = 16 (64 KB) is deliberately absent -- that is exactly
 *   the row the scan bench prints as `SKIP|smem>48KB`.
 *
 * WHAT THE SCAN SAYS (bin/g20-scan, P100, 56 SM, 81 variants, all bitexact=1)
 *   shape                 prod r8w8   best          geometry
 *   S1 q4k  512x2048  =      49.18   118.06 (+140%)  r=2 wpb=2
 *   S2 q4k 4096x2048  =     203.06   284.20 ( +40%)  r=4 wpb=4
 *   S3 q6k 1024x512   =      58.95    94.92 ( +61%)  r=4 wpb=1
 *   S4 q6k 4096x2048  =     141.65   210.84 ( +49%)  r=8 wpb=2
 *   S5 f32  256x2048  =     315.68   370.85 ( +17%)  r=1 wpb=1
 *   R = 16 is instantiated here so the gap G21 reported is closed, but it is
 *   dominated at EVERY shape (S1 24-29, S2 200-225, S3 34-39, S4 157-194 GB/s):
 *   regs more than double (177-248 vs 87-128), occupancy collapses to 8-11 warps
 *   and the extra in-flight bytes do not pay for it.  Do not wire it.
 */

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void q4k_matvec_rw(const block_q4_K *__restrict__ W,
                  const float4     *__restrict__ x4,
                  float            *__restrict__ y,
                  int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WPB][R][NB][4];

    const float S1S = 0.0625f;   /* hi nibbles carry 16*q */

    /* ----- per-lane 6-bit decode geometry (loop invariant) ------------------ */
    /* Four lanes decode one 256-weight block (lane & 3 picks one of the four
     * float4 scale slots of that block), so one 32-lane warp covers 8 blocks per
     * pass and the pass count is a compile-time (NB + 7) / 8.
     *
     * NB IS A HARD BOUND, NOT 8.  Until G1-FIX the block index was the literal
     * `lane >> 2`, i.e. always 0..7, so the prologue decoded each row as if it
     * had 8 blocks: with NB < 8 that read past the end of the row -- and past
     * the end of the last slab, hence "illegal memory access" on
     * blk.5.ffn_down_exps, ncols = 512, NB = 2 -- and stored past the third
     * dimension of stab.  The guard below is the fix: a lane whose block index
     * falls outside NB neither loads nor stores.
     *
     * For NB = 8 (the W1 shape) and NB = 16 (an exact multiple of 8) the guard
     * folds away at compile time, so the R=8 NB=8 kernel still measures the
     * tracked 2766 instructions / k_total = 5.402. */
    constexpr int PRO_PASSES = (NB + 7) / 8;   /* 1 for NB <= 8, 2 for NB=16 */
    const int gp = (lane & 3) * 2;         /* group pair 0,2,4,6       */
    /* PRMT selector, source bytes {A(=scales[0..3]) : C(=scales[8..11])}:
     *   byte0 <- element gp   -> A[gp] for gp<4, C[gp-4] for gp>=4
     *   byte1 <- element gp+1 -> likewise
     * so the packed 6-bit words A[0..3] and C[0..3] are indexed by the same
     * nibble value gp / gp+1, in one PRMT. bytes 2,3 are zeroed (nibble 4). */
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    /* min side: for gp<4 the low nibble of B[j], for gp>=4 the high nibble of C */
    const int msh = (gp < 4) ? 0 : 4;
    /* The two high bits of the 6-bit field come from a DIFFERENT place in the
     * two cases and do NOT land in the same bit positions:
     *   j<4 : sc = A[j] & 63 -> bits 4,5 stay    (mask 0x30, >>0)
     *   j>=4: sc = (C[k]&0x0F)|((A[k]&0xC0)>>2) -> bits 6,7 move to 4,5
     * Both cases read that byte from A (aw) / B (bw). */
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    /* rows this warp owns (clamped: out-of-range rows read the last valid row
     * and are simply not stored -- no OOB access, no special case in the loop) */
    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * NB;
        acc[r] = 0.f;
    }

    /* ---------- prologue: branchless 6-bit scale decode -> shared -----------
     * `b` is the block index INSIDE this row and is bounded by NB (see the
     * geometry note above).  The `(NB % 8) == 0` term is a compile-time true for
     * NB = 8 / NB = 16, so those two kernels keep an unconditional prologue with
     * no extra instruction. */
#pragma unroll
    for (int pp = 0; pp < PRO_PASSES; ++pp) {
        const int b = (lane >> 2) + pp * 8;        /* block index 0 .. NB-1 */
        if ((NB % 8) == 0 || b < NB) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * S1S;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);  /* scale low nibbles */
                const uint32_t smw = __byte_perm(B, C, sel);  /* min low nibbles   */
                const uint32_t aw  = __byte_perm(A, A, sel);  /* A[j] top bits     */
                const uint32_t bw  = __byte_perm(B, B, sel);  /* B[j] top bits     */

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d  * (float)( sb        & 0xFFu);
                const float s1 = dh * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
    }
    __syncwarp();

    /* ------------------------------ main loop ------------------------------- */
    const int gp8 = lane >> 3;    /* group pair index for the shared float4      */
    const int e   = lane & 7;     /* element chunk inside a 32-float group       */
    const float4 *xp = x4 + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < NB; ++b2) {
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

            const float aq0 = nibf<0>(lo) * xa.x + nibf<1>(lo) * xa.y
                            + nibf<2>(lo) * xa.z + nibf<3>(lo) * xa.w;
            const float aq1 = nibf<0>(hi) * xb.x + nibf<1>(hi) * xb.y
                            + nibf<2>(hi) * xb.z + nibf<3>(hi) * xb.w;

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

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void q6k_matvec_rw(const block_q6_K *__restrict__ W,
                  const float      *__restrict__ x,
                  float            *__restrict__ y,
                  int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    /* --------------------- lane geometry (loop invariant) ------------------ */
    const int nh  = lane >> 4;          /* half 0 / 1                            */
    const int pq  = (lane >> 3) & 1;    /* quarter pair: 0 -> {0,2}, 1 -> {1,3}  */
    const int c   = lane & 7;           /* l' chunk: l = 4c .. 4c+3              */
    const int is  = c >> 2;             /* 16-value scale run of that chunk      */

    /* o_qh is the offset INSIDE qh[]; the qh array itself starts at byte 128 of
     * the block (ql[128] comes first).  Dropping that +128 makes the kernel read
     * the 2-bit fields out of the ql region: dequant_q6k stays bit-exact (it is
     * a different kernel) while matvec_q6k goes wildly wrong -- exactly how the
     * first G9 drop failed (vec_rel 1.65, g4 red).  Keep the offset in one
     * place, with the 128 spelled out. */
    const int o_ql = nh * 64 + pq * 32 + 4 * c;    /* 4 ql bytes              */
    const int o_qh = QK_K / 2 + nh * 32 + 4 * c;   /* 4 qh bytes == 128 + ... */
    const int shA  = 4 - 2 * pq;                   /* field 2p   -> bits 4,5  */
    const int shB  = 2 * pq;                       /* field 2p+4 -> bits 4,5  */

    /* x side: four consecutive floats per quarter, both 16-byte aligned.
     * Element index inside the block is 128*nh + 32*q + l (q = pq or pq+2),
     * so in float4 units the two quarter bases are 32*nh + 8*pq + c and +16. */
    const float4 *xp4 = reinterpret_cast<const float4 *>(x) + 32 * nh + 8 * pq + c;

    /* shared scale stash, slot map 2*(q&1)+(q>>1) = (0,2,1,3) */
    const int warm = (lane >> 1) & 3;                       /* prologue lane -> q */
    const int slidx = (lane >> 3) * 8 + (lane & 1) * 4 + (((warm & 1) << 1) | (warm >> 1));
    const int sbase = nh * 8 + is * 4 + 2 * pq;             /* this lane's float2 */

    __shared__ __align__(16) float stab[WPB][R][NB][16];

    const int      rowstride = NB * (int)sizeof(block_q6_K);
    const uint8_t *Wb = reinterpret_cast<const uint8_t *>(W);

    /* prologue: fuse d with the 16 int8 scales of every (row, block).
     * pub[] is the LANE-UNIFORM block base of each row, so `d` (offset 208) and
     * the scale byte (offset 192 + lane, the lane part hoisted into kqc once)
     * are both pure immediate offsets off one register pair per row.  Writing
     * `base[r] + o + lane` instead rebuilds a 64-bit address per (row, block):
     * measured +128 XMAD / 3700 instructions. */
    const uint8_t *pqr[R], *phr[R];
    {
        const uint8_t *pub[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            pub[r] = Wb + (size_t)min(rowbase + r, nrows - 1) * rowstride;
        const int kqc = 192 + lane;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *qb = pub[r] + kqc;
#pragma unroll
            for (int bb = 0; bb < NB; ++bb) {
                const int o = bb * (int)sizeof(block_q6_K);
                const float d = __half2float(*reinterpret_cast<const __half *>(pub[r] + o + 208));
                if (lane < 16)
                    stab[warp][r][bb][slidx] = d * (float)(int)((const int8_t *)qb)[o];
            }
        }

        /* reuse pub[]'s registers for the main-loop pointers (it is dead here) */
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *base = pub[r];
            pqr[r] = base + o_ql;
            phr[r] = base + o_qh;
        }
    }
    __syncwarp();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        /* ---- x side: loaded ONCE per block, reused by all R rows --------- */
        const float4 xa = xp4[0];
        const float4 xb = xp4[16];
        const int    bo = bb * (int)sizeof(block_q6_K);
        xp4 += 64;

        /* -32 * sum(x) of each quarter: the zero point of the 6-bit code,
         * paid once per (block, quarter) instead of once per weight. */
        const float Ka = -32.f * ((xa.x + xa.y) + (xa.z + xa.w));
        const float Kb = -32.f * ((xb.x + xb.y) + (xb.z + xb.w));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            /* 8 weights = one quarter pair, 4 ql + 4 qh bytes */
            const uint32_t qlw = ld4u16(pqr[r] + bo);
            const uint32_t qhw = ld4u16(phr[r] + bo);

            const uint32_t cA = (qlw & 0x0F0F0F0Fu) | ((qhw << shA) & 0x30303030u);
            const uint32_t cB = ((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> shB) & 0x30303030u);

            const float2 s2 = *reinterpret_cast<const float2 *>(&stab[warp][r][bb][sbase]);

            /* one FFMA per weight: the -32 zero point is the chain's addend */
            float ta = fmaf(u8f<0>(cA), xa.x, Ka);
            ta = fmaf(u8f<1>(cA), xa.y, ta);
            ta = fmaf(u8f<2>(cA), xa.z, ta);
            ta = fmaf(u8f<3>(cA), xa.w, ta);

            float tb = fmaf(u8f<0>(cB), xb.x, Kb);
            tb = fmaf(u8f<1>(cB), xb.y, tb);
            tb = fmaf(u8f<2>(cB), xb.z, tb);
            tb = fmaf(u8f<3>(cB), xb.w, tb);

            acc[r] = fmaf(s2.x, ta, acc[r]);
            acc[r] = fmaf(s2.y, tb, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[rowbase + r] = a;
    }
}

/* the (WPB, R, NB) launch table.  Only the combinations above are instantiated;
 * asking for anything else is refused by name, never rounded silently. */
template <int NB, int R, int WPB>
static inline int launch_q4k_rw(const block_q4_K *W, const float4 *x4, float *y,
                                int nrows)
{
    const dim3 blk(WPB * 32);
    q4k_matvec_rw<WPB, R, NB><<<(nrows + R * WPB - 1) / (R * WPB), blk>>>(W, x4, y, nrows);
    return 0;
}

template <int NB, int R, int WPB>
static inline int launch_q6k_rw(const block_q6_K *W, const float *x, float *y,
                                int nrows)
{
    const dim3 blk(WPB * 32);
    q6k_matvec_rw<WPB, R, NB><<<(nrows + R * WPB - 1) / (R * WPB), blk>>>(W, x, y, nrows);
    return 0;
}

template <int NB, int WPB>
static inline int q4k_rw_r(int r, const block_q4_K *W, const float4 *x4, float *y,
                           int nrows)
{
    switch (r) {
        case 1:  return launch_q4k_rw<NB, 1,  WPB>(W, x4, y, nrows);
        case 2:  return launch_q4k_rw<NB, 2,  WPB>(W, x4, y, nrows);
        case 4:  return launch_q4k_rw<NB, 4,  WPB>(W, x4, y, nrows);
        case 8:  return launch_q4k_rw<NB, 8,  WPB>(W, x4, y, nrows);
        case 16: return launch_q4k_rw<NB, 16, WPB>(W, x4, y, nrows);
        default: return -1;
    }
}

template <int NB, int WPB>
static inline int q6k_rw_r(int r, const block_q6_K *W, const float *x, float *y,
                           int nrows)
{
    switch (r) {
        case 1:  return launch_q6k_rw<NB, 1,  WPB>(W, x, y, nrows);
        case 2:  return launch_q6k_rw<NB, 2,  WPB>(W, x, y, nrows);
        case 4:  return launch_q6k_rw<NB, 4,  WPB>(W, x, y, nrows);
        case 8:  return launch_q6k_rw<NB, 8,  WPB>(W, x, y, nrows);
        case 16: return launch_q6k_rw<NB, 16, WPB>(W, x, y, nrows);
        default: return -1;
    }
}

/* why a request is refused: one line, once, naming the served set. */
static inline void g22_rw_refuse(const char *step, int nb, int r, int wpb)
{
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "MATVEC_W|step=%s|geometry (nb=%d r=%d wpb=%d) is not in the"
                    " G22 instantiated set nb{4,8} x r{1,2,4,8,16} x wpb{1,2,4}"
                    " -- using the production WPB=%d kernel at the same r"
                    " (bit-identical, different grid)\n",
            step, nb, r, wpb, WARPS_PER_BLOCK);
}

/* R/WPB aware entry points.  Both are STRICTLY OPT-IN: warps_per_block = 8 (or
 * anything <= 0) is routed to the pre-G22 function before any new code runs, so
 * an unset environment is byte-identical to the engine that shipped G21. */
extern "C" int orn_matvec_q4k_w(const void *W, const float *x, float *y,
                                int nrows, int ncols, int rows_per_warp,
                                int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = WARPS_PER_BLOCK;
    if (wpb == WARPS_PER_BLOCK)
        return orn_matvec_q4k(W, x, y, nrows, ncols, rows_per_warp);
    if (!W || !x || !y || nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0)
        return orn_matvec_q4k(W, x, y, nrows, ncols, rows_per_warp);
    const int nb = ncols / QK_K;
    /* G14's small-row rule owns this case: below SMALLGEMV_MAXROWS the engine
     * already forces r = 1 for a reason that has nothing to do with wpb. */
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS)
        return orn_matvec_q4k(W, x, y, nrows, ncols, rows_per_warp);
    if ((wpb != 1 && wpb != 2 && wpb != 4) || (nb != 4 && nb != 8) ||
        (rows_per_warp != 1 && rows_per_warp != 2 && rows_per_warp != 4 &&
         rows_per_warp != 8 && rows_per_warp != 16)) {
        g22_rw_refuse("q4k_w", nb, rows_per_warp, wpb);
        return orn_matvec_q4k(W, x, y, nrows, ncols, rows_per_warp);
    }
    const block_q4_K *Wk = reinterpret_cast<const block_q4_K *>(W);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int r = rows_per_warp;
    int rc = -1;
    if (nb == 4) {
        rc = (wpb == 1) ? q4k_rw_r<4, 1>(r, Wk, x4, y, nrows)
           : (wpb == 2) ? q4k_rw_r<4, 2>(r, Wk, x4, y, nrows)
                        : q4k_rw_r<4, 4>(r, Wk, x4, y, nrows);
    } else {
        rc = (wpb == 1) ? q4k_rw_r<8, 1>(r, Wk, x4, y, nrows)
           : (wpb == 2) ? q4k_rw_r<8, 2>(r, Wk, x4, y, nrows)
                        : q4k_rw_r<8, 4>(r, Wk, x4, y, nrows);
    }
    if (rc != 0) {
        g22_rw_refuse("q4k_w", nb, r, wpb);
        return orn_matvec_q4k(W, x, y, nrows, ncols, r);
    }
    return 0;
}

extern "C" int orn_matvec_q6k_w(const void *W, const float *x, float *y,
                                int nrows, int ncols, int rows_per_warp,
                                int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = WARPS_PER_BLOCK;
    if (wpb == WARPS_PER_BLOCK)
        return orn_matvec_q6k(W, x, y, nrows, ncols, rows_per_warp);
    if (!W || !x || !y || nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0)
        return orn_matvec_q6k(W, x, y, nrows, ncols, rows_per_warp);
    const int nb = ncols / QK_K;
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS)
        return orn_matvec_q6k(W, x, y, nrows, ncols, rows_per_warp);
    if ((wpb != 1 && wpb != 2 && wpb != 4) || (nb != 4 && nb != 8) ||
        (rows_per_warp != 1 && rows_per_warp != 2 && rows_per_warp != 4 &&
         rows_per_warp != 8 && rows_per_warp != 16)) {
        g22_rw_refuse("q6k_w", nb, rows_per_warp, wpb);
        return orn_matvec_q6k(W, x, y, nrows, ncols, rows_per_warp);
    }
    const block_q6_K *Wk = reinterpret_cast<const block_q6_K *>(W);
    const int r = rows_per_warp;
    int rc = -1;
    if (nb == 4) {
        rc = (wpb == 1) ? q6k_rw_r<4, 1>(r, Wk, x, y, nrows)
           : (wpb == 2) ? q6k_rw_r<4, 2>(r, Wk, x, y, nrows)
                        : q6k_rw_r<4, 4>(r, Wk, x, y, nrows);
    } else {
        rc = (wpb == 1) ? q6k_rw_r<8, 1>(r, Wk, x, y, nrows)
           : (wpb == 2) ? q6k_rw_r<8, 2>(r, Wk, x, y, nrows)
                        : q6k_rw_r<8, 4>(r, Wk, x, y, nrows);
    }
    if (rc != 0) {
        g22_rw_refuse("q6k_w", nb, r, wpb);
        return orn_matvec_q6k(W, x, y, nrows, ncols, r);
    }
    return 0;
}

/* ============================================================ G27: _ind x WPB ==
 * G22 gave the TRACKED kernels a WPB axis (`q4k_matvec_rw` / `q6k_matvec_rw`)
 * and the measured answer was unambiguous: 66.2 -> 76.5 tok/s when R and WPB
 * move TOGETHER (rows per block = R * WPB).  The `_ind` family -- the one the
 * MoE expert chain actually calls, because it addresses its weight slab from a
 * DEVICE table -- was left at the production WARPS_PER_BLOCK = 8.  That is the
 * gap this section closes.
 *
 * WHY A COPY AGAIN, NOT A TEMPLATE PARAMETER ON THE EXISTING KERNELS
 *   `q4k_matvec_ind_kernel` / `q6k_matvec_ind_kernel` are themselves gated
 *   (matvec_sass_guard.sh: instr <= tracked + 40).  Recompiling them with a new
 *   template parameter could perturb what ptxas emits even at WPB = 8.  The two
 *   kernels below are therefore the existing kernels' text with ONE token
 *   changed -- `WARPS_PER_BLOCK` -> `WPB`, generated by tmp/g27/gen.py, which
 *   asserts the substitution count.  The guarded kernels are untouched.
 *
 * GEOMETRY / STATIC SHARED MEMORY
 *   smem(WPB, R, NB) = WPB * R * NB * 64 B, the same expression as the tracked
 *   family.  Instantiated: WPB in {1,2,4} x R in {1,2,4,8} x NB in {2,4,8},
 *   whose largest block is 4*8*8*64 = 16 KB -- well inside sm_60's 48 KB.
 *   NB = 2 is in the set on purpose: the DOWN projection is 512 wide (ncols/256
 *   = 2), and the scan's S3 winner for exactly that shape is r=4 wpb=1
 *   (58.95 -> 94.92 GB/s).  NB = 4 stays because G22's served set had it.
 *
 * WPB = 8 IS NOT ROUTED HERE.  The entry points below forward to the original
 * `orn_matvec_q*_ind` before any new code runs, so an unset environment (or
 * ORNITH_MOE_X_WPB=8) is byte-identical to the engine that shipped G26.
 */

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void q4k_matvec_ind_rw(
                  const void *__restrict__ base, size_t slab_bytes,
                  const int *__restrict__ d_lo, const int *__restrict__ d_cnt,
                  int nslab,
                  int x_stride,          /* floats per slot in x; 0 = shared */
                  const float4     *__restrict__ x4,
                  float            *__restrict__ y,
                  int               nrows)
{
    /* ---- _ind: the slab address comes from the DEVICE table -------------
     * ONE change vs the tracked kernel: W is base + slot*slab_bytes, with the
     * slot read from d_lo[] (written by the dispatch kernel).  Everything below
     * -- prologue, main loop, epilogue -- is the tracked kernel's text, and the
     * output is indexed by slot so one launch can serve several experts. */
    const int slot = blockIdx.y;
    if (slot >= nslab || slot >= d_cnt[0]) return;
    /* THE SECOND ADDRESSING EDIT: each slot has its OWN x.  gate/up share one
     * input (x_stride = 0); the DOWN projection consumes that slot's own swiglu
     * vector, so x advances by x_stride floats per slot.  Without this every
     * slot projected slot 0's x -- each kernel bit-exact on its own, the
     * assembled chain wrong, and no single-slot comparison can see it. */
    const float4 *__restrict__ xr = x4 + (size_t)slot * (size_t)(x_stride >> 2);
    const block_q4_K *__restrict__ W =
        (const block_q4_K *)((const char *)base + (size_t)d_lo[slot] * slab_bytes);
    const size_t ybase = (size_t)slot * (size_t)nrows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WPB][R][NB][4];

    const float S1S = 0.0625f;   /* hi nibbles carry 16*q */

    /* ----- per-lane 6-bit decode geometry (loop invariant) ------------------ */
    /* Four lanes decode one 256-weight block (lane & 3 picks one of the four
     * float4 scale slots of that block), so one 32-lane warp covers 8 blocks per
     * pass and the pass count is a compile-time (NB + 7) / 8.
     *
     * NB IS A HARD BOUND, NOT 8.  Until G1-FIX the block index was the literal
     * `lane >> 2`, i.e. always 0..7, so the prologue decoded each row as if it
     * had 8 blocks: with NB < 8 that read past the end of the row -- and past
     * the end of the last slab, hence "illegal memory access" on
     * blk.5.ffn_down_exps, ncols = 512, NB = 2 -- and stored past the third
     * dimension of stab.  The guard below is the fix: a lane whose block index
     * falls outside NB neither loads nor stores.
     *
     * For NB = 8 (the W1 shape) and NB = 16 (an exact multiple of 8) the guard
     * folds away at compile time, so the R=8 NB=8 kernel still measures the
     * tracked 2766 instructions / k_total = 5.402. */
    constexpr int PRO_PASSES = (NB + 7) / 8;   /* 1 for NB <= 8, 2 for NB=16 */
    const int gp = (lane & 3) * 2;         /* group pair 0,2,4,6       */
    /* PRMT selector, source bytes {A(=scales[0..3]) : C(=scales[8..11])}:
     *   byte0 <- element gp   -> A[gp] for gp<4, C[gp-4] for gp>=4
     *   byte1 <- element gp+1 -> likewise
     * so the packed 6-bit words A[0..3] and C[0..3] are indexed by the same
     * nibble value gp / gp+1, in one PRMT. bytes 2,3 are zeroed (nibble 4). */
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    /* min side: for gp<4 the low nibble of B[j], for gp>=4 the high nibble of C */
    const int msh = (gp < 4) ? 0 : 4;
    /* The two high bits of the 6-bit field come from a DIFFERENT place in the
     * two cases and do NOT land in the same bit positions:
     *   j<4 : sc = A[j] & 63 -> bits 4,5 stay    (mask 0x30, >>0)
     *   j>=4: sc = (C[k]&0x0F)|((A[k]&0xC0)>>2) -> bits 6,7 move to 4,5
     * Both cases read that byte from A (aw) / B (bw). */
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    /* rows this warp owns (clamped: out-of-range rows read the last valid row
     * and are simply not stored -- no OOB access, no special case in the loop) */
    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * NB;
        acc[r] = 0.f;
    }

    /* ---------- prologue: branchless 6-bit scale decode -> shared -----------
     * `b` is the block index INSIDE this row and is bounded by NB (see the
     * geometry note above).  The `(NB % 8) == 0` term is a compile-time true for
     * NB = 8 / NB = 16, so those two kernels keep an unconditional prologue with
     * no extra instruction. */
#pragma unroll
    for (int pp = 0; pp < PRO_PASSES; ++pp) {
        const int b = (lane >> 2) + pp * 8;        /* block index 0 .. NB-1 */
        if ((NB % 8) == 0 || b < NB) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * S1S;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);  /* scale low nibbles */
                const uint32_t smw = __byte_perm(B, C, sel);  /* min low nibbles   */
                const uint32_t aw  = __byte_perm(A, A, sel);  /* A[j] top bits     */
                const uint32_t bw  = __byte_perm(B, B, sel);  /* B[j] top bits     */

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d  * (float)( sb        & 0xFFu);
                const float s1 = dh * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
    }
    __syncwarp();

    /* ------------------------------ main loop ------------------------------- */
    const int gp8 = lane >> 3;    /* group pair index for the shared float4      */
    const int e   = lane & 7;     /* element chunk inside a 32-float group       */
    const float4 *xp = xr + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < NB; ++b2) {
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

            const float aq0 = nibf<0>(lo) * xa.x + nibf<1>(lo) * xa.y
                            + nibf<2>(lo) * xa.z + nibf<3>(lo) * xa.w;
            const float aq1 = nibf<0>(hi) * xb.x + nibf<1>(hi) * xb.y
                            + nibf<2>(hi) * xb.z + nibf<3>(hi) * xb.w;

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
        if (lane == 0 && rowbase + r < nrows) y[ybase + rowbase + r] = a;
    }
}

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void q6k_matvec_ind_rw(
                  const void *__restrict__ base, size_t slab_bytes,
                  const int *__restrict__ d_lo, const int *__restrict__ d_cnt,
                  int nslab,
                  int x_stride,          /* floats per slot in x; 0 = shared */
                  const float      *__restrict__ x,
                  float            *__restrict__ y,
                  int               nrows)
{
    /* ---- _ind: the slab address comes from the DEVICE table -------------
     * ONE change vs the tracked kernel: W is base + slot*slab_bytes, with the
     * slot read from d_lo[] (written by the dispatch kernel).  Everything below
     * -- prologue, main loop, epilogue -- is the tracked kernel's text, and the
     * output is indexed by slot so one launch can serve several experts. */
    const int slot = blockIdx.y;
    if (slot >= nslab || slot >= d_cnt[0]) return;
    /* see the Q4_K note: a slot's x advances by x_stride floats */
    const float *__restrict__ xr = x + (size_t)slot * (size_t)x_stride;
    const block_q6_K *__restrict__ W =
        (const block_q6_K *)((const char *)base + (size_t)d_lo[slot] * slab_bytes);
    const size_t ybase = (size_t)slot * (size_t)nrows;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    /* --------------------- lane geometry (loop invariant) ------------------ */
    const int nh  = lane >> 4;          /* half 0 / 1                            */
    const int pq  = (lane >> 3) & 1;    /* quarter pair: 0 -> {0,2}, 1 -> {1,3}  */
    const int c   = lane & 7;           /* l' chunk: l = 4c .. 4c+3              */
    const int is  = c >> 2;             /* 16-value scale run of that chunk      */

    /* o_qh is the offset INSIDE qh[]; the qh array itself starts at byte 128 of
     * the block (ql[128] comes first).  Dropping that +128 makes the kernel read
     * the 2-bit fields out of the ql region: dequant_q6k stays bit-exact (it is
     * a different kernel) while matvec_q6k goes wildly wrong -- exactly how the
     * first G9 drop failed (vec_rel 1.65, g4 red).  Keep the offset in one
     * place, with the 128 spelled out. */
    const int o_ql = nh * 64 + pq * 32 + 4 * c;    /* 4 ql bytes              */
    const int o_qh = QK_K / 2 + nh * 32 + 4 * c;   /* 4 qh bytes == 128 + ... */
    const int shA  = 4 - 2 * pq;                   /* field 2p   -> bits 4,5  */
    const int shB  = 2 * pq;                       /* field 2p+4 -> bits 4,5  */

    /* x side: four consecutive floats per quarter, both 16-byte aligned.
     * Element index inside the block is 128*nh + 32*q + l (q = pq or pq+2),
     * so in float4 units the two quarter bases are 32*nh + 8*pq + c and +16. */
    const float4 *xp4 = reinterpret_cast<const float4 *>(xr) + 32 * nh + 8 * pq + c;

    /* shared scale stash, slot map 2*(q&1)+(q>>1) = (0,2,1,3) */
    const int warm = (lane >> 1) & 3;                       /* prologue lane -> q */
    const int slidx = (lane >> 3) * 8 + (lane & 1) * 4 + (((warm & 1) << 1) | (warm >> 1));
    const int sbase = nh * 8 + is * 4 + 2 * pq;             /* this lane's float2 */

    __shared__ __align__(16) float stab[WPB][R][NB][16];

    const int      rowstride = NB * (int)sizeof(block_q6_K);
    const uint8_t *Wb = reinterpret_cast<const uint8_t *>(W);

    /* prologue: fuse d with the 16 int8 scales of every (row, block).
     * pub[] is the LANE-UNIFORM block base of each row, so `d` (offset 208) and
     * the scale byte (offset 192 + lane, the lane part hoisted into kqc once)
     * are both pure immediate offsets off one register pair per row.  Writing
     * `base[r] + o + lane` instead rebuilds a 64-bit address per (row, block):
     * measured +128 XMAD / 3700 instructions. */
    const uint8_t *pqr[R], *phr[R];
    {
        const uint8_t *pub[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            pub[r] = Wb + (size_t)min(rowbase + r, nrows - 1) * rowstride;
        const int kqc = 192 + lane;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *qb = pub[r] + kqc;
#pragma unroll
            for (int bb = 0; bb < NB; ++bb) {
                const int o = bb * (int)sizeof(block_q6_K);
                const float d = __half2float(*reinterpret_cast<const __half *>(pub[r] + o + 208));
                if (lane < 16)
                    stab[warp][r][bb][slidx] = d * (float)(int)((const int8_t *)qb)[o];
            }
        }

        /* reuse pub[]'s registers for the main-loop pointers (it is dead here) */
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t *base = pub[r];
            pqr[r] = base + o_ql;
            phr[r] = base + o_qh;
        }
    }
    __syncwarp();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        /* ---- x side: loaded ONCE per block, reused by all R rows --------- */
        const float4 xa = xp4[0];
        const float4 xb = xp4[16];
        const int    bo = bb * (int)sizeof(block_q6_K);
        xp4 += 64;

        /* -32 * sum(x) of each quarter: the zero point of the 6-bit code,
         * paid once per (block, quarter) instead of once per weight. */
        const float Ka = -32.f * ((xa.x + xa.y) + (xa.z + xa.w));
        const float Kb = -32.f * ((xb.x + xb.y) + (xb.z + xb.w));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            /* 8 weights = one quarter pair, 4 ql + 4 qh bytes */
            const uint32_t qlw = ld4u16(pqr[r] + bo);
            const uint32_t qhw = ld4u16(phr[r] + bo);

            const uint32_t cA = (qlw & 0x0F0F0F0Fu) | ((qhw << shA) & 0x30303030u);
            const uint32_t cB = ((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> shB) & 0x30303030u);

            const float2 s2 = *reinterpret_cast<const float2 *>(&stab[warp][r][bb][sbase]);

            /* one FFMA per weight: the -32 zero point is the chain's addend */
            float ta = fmaf(u8f<0>(cA), xa.x, Ka);
            ta = fmaf(u8f<1>(cA), xa.y, ta);
            ta = fmaf(u8f<2>(cA), xa.z, ta);
            ta = fmaf(u8f<3>(cA), xa.w, ta);

            float tb = fmaf(u8f<0>(cB), xb.x, Kb);
            tb = fmaf(u8f<1>(cB), xb.y, tb);
            tb = fmaf(u8f<2>(cB), xb.z, tb);
            tb = fmaf(u8f<3>(cB), xb.w, tb);

            acc[r] = fmaf(s2.x, ta, acc[r]);
            acc[r] = fmaf(s2.y, tb, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[ybase + rowbase + r] = a;
    }
}


/* the (WPB, R, NB) launch table for the _ind family.  Only the combinations
 * above exist; anything else is refused by name, never rounded silently. */
template <int NB, int R, int WPB>
static inline int launch_q4k_ind_rw(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y, int nrows)
{
    const dim3 blk(WPB * 32);
    /* rows per block = R * WPB, derived per case exactly like the tracked
     * launcher: a wrong rr_ here computes only a FRACTION of the rows. */
    const dim3 grd((nrows + R * WPB - 1) / (R * WPB), nslab);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    q4k_matvec_ind_rw<WPB, R, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt,
                                                nslab, x_stride, x4, y, nrows);
    return 0;
}

template <int NB, int R, int WPB>
static inline int launch_q6k_ind_rw(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y, int nrows)
{
    const dim3 blk(WPB * 32);
    const dim3 grd((nrows + R * WPB - 1) / (R * WPB), nslab);
    q6k_matvec_ind_rw<WPB, R, NB><<<grd, blk>>>(base, slab_bytes, d_lo, d_cnt,
                                                nslab, x_stride, x, y, nrows);
    return 0;
}

template <int NB, int WPB>
static inline int q4k_ind_rw_r(int r, const void *base, size_t slab_bytes,
                               const int *d_lo, const int *d_cnt, int nslab,
                               int x_stride, const float *x, float *y, int nrows)
{
    switch (r) {
        case 1: return launch_q4k_ind_rw<NB, 1, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 2: return launch_q4k_ind_rw<NB, 2, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 4: return launch_q4k_ind_rw<NB, 4, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 8: return launch_q4k_ind_rw<NB, 8, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        default: return -1;
    }
}

template <int NB, int WPB>
static inline int q6k_ind_rw_r(int r, const void *base, size_t slab_bytes,
                               const int *d_lo, const int *d_cnt, int nslab,
                               int x_stride, const float *x, float *y, int nrows)
{
    switch (r) {
        case 1: return launch_q6k_ind_rw<NB, 1, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 2: return launch_q6k_ind_rw<NB, 2, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 4: return launch_q6k_ind_rw<NB, 4, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        case 8: return launch_q6k_ind_rw<NB, 8, WPB>(base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
        default: return -1;
    }
}

/* why a request is refused: one line, naming the served set. */
static inline void g27_ind_refuse(const char *step, int nb, int r, int wpb)
{
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "MATVEC_W|step=%s|geometry (nb=%d r=%d wpb=%d) is not in the"
                    " G27 _ind set nb{2,4,8} x r{1,2,4,8} x wpb{1,2,4}"
                    " -- using the production WPB=%d _ind kernel (bit-identical,"
                    " different grid)\n", step, nb, r, wpb, WARPS_PER_BLOCK);
}

/* WPB-aware _ind entry points.  STRICTLY OPT-IN: warps_per_block = 8 (or <= 0)
 * is forwarded to the pre-G27 function before any new code runs. */
extern "C" int orn_matvec_q4k_ind_w(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y, int nrows,
                                    int ncols, int rows_per_warp,
                                    int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = WARPS_PER_BLOCK;
    if (wpb == WARPS_PER_BLOCK)
        return orn_matvec_q4k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    if (!base || !x || !y || !d_lo || !d_cnt || nrows <= 0 || ncols <= 0 ||
        (ncols % QK_K) != 0 || nslab <= 0 || slab_bytes == 0)
        return orn_matvec_q4k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    const int nb = ncols / QK_K;
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS)
        return orn_matvec_q4k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    if ((wpb != 1 && wpb != 2 && wpb != 4) ||
        (nb != 2 && nb != 4 && nb != 8) ||
        (rows_per_warp != 1 && rows_per_warp != 2 &&
         rows_per_warp != 4 && rows_per_warp != 8)) {
        g27_ind_refuse("q4k_ind_w", nb, rows_per_warp, wpb);
        return orn_matvec_q4k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    }
    const int r = rows_per_warp;
    int rc;
    if (nb == 2)       rc = (wpb == 1) ? q4k_ind_rw_r<2, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q4k_ind_rw_r<2, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q4k_ind_rw_r<2, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    else if (nb == 4)  rc = (wpb == 1) ? q4k_ind_rw_r<4, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q4k_ind_rw_r<4, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q4k_ind_rw_r<4, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    else               rc = (wpb == 1) ? q4k_ind_rw_r<8, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q4k_ind_rw_r<8, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q4k_ind_rw_r<8, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    if (rc != 0) {
        g27_ind_refuse("q4k_ind_w", nb, r, wpb);
        return orn_matvec_q4k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, r);
    }
    return 0;
}

extern "C" int orn_matvec_q6k_ind_w(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y, int nrows,
                                    int ncols, int rows_per_warp,
                                    int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = WARPS_PER_BLOCK;
    if (wpb == WARPS_PER_BLOCK)
        return orn_matvec_q6k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    if (!base || !x || !y || !d_lo || !d_cnt || nrows <= 0 || ncols <= 0 ||
        (ncols % QK_K) != 0 || nslab <= 0 || slab_bytes == 0)
        return orn_matvec_q6k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    const int nb = ncols / QK_K;
    if (smallgemv_on() && nrows <= SMALLGEMV_MAXROWS)
        return orn_matvec_q6k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    if ((wpb != 1 && wpb != 2 && wpb != 4) ||
        (nb != 2 && nb != 4 && nb != 8) ||
        (rows_per_warp != 1 && rows_per_warp != 2 &&
         rows_per_warp != 4 && rows_per_warp != 8)) {
        g27_ind_refuse("q6k_ind_w", nb, rows_per_warp, wpb);
        return orn_matvec_q6k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, rows_per_warp);
    }
    const int r = rows_per_warp;
    int rc;
    if (nb == 2)       rc = (wpb == 1) ? q6k_ind_rw_r<2, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q6k_ind_rw_r<2, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q6k_ind_rw_r<2, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    else if (nb == 4)  rc = (wpb == 1) ? q6k_ind_rw_r<4, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q6k_ind_rw_r<4, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q6k_ind_rw_r<4, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    else               rc = (wpb == 1) ? q6k_ind_rw_r<8, 1>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                       : (wpb == 2) ? q6k_ind_rw_r<8, 2>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows)
                                    : q6k_ind_rw_r<8, 4>(r, base, slab_bytes, d_lo, d_cnt, nslab, x_stride, x, y, nrows);
    if (rc != 0) {
        g27_ind_refuse("q6k_ind_w", nb, r, wpb);
        return orn_matvec_q6k_ind(base, slab_bytes, d_lo, d_cnt, nslab, x_stride,
                                  x, y, nrows, ncols, r);
    }
    return 0;
}
