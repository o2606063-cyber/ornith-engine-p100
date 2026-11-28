/* moe_fused.cu -- G8: several experts in ONE GEMV launch (MoE batch kernels).
 * ASCII only.
 *
 * WHY THIS FILE EXISTS (measured, 2026-11-27, docs see README-g8.md)
 * ------------------------------------------------------------------
 * The G6 EP2 MoE runs, per card per layer, one GEMV per (expert, projection):
 * 4 experts x (gate, up, down) = 12, plus 3 for the shared expert = 15 GEMVs,
 * which is exactly the 1202 = 40 layers x 2 cards x 15 (+2 head) launches/token
 * reported by INFO|g6_step.  Each of those is a 512-row x 2048-col GEMV of the
 * W1 shape.  matvec.cu's kernel puts R = 8 rows in one warp and 8 warps in one
 * block, i.e. 64 rows per block, so a 512-row GEMV launches 8 blocks and uses
 * 8 of 56 SMs.  The MoE is therefore not bandwidth-bound at all: it is
 * occupancy-bound and launch-bound.
 *
 * The fix has to keep the numbers bit-identical (gen_ids must not move, G8's
 * contract), so these kernels do NOT re-derive the GEMV: they carry matvec.cu's
 * per-row body over verbatim (same lane -> qs word / x element mapping, same
 * fma order, same warp butterfly) and only add an outer slab dimension plus the
 * two elementwise steps that used to be separate launches:
 *
 *   orn_moe_fused_swiglu : gate + up for all slabs, SwiGLU in the epilogue.
 *                          Lane 0 of a warp holds both row sums after the
 *                          butterfly, and silu(g)*u is elementwise in the row
 *                          index, so out[j] = silu(gate[j])*up[j] costs nothing.
 *   orn_moe_fused_down   : down for all slabs + the weighted accumulate.  One
 *                          warp owns one output row and chains
 *                            out = fmaf(w_s, dot_s, out)
 *                          for s = 0..nslab-1, which is exactly what nslab
 *                          successive `out += w*down` passes compute -- the
 *                          association of moe.cu's / model_gpu2.cu's wacc loop.
 *
 * Because a row's arithmetic does not depend on which warp or block runs it,
 * rows-per-warp (R) is a pure occupancy knob here: any R is bit-identical.  The
 * launchers take it as a parameter (env-tunable in the driver) so the window
 * can sweep it without a rebuild.
 *
 * Hard constraints: sm_60 only, fp32 accumulate, no half2 accumulation, no P2P,
 * no host round trip inside these kernels.  matvec.cu / norm.cu / rope.cu /
 * gating.cu / attn.cu / deltanet.cu are NOT modified.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>

#include "common.cuh"
#include "moe_fused.cuh"

#define MFL_WARPS 8

/* ============================================================ Q4_K row math ==
 * Verbatim from matvec.cu (q4k_matvec_r): PRMT nibble extract, branchless 6-bit
 * scale/min decode into shared memory, x hoisted out of the row loop, 4 fma per
 * (row, block).  `st` is this warp's slice of the shared scale stash. */

template <int K>
__device__ __forceinline__ float mfl_nibf(uint32_t v)
{
    const uint32_t t = __byte_perm(v, 0u, 0x4440u | (uint32_t)K);
    return (float)(int)t;
}

/* acc[R] = W[rowbase .. rowbase+R-1, :] . x   (row-major, NB blocks of 256) */
template <int R, int NB>
__device__ __forceinline__ void mfl_q4k_rows(const block_q4_K *__restrict__ W,
                                             const float4 *__restrict__ x4,
                                             float4 (*st)[NB][4],
                                             int rowbase, int nrows, int lane,
                                             float acc[R])
{
    const float S1S = 0.0625f;

    constexpr int PRO_PASSES = (NB + 7) / 8;
    const int gp = (lane & 3) * 2;
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    const int msh = (gp < 4) ? 0 : 4;
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int hish = (gp < 4) ? 0 : 2;

    const block_q4_K *rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)((rr < nrows) ? rr : (nrows - 1)) * NB;
        acc[r] = 0.f;
    }

#pragma unroll
    for (int pp = 0; pp < PRO_PASSES; ++pp) {
        const int b = (lane >> 2) + pp * 8;
        if ((NB % 8) == 0 || b < NB) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp[r] + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * S1S;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);
                const uint32_t smw = __byte_perm(B, C, sel);
                const uint32_t aw  = __byte_perm(A, A, sel);
                const uint32_t bw  = __byte_perm(B, B, sel);

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d  * (float)( sb        & 0xFFu);
                const float s1 = dh * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                st[r][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
    }
    __syncwarp();

    const int gp8 = lane >> 3;
    const int e   = lane & 7;
    const float4 *xp = x4 + gp8 * 16 + e;

#pragma unroll
    for (int b2 = 0; b2 < NB; ++b2) {
        const float4 xa = xp[0];
        const float4 xb = xp[8];
        const float  ax0 = (xa.x + xa.y) + (xa.z + xa.w);
        const float  ax1 = (xb.x + xb.y) + (xb.z + xb.w);
        xp += 64;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 s = st[r][b2][gp8];
            const uint32_t p = reinterpret_cast<const uint32_t *>(rp[r][b2].qs)[lane];
            const uint32_t lo = p & 0x0F0F0F0Fu;
            const uint32_t hi = p & 0xF0F0F0F0u;

            const float aq0 = mfl_nibf<0>(lo) * xa.x + mfl_nibf<1>(lo) * xa.y
                            + mfl_nibf<2>(lo) * xa.z + mfl_nibf<3>(lo) * xa.w;
            const float aq1 = mfl_nibf<0>(hi) * xb.x + mfl_nibf<1>(hi) * xb.y
                            + mfl_nibf<2>(hi) * xb.z + mfl_nibf<3>(hi) * xb.w;

            acc[r] = fmaf(s.x, aq0, acc[r]);
            acc[r] = fmaf(-s.y, ax0, acc[r]);
            acc[r] = fmaf(s.z, aq1, acc[r]);
            acc[r] = fmaf(-s.w, ax1, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        acc[r] = a;
    }
}

/* ============================================================ Q6_K row math ==
 * Verbatim from matvec.cu (q6k_matvec_r): the transposed scale stash
 * (stab[nh*8 + is*4 + q]) so each lane picks its 8 fused scales with two
 * LDS.128.  Do not "simplify" the layout -- see the note in matvec.cu. */

template <int R, int NB>
__device__ __forceinline__ void mfl_q6k_rows(const block_q6_K *__restrict__ W,
                                             const float *__restrict__ x,
                                             float (*st)[NB][16],
                                             int rowbase, int nrows, int lane,
                                             float acc[R])
{
    const block_q6_K *rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)((rr < nrows) ? rr : (nrows - 1)) * NB;
        acc[r] = 0.f;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int bb = 0; bb < NB; ++bb) {
            const float d = __half2float(rp[r][bb].d);
            if (lane < 16) {
                const int qq  = (lane & 7) >> 1;
                const int isw = lane & 1;
                const int nhw = lane >> 3;
                st[r][bb][nhw * 8 + isw * 4 + qq] =
                    d * (float)(int)rp[r][bb].scales[lane];
            }
        }
    }
    __syncwarp();

    const int is = lane >> 4;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        const float *xp = x + (size_t)bb * QK_K + lane;
        const float x0 = xp[  0], x1 = xp[ 32], x2 = xp[ 64], x3 = xp[ 96];
        const float x4 = xp[128], x5 = xp[160], x6 = xp[192], x7 = xp[224];

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q6_K *bp = rp[r] + bb;
            const uint32_t ql0 = bp->ql[lane];
            const uint32_t ql1 = bp->ql[lane + 32];
            const uint32_t ql2 = bp->ql[lane + 64];
            const uint32_t ql3 = bp->ql[lane + 96];
            const uint32_t qh0 = bp->qh[lane];
            const uint32_t qh1 = bp->qh[lane + 32];

            const float4 sA = *reinterpret_cast<const float4 *>(&st[r][bb][is * 4]);
            const float4 sB = *reinterpret_cast<const float4 *>(&st[r][bb][8 + is * 4]);

            const float q0 = (float)((int)((ql0 & 0x0Fu) | ((qh0 & 3u) << 4)) - 32);
            const float q1 = (float)((int)((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
            const float q2 = (float)((int)((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
            const float q3 = (float)((int)((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);
            const float q4 = (float)((int)((ql2 & 0x0Fu) | ((qh1 & 3u) << 4)) - 32);
            const float q5 = (float)((int)((ql3 & 0x0Fu) | (((qh1 >> 2) & 3u) << 4)) - 32);
            const float q6 = (float)((int)((ql2 >> 4)    | (((qh1 >> 4) & 3u) << 4)) - 32);
            const float q7 = (float)((int)((ql3 >> 4)    | (((qh1 >> 6) & 3u) << 4)) - 32);

            acc[r] = fmaf(sA.x * q0, x0, acc[r]);
            acc[r] = fmaf(sA.y * q1, x1, acc[r]);
            acc[r] = fmaf(sA.z * q2, x2, acc[r]);
            acc[r] = fmaf(sA.w * q3, x3, acc[r]);
            acc[r] = fmaf(sB.x * q4, x4, acc[r]);
            acc[r] = fmaf(sB.y * q5, x5, acc[r]);
            acc[r] = fmaf(sB.z * q6, x6, acc[r]);
            acc[r] = fmaf(sB.w * q7, x7, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        acc[r] = a;
    }
}

/* ================================================================== SiLU ====
 * Identical to gating.cu's dev_silu / dev_sigmoid (two-branch, overflow-free),
 * so folding SwiGLU into the GEMV epilogue cannot move a single bit. */
__device__ __forceinline__ float mfl_sigmoid(float x)
{
    if (x >= 0.f) { const float e = expf(-x); return 1.f / (1.f + e); }
    const float e = expf(x);
    return e / (1.f + e);
}

__device__ __forceinline__ float mfl_silu(float x) { return x * mfl_sigmoid(x); }

/* ============================================== gate+up+SwiGLU, all slabs ==== */

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q4k_swiglu_kernel(const mfl_ptrs G, const mfl_ptrs U,
                           const float4 *__restrict__ x4,
                           float *__restrict__ y, int nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    const int slab = blockIdx.y;
    __shared__ float4 shst[MFL_WARPS][R][NB][4];

    float ag[R];
    mfl_q4k_rows<R, NB>((const block_q4_K *)G.p[slab], x4, shst[warp],
                        rowbase, nrows, lane, ag);
    float au[R];
    mfl_q4k_rows<R, NB>((const block_q4_K *)U.p[slab], x4, shst[warp],
                        rowbase, nrows, lane, au);

    if (lane == 0) {
        float *yp = y + (size_t)slab * (size_t)nrows;
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) yp[rowbase + r] = mfl_silu(ag[r]) * au[r];
    }
}

/* ======================================= down + weighted accumulate, all ==== */

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q4k_down_kernel(const mfl_ptrs D, const float *__restrict__ xs,
                         float *__restrict__ out, const mfl_ptrs Wp,
                         int nslab, int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 shst[MFL_WARPS][R][NB][4];

    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < nslab; ++s) {
        float a[R];
        mfl_q4k_rows<R, NB>((const block_q4_K *)D.p[s],
                            reinterpret_cast<const float4 *>(xs + (size_t)s * (size_t)ncols),
                            shst[warp], rowbase, nrows, lane, a);
        const float w = ((const float *)Wp.p[s])[0];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q6k_down_kernel(const mfl_ptrs D, const float *__restrict__ xs,
                         float *__restrict__ out, const mfl_ptrs Wp,
                         int nslab, int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ __align__(16) float shst[MFL_WARPS][R][NB][16];

    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < nslab; ++s) {
        float a[R];
        mfl_q6k_rows<R, NB>((const block_q6_K *)D.p[s],
                            xs + (size_t)s * (size_t)ncols,
                            shst[warp], rowbase, nrows, lane, a);
        const float w = ((const float *)Wp.p[s])[0];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

/* =============================================================== launchers ==
 * R is clamped DOWN to an instantiated unroll (1, 2, 4, 8): a row's result does
 * not depend on R, so clamping is always correct.  NB = ncols / 256 must be
 * 1, 2, 4 or 8 -- every width this model has (2048 -> 8, 512 -> 2, 256 -> 1).
 * Anything else is a loud -1 and the caller keeps its per-expert path. */

static inline int mfl_pick_r(int R)
{
    if (R <= 0) return 8;
    return (R >= 8) ? 8 : ((R >= 4) ? 4 : ((R >= 2) ? 2 : 1));
}

template <int NB>
static inline int mfl_launch_swiglu(const mfl_ptrs &g, const mfl_ptrs &u,
                                    const float *x, float *y, int nslab,
                                    int nrows, int ncols, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int r = mfl_pick_r(R);
    const int gx = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    const dim3 grd(gx, nslab);
    switch (r) {
        case 1: mfl_q4k_swiglu_kernel<1, NB><<<grd, blk>>>(g, u, x4, y, nrows); return 0;
        case 2: mfl_q4k_swiglu_kernel<2, NB><<<grd, blk>>>(g, u, x4, y, nrows); return 0;
        case 4: mfl_q4k_swiglu_kernel<4, NB><<<grd, blk>>>(g, u, x4, y, nrows); return 0;
        default: mfl_q4k_swiglu_kernel<8, NB><<<grd, blk>>>(g, u, x4, y, nrows); return 0;
    }
}

template <int NB>
static inline int mfl_launch_down_q4k(const mfl_ptrs &d, const float *xs,
                                      float *out, const mfl_ptrs &w, int nslab,
                                      int nrows, int ncols, int accumulate, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const int r = mfl_pick_r(R);
    const int grd = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    switch (r) {
        case 1: mfl_q4k_down_kernel<1, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        case 2: mfl_q4k_down_kernel<2, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        case 4: mfl_q4k_down_kernel<4, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        default: mfl_q4k_down_kernel<8, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
    }
}

template <int NB>
static inline int mfl_launch_down_q6k(const mfl_ptrs &d, const float *xs,
                                      float *out, const mfl_ptrs &w, int nslab,
                                      int nrows, int ncols, int accumulate, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const int r = mfl_pick_r(R);
    const int grd = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    switch (r) {
        case 1: mfl_q6k_down_kernel<1, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        case 2: mfl_q6k_down_kernel<2, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        case 4: mfl_q6k_down_kernel<4, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
        default: mfl_q6k_down_kernel<8, NB><<<grd, blk>>>(d, xs, out, w, nslab, nrows, ncols, accumulate); return 0;
    }
}

static inline int mfl_nb_ok(int nb) { return nb == 1 || nb == 2 || nb == 4 || nb == 8; }

extern "C" int orn_moe_fused_swiglu(const mfl_ptrs *gsl, const mfl_ptrs *usl,
                                    int type, const float *x, float *y, int nslab,
                                    int nrows, int ncols, int rows_per_warp)
{
    if (!gsl || !usl || !x || !y || nslab <= 0 || nslab > MFL_MAX_SLAB ||
        nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0)
        return -1;
    if (type != 12) return -1;               /* only Q4_K has a fused gate/up */
    const int nb = ncols / QK_K;
    if (!mfl_nb_ok(nb)) return -1;
    switch (nb) {
        case 1: return mfl_launch_swiglu<1>(*gsl, *usl, x, y, nslab, nrows, ncols, rows_per_warp);
        case 2: return mfl_launch_swiglu<2>(*gsl, *usl, x, y, nslab, nrows, ncols, rows_per_warp);
        case 4: return mfl_launch_swiglu<4>(*gsl, *usl, x, y, nslab, nrows, ncols, rows_per_warp);
        default: return mfl_launch_swiglu<8>(*gsl, *usl, x, y, nslab, nrows, ncols, rows_per_warp);
    }
}

extern "C" int orn_moe_fused_down(const mfl_ptrs *dsl, int type, const float *xs,
                                  const mfl_ptrs *wsl, float *out, int nslab,
                                  int nrows, int ncols, int accumulate,
                                  int rows_per_warp)
{
    if (!dsl || !wsl || !xs || !out || nslab <= 0 || nslab > MFL_MAX_SLAB ||
        nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0)
        return -1;
    const int nb = ncols / QK_K;
    if (!mfl_nb_ok(nb)) return -1;
    if (type == 12) {
        switch (nb) {
            case 1: return mfl_launch_down_q4k<1>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            case 2: return mfl_launch_down_q4k<2>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            case 4: return mfl_launch_down_q4k<4>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            default: return mfl_launch_down_q4k<8>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
        }
    }
    if (type == 14) {
        switch (nb) {
            case 1: return mfl_launch_down_q6k<1>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            case 2: return mfl_launch_down_q6k<2>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            case 4: return mfl_launch_down_q6k<4>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
            default: return mfl_launch_down_q6k<8>(*dsl, xs, out, *wsl, nslab, nrows, ncols, accumulate, rows_per_warp);
        }
    }
    return -1;                                /* F32/F16 down: keep legacy path */
}

/* ================================================== G8b: device-side routing ==
 * WHY THE HOST IS NOT IN THIS LOOP ANY MORE
 * -----------------------------------------
 * The per-expert path needs to know WHICH experts to run before it can build a
 * slab pointer, so it read the top-8 ids back with a blocking cudaMemcpy -- 2 of
 * them per layer, 80 per token.  A blocking D2H on a busy card is a full
 * pipeline drain plus a driver round trip, and (worse for measurement) it also
 * means the host can never run ahead: every later launch is issued only after
 * the GPU has caught up.  That is what the G6 timers charge to "moe".
 *
 * The readback is unnecessary.  ffn_gate_inp is REPLICATED on both cards (that
 * is why it was replicated: to remove an exchange and any chance of a routing
 * disagreement), pn is bit-identical on both cards, and route_topk_kernel is
 * deterministic -- so each card derives the SAME top-8 from its own copy, with
 * no communication at all.  Each card then only has to know which of those ids
 * it serves (e & 1 == card), and that is a pure device-side derivation from
 * idx[]/wsel[], which already sit in that card's memory.
 *
 * mfl_dispatch_kernel turns (idx, wsel) into, per card,
 *   d_lo[s] = slab index inside this card's arena (= e >> 1)   s = 0..cnt-1
 *   d_w[s]  = that expert's normalised top-k weight
 *   d_cnt   = how many slabs
 * in ascending top-k order -- the order the weighted accumulate chains in -- so
 * the batched results are bit-identical to the host-selected ones.
 *
 * The *_ind kernels take (base, slab_bytes) + that device table instead of a
 * host pointer array.  Everything else is the same per-row math.
 */

__global__ void mfl_dispatch_kernel(const int32_t *__restrict__ idx,
                                    const float   *__restrict__ wsel, int k, int card,
                                    int nex_c, int *__restrict__ d_lo,
                                    float *__restrict__ d_w, int *__restrict__ d_cnt)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int s = 0;
    for (int i = 0; i < k; ++i) {
        const int e = idx[i];
        if (e < 0 || e >= 2 * nex_c) continue;     /* out of range: skip         */
        if ((e & 1) != card) continue;             /* the other card owns it     */
        const int lo = e >> 1;
        if (lo < 0 || lo >= nex_c) continue;
        if (s < MFL_MAX_SLAB) { d_lo[s] = lo; d_w[s] = wsel[i]; }
        s++;
    }
    d_cnt[0] = (s > MFL_MAX_SLAB) ? MFL_MAX_SLAB : s;
}

extern "C" int orn_moe_dispatch(const int32_t *idx, const float *wsel, int k, int card,
                                int nex_c, int *d_lo, float *d_w, int *d_cnt)
{
    if (!idx || !wsel || !d_lo || !d_w || !d_cnt) return -1;
    if (k <= 0 || k > MFL_MAX_SLAB || nex_c <= 0) return -1;
    mfl_dispatch_kernel<<<1, 32>>>(idx, wsel, k, card, nex_c, d_lo, d_w, d_cnt);
    return 0;
}

/* ---- gate + up + SwiGLU, slab addresses from the device table ------------- */

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q4k_swiglu_ind_kernel(const void *__restrict__ gbase, size_t gslab,
                               const void *__restrict__ ubase, size_t uslab,
                               const int *__restrict__ d_lo,
                               const int *__restrict__ d_cnt,
                               const float4 *__restrict__ x4,
                               float *__restrict__ y, int nrows)
{
    const int s = blockIdx.y;
    if (s >= d_cnt[0]) return;                     /* this card serves fewer     */

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    const int lo = d_lo[s];
    const block_q4_K *G = (const block_q4_K *)((const char *)gbase + (size_t)lo * gslab);
    const block_q4_K *U = (const block_q4_K *)((const char *)ubase + (size_t)lo * uslab);

    __shared__ float4 shst[MFL_WARPS][R][NB][4];

    float ag[R];
    mfl_q4k_rows<R, NB>(G, x4, shst[warp], rowbase, nrows, lane, ag);
    float au[R];
    mfl_q4k_rows<R, NB>(U, x4, shst[warp], rowbase, nrows, lane, au);

    if (lane == 0) {
        float *yp = y + (size_t)s * (size_t)nrows;
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) yp[rowbase + r] = mfl_silu(ag[r]) * au[r];
    }
}

/* ---- down + weighted accumulate, slab addresses from the device table ----- */

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q4k_down_ind_kernel(const void *__restrict__ dbase, size_t dslab,
                             const float *__restrict__ xs,
                             float *__restrict__ out,
                             const int *__restrict__ d_lo,
                             const float *__restrict__ d_w,
                             const int *__restrict__ d_cnt,
                             int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 shst[MFL_WARPS][R][NB][4];

    const int cnt = d_cnt[0];
    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < cnt; ++s) {
        const int lo = d_lo[s];
        const block_q4_K *D =
            (const block_q4_K *)((const char *)dbase + (size_t)lo * dslab);
        float a[R];
        mfl_q4k_rows<R, NB>(D,
                            reinterpret_cast<const float4 *>(xs + (size_t)s * (size_t)ncols),
                            shst[warp], rowbase, nrows, lane, a);
        const float w = d_w[s];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

template <int R, int NB>
__global__ __launch_bounds__(MFL_WARPS * 32, 2)
void mfl_q6k_down_ind_kernel(const void *__restrict__ dbase, size_t dslab,
                             const float *__restrict__ xs,
                             float *__restrict__ out,
                             const int *__restrict__ d_lo,
                             const float *__restrict__ d_w,
                             const int *__restrict__ d_cnt,
                             int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * MFL_WARPS + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ __align__(16) float shst[MFL_WARPS][R][NB][16];

    const int cnt = d_cnt[0];
    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < cnt; ++s) {
        const int lo = d_lo[s];
        const block_q6_K *D =
            (const block_q6_K *)((const char *)dbase + (size_t)lo * dslab);
        float a[R];
        mfl_q6k_rows<R, NB>(D, xs + (size_t)s * (size_t)ncols,
                            shst[warp], rowbase, nrows, lane, a);
        const float w = d_w[s];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

/* ---- launchers for the indirect variants ---------------------------------- */

template <int NB>
static inline int mfl_launch_swiglu_ind(const void *gbase, size_t gslab,
                                        const void *ubase, size_t uslab,
                                        const int *d_lo, const int *d_cnt,
                                        const float *x, float *y, int nslab,
                                        int nrows, int ncols, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int r = mfl_pick_r(R);
    const int gx = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    const dim3 grd(gx, nslab);
    switch (r) {
        case 1: mfl_q4k_swiglu_ind_kernel<1, NB><<<grd, blk>>>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x4, y, nrows); return 0;
        case 2: mfl_q4k_swiglu_ind_kernel<2, NB><<<grd, blk>>>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x4, y, nrows); return 0;
        case 4: mfl_q4k_swiglu_ind_kernel<4, NB><<<grd, blk>>>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x4, y, nrows); return 0;
        default: mfl_q4k_swiglu_ind_kernel<8, NB><<<grd, blk>>>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x4, y, nrows); return 0;
    }
}

template <int NB>
static inline int mfl_launch_down_ind_q4k(const void *dbase, size_t dslab,
                                          const float *xs, float *out,
                                          const int *d_lo, const float *d_w,
                                          const int *d_cnt, int nrows, int ncols,
                                          int accumulate, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const int r = mfl_pick_r(R);
    const int grd = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    switch (r) {
        case 1: mfl_q4k_down_ind_kernel<1, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        case 2: mfl_q4k_down_ind_kernel<2, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        case 4: mfl_q4k_down_ind_kernel<4, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        default: mfl_q4k_down_ind_kernel<8, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
    }
}

template <int NB>
static inline int mfl_launch_down_ind_q6k(const void *dbase, size_t dslab,
                                          const float *xs, float *out,
                                          const int *d_lo, const float *d_w,
                                          const int *d_cnt, int nrows, int ncols,
                                          int accumulate, int R)
{
    const dim3 blk(MFL_WARPS * 32);
    const int r = mfl_pick_r(R);
    const int grd = (nrows + r * MFL_WARPS - 1) / (r * MFL_WARPS);
    switch (r) {
        case 1: mfl_q6k_down_ind_kernel<1, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        case 2: mfl_q6k_down_ind_kernel<2, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        case 4: mfl_q6k_down_ind_kernel<4, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
        default: mfl_q6k_down_ind_kernel<8, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate); return 0;
    }
}

extern "C" int orn_moe_fused_swiglu_ind(const void *gbase, size_t gslab,
                                        const void *ubase, size_t uslab, int type,
                                        const int *d_lo, const int *d_cnt,
                                        const float *x, float *y, int nslab,
                                        int nrows, int ncols, int rows_per_warp)
{
    if (!gbase || !ubase || !d_lo || !d_cnt || !x || !y || type != 12) return -1;
    if (nslab <= 0 || nslab > MFL_MAX_SLAB || nrows <= 0 || ncols <= 0) return -1;
    const int nb = ncols / QK_K;
    if ((ncols % QK_K) != 0 || !mfl_nb_ok(nb)) return -1;
    switch (nb) {
        case 1: return mfl_launch_swiglu_ind<1>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x, y, nslab, nrows, ncols, rows_per_warp);
        case 2: return mfl_launch_swiglu_ind<2>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x, y, nslab, nrows, ncols, rows_per_warp);
        case 4: return mfl_launch_swiglu_ind<4>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x, y, nslab, nrows, ncols, rows_per_warp);
        default: return mfl_launch_swiglu_ind<8>(gbase, gslab, ubase, uslab, d_lo, d_cnt, x, y, nslab, nrows, ncols, rows_per_warp);
    }
}

extern "C" int orn_moe_fused_down_ind(const void *dbase, size_t dslab, int type,
                                      const float *xs, float *out,
                                      const int *d_lo, const float *d_w,
                                      const int *d_cnt, int nrows, int ncols,
                                      int accumulate, int rows_per_warp)
{
    if (!dbase || !d_lo || !d_w || !d_cnt || !xs || !out) return -1;
    if (nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0) return -1;
    const int nb = ncols / QK_K;
    if (!mfl_nb_ok(nb)) return -1;
    if (type == 12) {
        switch (nb) {
            case 1: return mfl_launch_down_ind_q4k<1>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            case 2: return mfl_launch_down_ind_q4k<2>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            case 4: return mfl_launch_down_ind_q4k<4>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            default: return mfl_launch_down_ind_q4k<8>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
        }
    }
    if (type == 14) {
        switch (nb) {
            case 1: return mfl_launch_down_ind_q6k<1>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            case 2: return mfl_launch_down_ind_q6k<2>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            case 4: return mfl_launch_down_ind_q6k<4>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
            default: return mfl_launch_down_ind_q6k<8>(dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows, ncols, accumulate, rows_per_warp);
        }
    }
    return -1;
}

/* ============================================ G13: weighted accumulate, device
 * table.  The legacy path's wacc adds ONE expert at a time, driven by a host
 * pointer into mwsel; with the device-side selection the weights live in d_w[].
 * This is the same fmaf chain in the same (slot-ascending) order -- the caller's
 * `out` was zeroed before, so `out[i] = fmaf(w0, x0, 0) -> ...` is what the old
 * per-expert `out += w*add` loop produced.  Association identical => the numbers
 * are identical; only who supplies the weight changes. */
__global__ void mfl_wacc_ind_kernel(float *__restrict__ out,
                                    const float *__restrict__ xs,
                                    const float *__restrict__ d_w,
                                    const int *__restrict__ d_cnt, int n)
{
    const int cnt = d_cnt[0];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float a = 0.f;
        for (int s = 0; s < cnt; ++s) a = fmaf(d_w[s], xs[(size_t)s * (size_t)n + i], a);
        out[i] = a;
    }
}

extern "C" int orn_moe_wacc_ind(float *out, const float *xs, const float *d_w,
                                const int *d_cnt, int n)
{
    if (!out || !xs || !d_w || !d_cnt || n <= 0) return -1;
    int g = (n + 255) / 256;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    mfl_wacc_ind_kernel<<<g, 256>>>(out, xs, d_w, d_cnt, n);
    return 0;
}


/* ================================================================ G27: WPB ===
 * G22 measured that the K-quant GEMV only moves when R and WPB move TOGETHER
 * (rows per block = R * WPB): 66.2 -> 76.5 tok/s on the delta-net projections.
 * The MoE expert chain's `_ind` kernels below were left at MFL_WARPS = 8 for the
 * same reason matvec.cu was: the constant sizes both the block and the static
 * scale stash, so "wpb = 2" is a different kernel, not a knob.
 *
 * SCOPE.  The three kernels in this section are the three `_ind` kernels above,
 * copied textually with ONE token changed -- `MFL_WARPS` -> `WPB` -- by
 * tmp/g27/gen.py, which asserts the substitution count.  The arithmetic, the
 * slab order, the d_lo[] addressing and the ascending-slot fmaf chain are
 * bit-for-bit the same statements: a row's result does not depend on how many
 * warps share the block, only on the order of the fmas inside the row, which is
 * unchanged.  The ORIGINAL kernels and the two ORIGINAL entry points are not
 * edited, so the `--moe-fused` (devroute) path keeps calling exactly the code
 * it calls today.
 *
 * SERVED SET: wpb {1,2,4} x r {1,2,4,8} x nb {2,4,8}; wpb == 8 forwards to the
 * original function.  smem = WPB*R*NB*64 B <= 4*8*8*64 = 16 KB.
 */

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void mfl_q4k_swiglu_ind_w_kernel(const void *__restrict__ gbase, size_t gslab,
                               const void *__restrict__ ubase, size_t uslab,
                               const int *__restrict__ d_lo,
                               const int *__restrict__ d_cnt,
                               const float4 *__restrict__ x4,
                               float *__restrict__ y, int nrows)
{
    const int s = blockIdx.y;
    if (s >= d_cnt[0]) return;                     /* this card serves fewer     */

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    const int lo = d_lo[s];
    const block_q4_K *G = (const block_q4_K *)((const char *)gbase + (size_t)lo * gslab);
    const block_q4_K *U = (const block_q4_K *)((const char *)ubase + (size_t)lo * uslab);

    __shared__ float4 shst[WPB][R][NB][4];

    float ag[R];
    mfl_q4k_rows<R, NB>(G, x4, shst[warp], rowbase, nrows, lane, ag);
    float au[R];
    mfl_q4k_rows<R, NB>(U, x4, shst[warp], rowbase, nrows, lane, au);

    if (lane == 0) {
        float *yp = y + (size_t)s * (size_t)nrows;
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) yp[rowbase + r] = mfl_silu(ag[r]) * au[r];
    }
}

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void mfl_q4k_down_ind_w_kernel(const void *__restrict__ dbase, size_t dslab,
                             const float *__restrict__ xs,
                             float *__restrict__ out,
                             const int *__restrict__ d_lo,
                             const float *__restrict__ d_w,
                             const int *__restrict__ d_cnt,
                             int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 shst[WPB][R][NB][4];

    const int cnt = d_cnt[0];
    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < cnt; ++s) {
        const int lo = d_lo[s];
        const block_q4_K *D =
            (const block_q4_K *)((const char *)dbase + (size_t)lo * dslab);
        float a[R];
        mfl_q4k_rows<R, NB>(D,
                            reinterpret_cast<const float4 *>(xs + (size_t)s * (size_t)ncols),
                            shst[warp], rowbase, nrows, lane, a);
        const float w = d_w[s];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

template <int WPB, int R, int NB>
__global__ __launch_bounds__(WPB * 32, 2)
void mfl_q6k_down_ind_w_kernel(const void *__restrict__ dbase, size_t dslab,
                             const float *__restrict__ xs,
                             float *__restrict__ out,
                             const int *__restrict__ d_lo,
                             const float *__restrict__ d_w,
                             const int *__restrict__ d_cnt,
                             int nrows, int ncols, int accumulate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ __align__(16) float shst[WPB][R][NB][16];

    const int cnt = d_cnt[0];
    float o[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        o[r] = (accumulate && rowbase + r < nrows) ? out[rowbase + r] : 0.f;

    for (int s = 0; s < cnt; ++s) {
        const int lo = d_lo[s];
        const block_q6_K *D =
            (const block_q6_K *)((const char *)dbase + (size_t)lo * dslab);
        float a[R];
        mfl_q6k_rows<R, NB>(D, xs + (size_t)s * (size_t)ncols,
                            shst[warp], rowbase, nrows, lane, a);
        const float w = d_w[s];
#pragma unroll
        for (int r = 0; r < R; ++r) o[r] = fmaf(w, a[r], o[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (rowbase + r < nrows) out[rowbase + r] = o[r];
    }
}

template <int NB, int R, int WPB>
static inline int mfl_launch_swiglu_ind_w(const void *gbase, size_t gslab,
                                          const void *ubase, size_t uslab,
                                          const int *d_lo, const int *d_cnt,
                                          const float *x, float *y, int nslab,
                                          int nrows)
{
    const dim3 blk(WPB * 32);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int gx = (nrows + R * WPB - 1) / (R * WPB);
    const dim3 grd(gx, nslab);
    mfl_q4k_swiglu_ind_w_kernel<WPB, R, NB><<<grd, blk>>>(gbase, gslab, ubase, uslab,
                                                          d_lo, d_cnt, x4, y, nrows);
    return 0;
}

template <int NB, int R, int WPB>
static inline int mfl_launch_down_ind_w_q4k(const void *dbase, size_t dslab,
                                            const float *xs, float *out,
                                            const int *d_lo, const float *d_w,
                                            const int *d_cnt, int nrows, int ncols,
                                            int accumulate)
{
    const dim3 blk(WPB * 32);
    const int grd = (nrows + R * WPB - 1) / (R * WPB);
    mfl_q4k_down_ind_w_kernel<WPB, R, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo,
                                                        d_w, d_cnt, nrows, ncols,
                                                        accumulate);
    return 0;
}

template <int NB, int R, int WPB>
static inline int mfl_launch_down_ind_w_q6k(const void *dbase, size_t dslab,
                                            const float *xs, float *out,
                                            const int *d_lo, const float *d_w,
                                            const int *d_cnt, int nrows, int ncols,
                                            int accumulate)
{
    const dim3 blk(WPB * 32);
    const int grd = (nrows + R * WPB - 1) / (R * WPB);
    mfl_q6k_down_ind_w_kernel<WPB, R, NB><<<grd, blk>>>(dbase, dslab, xs, out, d_lo,
                                                        d_w, d_cnt, nrows, ncols,
                                                        accumulate);
    return 0;
}

#define MFL_G27_R_DISPATCH(FN, NBV, WP, args)                                 \
    switch (r) {                                                              \
        case 1: return FN<NBV, 1, WP> args;                                   \
        case 2: return FN<NBV, 2, WP> args;                                   \
        case 4: return FN<NBV, 4, WP> args;                                   \
        default: return FN<NBV, 8, WP> args;                                  \
    }

#define MFL_G27_NB_DISPATCH(FN, WP, args)                                     \
    switch (nb) {                                                             \
        case 2: MFL_G27_R_DISPATCH(FN, 2, WP, args)                           \
        case 4: MFL_G27_R_DISPATCH(FN, 4, WP, args)                           \
        default: MFL_G27_R_DISPATCH(FN, 8, WP, args)                          \
    }

#define MFL_G27_WPB_DISPATCH(FN, args)                                        \
    switch (wpb) {                                                            \
        case 1: MFL_G27_NB_DISPATCH(FN, 1, args)                              \
        case 2: MFL_G27_NB_DISPATCH(FN, 2, args)                              \
        default: MFL_G27_NB_DISPATCH(FN, 4, args)                             \
    }

/* one line when a geometry is outside the G27 set -- it never rounds silently */
static inline void mfl_g27_refuse(const char *step, int nb, int r, int wpb)
{
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "MOE_W|step=%s|geometry (nb=%d r=%d wpb=%d) is not in the G27"
                    " instantiated set nb{2,4,8} x r{1,2,4,8} x wpb{1,2,4}"
                    " -- using the production MFL_WARPS=%d kernel\n",
            step, nb, r, wpb, MFL_WARPS);
}

/* WPB-aware twins of orn_moe_fused_swiglu_ind / orn_moe_fused_down_ind.
 * SAME arguments plus `warps_per_block`; wpb <= 0 or 8 forwards to the original
 * function before any new code runs. */
extern "C" int orn_moe_fused_swiglu_ind_w(const void *gbase, size_t gslab,
                                          const void *ubase, size_t uslab, int type,
                                          const int *d_lo, const int *d_cnt,
                                          const float *x, float *y, int nslab,
                                          int nrows, int ncols, int rows_per_warp,
                                          int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = MFL_WARPS;
    if (wpb == MFL_WARPS)
        return orn_moe_fused_swiglu_ind(gbase, gslab, ubase, uslab, type, d_lo,
                                        d_cnt, x, y, nslab, nrows, ncols,
                                        rows_per_warp);
    const int nb = (ncols > 0) ? ncols / QK_K : 0;
    if (!gbase || !ubase || !d_lo || !d_cnt || !x || !y || type != 12 ||
        nslab <= 0 || nslab > MFL_MAX_SLAB || nrows <= 0 || ncols <= 0 ||
        (ncols % QK_K) != 0 || (nb != 2 && nb != 4 && nb != 8) ||
        (wpb != 1 && wpb != 2 && wpb != 4)) {
        mfl_g27_refuse("moe_x_gate", nb, rows_per_warp, wpb);
        return orn_moe_fused_swiglu_ind(gbase, gslab, ubase, uslab, type, d_lo,
                                        d_cnt, x, y, nslab, nrows, ncols,
                                        rows_per_warp);
    }
    const int r = mfl_pick_r(rows_per_warp);
    MFL_G27_WPB_DISPATCH(mfl_launch_swiglu_ind_w,
                         (gbase, gslab, ubase, uslab, d_lo, d_cnt, x, y, nslab, nrows))
}

extern "C" int orn_moe_fused_down_ind_w(const void *dbase, size_t dslab, int type,
                                        const float *xs, float *out,
                                        const int *d_lo, const float *d_w,
                                        const int *d_cnt, int nrows, int ncols,
                                        int accumulate, int rows_per_warp,
                                        int warps_per_block)
{
    int wpb = warps_per_block;
    if (wpb <= 0) wpb = MFL_WARPS;
    if (wpb == MFL_WARPS)
        return orn_moe_fused_down_ind(dbase, dslab, type, xs, out, d_lo, d_w,
                                      d_cnt, nrows, ncols, accumulate,
                                      rows_per_warp);
    const int nb = (ncols > 0) ? ncols / QK_K : 0;
    if (!dbase || !d_lo || !d_w || !d_cnt || !xs || !out ||
        nrows <= 0 || ncols <= 0 || (ncols % QK_K) != 0 ||
        (type != 12 && type != 14) || (nb != 2 && nb != 4 && nb != 8) ||
        (wpb != 1 && wpb != 2 && wpb != 4)) {
        mfl_g27_refuse("moe_x_down", nb, rows_per_warp, wpb);
        return orn_moe_fused_down_ind(dbase, dslab, type, xs, out, d_lo, d_w,
                                      d_cnt, nrows, ncols, accumulate,
                                      rows_per_warp);
    }
    const int r = mfl_pick_r(rows_per_warp);
    if (type == 12) {
        MFL_G27_WPB_DISPATCH(mfl_launch_down_ind_w_q4k,
                             (dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows,
                              ncols, accumulate))
    }
    MFL_G27_WPB_DISPATCH(mfl_launch_down_ind_w_q6k,
                         (dbase, dslab, xs, out, d_lo, d_w, d_cnt, nrows,
                          ncols, accumulate))
}
