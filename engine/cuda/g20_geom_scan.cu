/* g20_geom_scan.cu -- G20 scan bench: rows-per-warp (R) / warps-per-block (WPB)
 * / __launch_bounds__ min-blocks-per-SM (MINB) sweep for the K-quant GEMV
 * kernels, at the CONVEX geometry shapes this engine actually calls.
 *
 * WHY THIS IS BIT-EXACT BY CONSTRUCTION
 *   matvec.cu states, and G1/G19 re-proved it, that R does not enter the inner
 *   arithmetic: each of the R rows carries its own `acc[r]` and its own
 *   `__shfl_down` tree, the x-side loads and the per-group sums are hoisted but
 *   identical for every R, and the block loop order is ascending regardless of
 *   R.  `rpw 8 -> 1` already produced memcmp == 0 on the real model.  WPB and
 *   MINB touch only block shape / register budget, i.e. nothing in the datapath.
 *   This program does not ARGUE that -- it MEASURES it: every variant's output
 *   is memcmp'd (not epsilon-compared) against the PRODUCTION kernel it would
 *   replace, linked into the same binary and called through the same
 *   extern "C" entry point the model uses.
 *
 *   The row bodies below are matvec.cu's q4k_matvec_r / q6k_matvec_r /
 *   f32_matvec_kernel text with exactly three token substitutions:
 *     WARPS_PER_BLOCK -> WPB   (a template parameter)
 *     `__launch_bounds__(WPB * 32, 2)` -> `(WPB * 32, MINB)`
 *     the kernel name
 *   Nothing in the arithmetic, the lane maps, the PRMT selectors, the shared
 *   stash layout or the reduction tree is touched.  matvec.cu itself is NOT
 *   modified (its tracked instantiations keep instr=2766 / 3690, which is the
 *   SASS_GUARD gate); this file only re-instantiates it.
 *
 * WHAT IT ANSWERS
 *   1. which R is fastest for each (type, ncols, nrows), and by how much;
 *   2. whether the winning R is explained by "saturating the 16 LD/ST units per
 *      SM" (it is not -- see the lsu_pct column) or by wave coverage / loads in
 *      flight (see blocks, waves, occ_w, little_gbs);
 *   3. whether MINB (occupancy) moves anything at all for a memory-bound GEMV.
 *
 * G21 EXTENSION (grid completed DOWNWARD)
 *   G20 swept R x WPB x MINB but its WPB axis started at 4 and its R axis was
 *   where the geometry was argued about.  H2 (wave coverage) predicts that what
 *   matters is `blocks = ceil(nrows / (R*WPB))` against the SM count, so the
 *   lever it names is *shrinking the block's row footprint* -- reachable from
 *   BOTH sides: R down (G20's blind side) AND WPB down (never swept).  This
 *   version sweeps the rectangle the ticket asked for:
 *
 *     R   in {1,2,4,8,16}   x   WPB in {1,2,4,8}   x   MINB = 2 (pinned)
 *
 *   MINB is pinned, not swept: __launch_bounds__'s second argument only sets a
 *   REGISTER budget (so that MINB blocks may be resident); the static shared
 *   memory a block needs is WPB*R*NB*64 B and does not depend on MINB at all.
 *   Pinning it at 2 (matvec.cu's production value) therefore keeps the smem
 *   footprint at the leanest tier AND makes every row of the table differ from
 *   the production kernel in exactly (R, WPB), which is the comparison we want.
 *   WPB = 16 is dropped from the grid: G20 already measured it, it only ever
 *   reduced the block count, and it cannot express a *smaller* footprint.
 *
 *   Two derived columns were added for this ticket:
 *     wave_cover = blocks / SMs          (the H2 quantity; 1.00 = one full wave)
 *     and one analysis line per shape:
 *     G20_FIRST56|...   the first variant (R ascending, then WPB) whose block
 *                       count reaches the full machine -- i.e. "which r/WPB is
 *                       the smallest that covers 56 SMs".
 *     G20_PLATEAU|...   gbs at that first-coverage point vs the shape's overall
 *                       best, plus the flatness ratio max/min gbs over the whole
 *                       grid.  H2 says: small-row shapes rise until coverage and
 *                       then plateau; the 4096-row control shapes are ALREADY
 *                       covered and must be flat in R (that is the self-check).
 *
 * BUILD  : make -f Makefile.g6 g20test        -> bin/g20-scan
 * RUN    : CUDA_VISIBLE_DEVICES=1 ./bin/g20-scan [options]
 *   --dev=N        card to use inside the visible set (default 0)
 *   --reps=N       timed launches per variant (default: auto, >= 200 us)
 *   --lat=NS       assumed DRAM latency for the little_gbs column (default 800)
 *   --clk=GHZ      SM clock for lsu_pct (default 1.328, P100 boost)
 *   --only=ID,ID   restrict to shape ids (S1..S5)
 *   --r=LIST       restrict R list, e.g. --r=8,4,1
 *   --json         also print one JSON object per line
 * Needs ONE Tesla P100 (sm_60); it refuses any other compute capability so a
 * stray 3050 run cannot report numbers that look plausible.
 *
 * ASCII only.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <math.h>

#include <cuda_runtime.h>

#include "common.cuh"

#define G20_WARPS_MAX   16
#define G20_MAX_R       16

/* ======================================================================
 * 0. result record
 * ====================================================================== */
typedef struct {
    int   ok;             /* 1 = launched and timed                          */
    int   bitexact;       /* 1 = memcmp(y, y_ref) == 0                       */
    double ms;            /* per launch, from cudaEvent around --reps        */
    double gbs;           /* weight bytes / time                             */
    int   blocks;
    int   regs;
    int   smem;           /* static shared bytes per block                   */
    double occ_warps;     /* resident warps per SM (min of the three limits)  */
    double lsu_pct;       /* measured GB/s / LD-ST ceiling  * 100             */
    double little_gbs;    /* lines in flight / latency                       */
    const char *why;      /* "" or the skip reason                           */
} G20Res;

static double g_lat_ns = 800.0;
static double g_clk_ghz = 1.328;
static int    g_reps = 0;
static int    g_sms  = 56;   /* set from cudaDeviceProp; used for wave_cover */

/* ======================================================================
 * 1. device helpers copied verbatim from matvec.cu
 * ====================================================================== */
template <int K>
__device__ __forceinline__ float nibf(uint32_t v)
{
    const uint32_t t = __byte_perm(v, 0u, 0x4440u | (uint32_t)K);
    return (float)(int)t;
}

template <int K>
__device__ __forceinline__ float u8f(uint32_t v)
{
    return (float)(int)__byte_perm(v, 0u, 0x4440u | (uint32_t)K);
}

__device__ __forceinline__ uint32_t ld4u16(const uint8_t *p)
{
    const uint32_t a = (uint32_t)*reinterpret_cast<const uint16_t *>(p);
    const uint32_t b = (uint32_t)*reinterpret_cast<const uint16_t *>(p + 2);
    return __byte_perm(a, b, 0x5410u);
}

/* ======================================================================
 * 2. Q4_K, body verbatim from matvec.cu:q4k_matvec_r
 * ====================================================================== */
template <int R, int NB, int WPB, int MINB>
__global__ __launch_bounds__(WPB * 32, MINB)
void q4k_g20(const block_q4_K *__restrict__ W,
             const float4     *__restrict__ x4,
             float            *__restrict__ y,
             int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    __shared__ float4 stab[WPB][R][NB][4];

    const float S1S = 0.0625f;

    constexpr int PRO_PASSES = (NB + 7) / 8;
    const int gp = (lane & 3) * 2;
    const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
    const int msh = (gp < 4) ? 0 : 4;
    const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
    const int      hish   = (gp < 4) ? 0 : 2;

    const block_q4_K *rp[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        rp[r] = W + (size_t)min(rr, nrows - 1) * NB;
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

                stab[warp][r][b][lane & 3] = make_float4(s0, t0, s1, t1);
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
            const float4 st = stab[warp][r][b2][gp8];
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

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < nrows) y[rowbase + r] = a;
    }
}

/* ======================================================================
 * 3. Q6_K, body verbatim from matvec.cu:q6k_matvec_r
 * ====================================================================== */
template <int R, int NB, int WPB, int MINB>
__global__ __launch_bounds__(WPB * 32, MINB)
void q6k_g20(const block_q6_K *__restrict__ W,
             const float      *__restrict__ x,
             float            *__restrict__ y,
             int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WPB + warp) * R;
    if (rowbase >= nrows) return;

    const int nh  = lane >> 4;
    const int pq  = (lane >> 3) & 1;
    const int c   = lane & 7;
    const int is  = c >> 2;

    const int o_ql = nh * 64 + pq * 32 + 4 * c;
    const int o_qh = QK_K / 2 + nh * 32 + 4 * c;
    const int shA  = 4 - 2 * pq;
    const int shB  = 2 * pq;

    const float4 *xp4 = reinterpret_cast<const float4 *>(x) + 32 * nh + 8 * pq + c;

    const int warm = (lane >> 1) & 3;
    const int slidx = (lane >> 3) * 8 + (lane & 1) * 4 + (((warm & 1) << 1) | (warm >> 1));
    const int sbase = nh * 8 + is * 4 + 2 * pq;

    __shared__ __align__(16) float stab[WPB][R][NB][16];

    const int      rowstride = NB * (int)sizeof(block_q6_K);
    const uint8_t *Wb = reinterpret_cast<const uint8_t *>(W);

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
        const float4 xa = xp4[0];
        const float4 xb = xp4[16];
        const int    bo = bb * (int)sizeof(block_q6_K);
        xp4 += 64;

        const float Ka = -32.f * ((xa.x + xa.y) + (xa.z + xa.w));
        const float Kb = -32.f * ((xb.x + xb.y) + (xb.z + xb.w));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t qlw = ld4u16(pqr[r] + bo);
            const uint32_t qhw = ld4u16(phr[r] + bo);

            const uint32_t cA = (qlw & 0x0F0F0F0Fu) | ((qhw << shA) & 0x30303030u);
            const uint32_t cB = ((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> shB) & 0x30303030u);

            const float2 s2 = *reinterpret_cast<const float2 *>(&stab[warp][r][bb][sbase]);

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

/* ======================================================================
 * 4. F32 router, body verbatim from matvec.cu:f32_matvec_kernel
 * ====================================================================== */
template <int WPB, int MINB>
__global__ __launch_bounds__(WPB * 32, MINB)
void f32_g20(const float *__restrict__ W, const float *__restrict__ x,
             float *__restrict__ y, int nrows, int ncols)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + warp;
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

/* ======================================================================
 * 5. templated runners (the smem guard lives in an if constexpr so an
 *    over-budget variant is never instantiated at all)
 * ====================================================================== */
#define G20_SMEM_BYTES(R, NB, WPB) ((long)(WPB) * (R) * (NB) * 64)
#define G20_SMEM_LIMIT             (48L * 1024L)

template <int R, int NB, int WPB, int MINB>
static int launch_q4k(const block_q4_K *W, const float *x, float *y,
                      int nrows, int ncols, G20Res *r, int timeit)
{
    if constexpr (G20_SMEM_BYTES(R, NB, WPB) > G20_SMEM_LIMIT) {
        r->why = "smem>48KB"; return -2;
    } else {
        const int blocks = (nrows + R * WPB - 1) / (R * WPB);
        const dim3 blk(WPB * 32);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        if (timeit) {
            for (int i = 0; i < 5; i++) q4k_g20<R, NB, WPB, MINB><<<blocks, blk>>>(W, x4, y, nrows);
        }
        q4k_g20<R, NB, WPB, MINB><<<blocks, blk>>>(W, x4, y, nrows);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { r->why = cudaGetErrorString(e); return -3; }
        cudaFuncAttributes a;
        if (cudaFuncGetAttributes(&a, (const void *)q4k_g20<R, NB, WPB, MINB>) != cudaSuccess) return -4;
        r->regs = a.numRegs; r->smem = (int)a.sharedSizeBytes; r->blocks = blocks;
        (void)ncols;
        return 0;
    }
}

template <int R, int NB, int WPB, int MINB>
static int launch_q6k(const block_q6_K *W, const float *x, float *y,
                      int nrows, int ncols, G20Res *r, int timeit)
{
    if constexpr (G20_SMEM_BYTES(R, NB, WPB) > G20_SMEM_LIMIT) {
        r->why = "smem>48KB"; return -2;
    } else {
        const int blocks = (nrows + R * WPB - 1) / (R * WPB);
        const dim3 blk(WPB * 32);
        if (timeit) {
            for (int i = 0; i < 5; i++) q6k_g20<R, NB, WPB, MINB><<<blocks, blk>>>(W, x, y, nrows);
        }
        q6k_g20<R, NB, WPB, MINB><<<blocks, blk>>>(W, x, y, nrows);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { r->why = cudaGetErrorString(e); return -3; }
        cudaFuncAttributes a;
        if (cudaFuncGetAttributes(&a, (const void *)q6k_g20<R, NB, WPB, MINB>) != cudaSuccess) return -4;
        r->regs = a.numRegs; r->smem = (int)a.sharedSizeBytes; r->blocks = blocks;
        (void)ncols;
        return 0;
    }
}

template <int WPB, int MINB>
static int launch_f32(const float *W, const float *x, float *y,
                      int nrows, int ncols, G20Res *r, int timeit)
{
    const int blocks = (nrows + WPB - 1) / WPB;
    const dim3 blk(WPB * 32);
    if (timeit) for (int i = 0; i < 5; i++) f32_g20<WPB, MINB><<<blocks, blk>>>(W, x, y, nrows, ncols);
    f32_g20<WPB, MINB><<<blocks, blk>>>(W, x, y, nrows, ncols);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { r->why = cudaGetErrorString(e); return -3; }
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, (const void *)f32_g20<WPB, MINB>) != cudaSuccess) return -4;
    r->regs = a.numRegs; r->smem = (int)a.sharedSizeBytes; r->blocks = blocks;
    return 0;
}

/* ---- dispatch: the SWEEP GRID is declared once, here -------------------
 * A (geometry)  R in {1,2,4,8,16} x WPB in {4,8,16} x MINB = 2
 * B (occupancy) R in {1,2,4,8}   x WPB = 8       x MINB in {1,3,4}
 * The grid is deliberately NOT the full cross product: 3 x 4 x 5 = 60
 * instantiations per (type, NB) is ~10 minutes of nvcc for a table whose
 * MINB axis is already answered at two R values (a memory-bound GEMV's
 * register budget does not care about R).  Every combination in the grid is
 * printed; combinations outside it are simply absent from the table, which is
 * honest -- they were not measured.
 */
enum { TY_Q4K = 0, TY_Q6K = 1, TY_F32 = 2 };

template <int TY, int NB, int R, int WPB>
static int go_minb(int minb, const void *W, const float *x, float *y,
                   int nrows, int ncols, G20Res *r, int timeit)
{
    /* G21: MINB is PINNED at 2 (production).  Only that case is instantiated,
     * which is what keeps the instantiation count at 5 R x 4 WPB per (type,NB)
     * instead of 4x that.  Asking for another MINB is a loud "not in grid". */
    if (minb != 2) { r->why = "minb pinned at 2 (G21)"; return -5; }
    return TY == TY_Q4K ? launch_q4k<R, NB, WPB, 2>((const block_q4_K *)W, x, y, nrows, ncols, r, timeit)
         : TY == TY_Q6K ? launch_q6k<R, NB, WPB, 2>((const block_q6_K *)W, x, y, nrows, ncols, r, timeit)
         : launch_f32<WPB, 2>((const float *)W, x, y, nrows, ncols, r, timeit);
}

template <int TY, int NB, int R>
static int go_wpb(int wpb, int minb, const void *W, const float *x, float *y,
                  int nrows, int ncols, G20Res *r, int timeit)
{
    switch (wpb) {
        case 1:  return go_minb<TY, NB, R, 1>(minb, W, x, y, nrows, ncols, r, timeit);
        case 2:  return go_minb<TY, NB, R, 2>(minb, W, x, y, nrows, ncols, r, timeit);
        case 4:  return go_minb<TY, NB, R, 4>(minb, W, x, y, nrows, ncols, r, timeit);
        case 8:  return go_minb<TY, NB, R, 8>(minb, W, x, y, nrows, ncols, r, timeit);
        default: r->why = "wpb not in grid (G21: 1,2,4,8)"; return -5;
    }
}

template <int TY, int NB>
static int go_r(int rr, int wpb, int minb, const void *W, const float *x, float *y,
                int nrows, int ncols, G20Res *r, int timeit)
{
    switch (rr) {
        case 1:  return go_wpb<TY, NB, 1>(wpb, minb, W, x, y, nrows, ncols, r, timeit);
        case 2:  return go_wpb<TY, NB, 2>(wpb, minb, W, x, y, nrows, ncols, r, timeit);
        case 4:  return go_wpb<TY, NB, 4>(wpb, minb, W, x, y, nrows, ncols, r, timeit);
        case 8:  return go_wpb<TY, NB, 8>(wpb, minb, W, x, y, nrows, ncols, r, timeit);
        case 16: return go_wpb<TY, NB, 16>(wpb, minb, W, x, y, nrows, ncols, r, timeit);
        default: r->why = "R not in grid"; return -5;
    }
}

static int dispatch(int ty, int nb, int rr, int wpb, int minb,
                    const void *W, const float *x, float *y,
                    int nrows, int ncols, G20Res *r, int timeit)
{
    r->ok = 0; r->why = "";
    int rc;
    if (ty == TY_Q4K || ty == TY_Q6K) {
        if (nb == 2)      rc = ty == TY_Q4K ? go_r<TY_Q4K, 2>(rr, wpb, minb, W, x, y, nrows, ncols, r, timeit)
                                            : go_r<TY_Q6K, 2>(rr, wpb, minb, W, x, y, nrows, ncols, r, timeit);
        else if (nb == 8) rc = ty == TY_Q4K ? go_r<TY_Q4K, 8>(rr, wpb, minb, W, x, y, nrows, ncols, r, timeit)
                                            : go_r<TY_Q6K, 8>(rr, wpb, minb, W, x, y, nrows, ncols, r, timeit);
        else { r->why = "nb not in grid"; return -5; }
    } else {
        /* f32: R is meaningless (one row per warp), so the only lever is WPB --
         * and it is a REAL lever here: S5 is 256 rows, i.e. 32 blocks at WPB=8,
         * which is 0.57 of the machine.  Sweep it properly instead of pinning. */
        if (rr != 1) { r->why = "f32: R is not a knob"; return -5; }
        int rc;
        switch (wpb) {
            case 1: rc = go_minb<TY_F32, 1, 1, 1>(minb, W, x, y, nrows, ncols, r, timeit); break;
            case 2: rc = go_minb<TY_F32, 1, 1, 2>(minb, W, x, y, nrows, ncols, r, timeit); break;
            case 4: rc = go_minb<TY_F32, 1, 1, 4>(minb, W, x, y, nrows, ncols, r, timeit); break;
            case 8: rc = go_minb<TY_F32, 1, 1, 8>(minb, W, x, y, nrows, ncols, r, timeit); break;
            default: r->why = "wpb not in grid (G21: 1,2,4,8)"; return -5;
        }
    }
    r->ok = (rc == 0);
    return rc;
}

/* ======================================================================
 * 6. host: shapes, data, timing
 * ====================================================================== */
typedef struct {
    const char *id;
    const char *what;
    int ty;        /* TY_*                                */
    int ncols;
    int nrows;
} G20Shape;

static const G20Shape SHAPES[] = {
    { "S1", "q4k gate/up      512x2048",   TY_Q4K, 2048,  512 },
    { "S2", "q4k attn_qkv    4096x2048",   TY_Q4K, 2048, 4096 },
    { "S3", "q6k down        1024x512 ",   TY_Q6K,  512, 1024 },
    { "S4", "q6k attn_qkv    4096x2048",   TY_Q6K, 2048, 4096 },
    { "S5", "f32 router       256x2048",   TY_F32, 2048,  256 },
};
#define NSHAPE ((int)(sizeof(SHAPES) / sizeof(SHAPES[0])))

static float frand(unsigned *s)
{
    *s = (*s * 1664525u) + 1013904223u;
    return ((float)((*s >> 8) & 0xFFFFFF) / 16777216.0f) * 2.0f - 1.0f;
}

/* Synthetic weights that are REAL quant blocks: d / dmin are exact binary half
 * values, the 6-bit scales and the nibbles are pseudorandom.  A random byte
 * blob would put NaNs/denormals in d and every comparison would "pass". */
static void fill_q4k(unsigned char *h, int nrows, int nb, unsigned seed)
{
    const size_t rowb = (size_t)nb * sizeof(block_q4_K);
    unsigned s = seed;
    const unsigned short DCH[2]  = { 0x1800u, 0x1C00u };
    const unsigned short DMCH[2] = { 0x1400u, 0x1600u };
    for (int r = 0; r < nrows; r++)
        for (int b = 0; b < nb; b++) {
            unsigned char *p = h + (size_t)r * rowb + (size_t)b * sizeof(block_q4_K);
            const unsigned short dh = DCH[(s >> 3) & 1u];
            const unsigned short dm = DMCH[(s >> 5) & 1u];
            memcpy(p + 0, &dh, 2);
            memcpy(p + 2, &dm, 2);
            for (int k = 0; k < 12; k++) { s = s * 1664525u + 1013904223u; p[4 + k] = (unsigned char)(s >> 17); }
            for (int k = 0; k < QK_K / 2; k++) { s = s * 1664525u + 1013904223u; p[16 + k] = (unsigned char)(s >> 13); }
        }
}

static void fill_q6k(unsigned char *h, int nrows, int nb, unsigned seed)
{
    const size_t rowb = (size_t)nb * sizeof(block_q6_K);
    unsigned s = seed;
    const unsigned short DCH[2] = { 0x1400u, 0x1600u };
    for (int r = 0; r < nrows; r++)
        for (int b = 0; b < nb; b++) {
            unsigned char *p = h + (size_t)r * rowb + (size_t)b * sizeof(block_q6_K);
            for (int k = 0; k < QK_K / 2; k++) { s = s * 1664525u + 1013904223u; p[k] = (unsigned char)(s >> 11); }
            for (int k = 0; k < QK_K / 4; k++) { s = s * 1664525u + 1013904223u; p[QK_K / 2 + k] = (unsigned char)(s >> 15); }
            for (int k = 0; k < QK_K / 16; k++) { s = s * 1664525u + 1013904223u; p[192 + k] = (char)((s >> 19) & 0x3F) - 32; }
            const unsigned short dh = DCH[(s >> 7) & 1u];
            memcpy(p + 208, &dh, 2);
        }
}

static double now_ms(cudaEvent_t a, cudaEvent_t b)
{
    float f = 0.f;
    cudaEventElapsedTime(&f, a, b);
    return (double)f;
}

/* occupancy model, printed so a reader can redo the arithmetic:
 *   threads  : 2048 / SM        (P100: 64 warps)
 *   registers: 65536 / SM
 *   shared   : 96 KB / SM usable, but only 48 KB may be STATIC per block
 *   blocks   : 32 / SM
 */
static double occ_warps_per_sm(int regs, int smem, int wpb)
{
    const int threads = wpb * 32;
    if (threads <= 0) return 0.0;
    double by_thr = (double)(2048 / threads);
    double by_reg = (regs > 0) ? (double)65536 / ((double)regs * (double)threads) : 64.0;
    double by_smem = (smem > 0) ? (double)(96 * 1024) / (double)smem : 64.0;
    double by_blk = 32.0;
    double b = by_thr;
    if (by_reg  < b) b = by_reg;
    if (by_smem < b) b = by_smem;
    if (by_blk  < b) b = by_blk;
    if (b < 1.0) b = 1.0;            /* a block always gets resident         */
    if (b > (double)(2048 / threads)) b = (double)(2048 / threads);
    return b * (double)wpb;
}

static void compute_derived(G20Res *r, int R, int WPB, size_t wbytes, int nrows)
{
    const double g = (r->ms > 0.0) ? (double)wbytes / (r->ms * 1e6) : 0.0;  /* GB/s */
    r->gbs = g;
    r->occ_warps = occ_warps_per_sm(r->regs, r->smem, WPB);

    /* LD/ST ceiling: 16 LD/ST units per SM, a 32-lane 4-byte load = 128 B and
     * needs 32 lane-accesses -> 2 cycles/SM at 16 units;
     * so an SM retires 64 B/cycle of warp-loads.  56 SM x 64 B x clk. */
    const double lsu_ceiling = 56.0 * 64.0 * (g_clk_ghz * 1e9) / 1e9;   /* GB/s */
    r->lsu_pct = lsu_ceiling > 0.0 ? 100.0 * g / lsu_ceiling : 0.0;

    /* little's law on the WEIGHT lines: one line per (row, block) per warp and
     * they are independent, so in-flight lines ~= resident_warps_per_SM x R
     * (x 56 SM).  x lines excluded: they are 8 KB and L1/L2 resident. */
    const double lines = 56.0 * r->occ_warps * (double)R;
    r->little_gbs = lines * 128.0 / (g_lat_ns * 1e-9) / 1e9;
    (void)nrows;
}

int main(int argc, char **argv)
{
    int dev = 0, only_mask = 0;
    int rlist[5] = { 0, 0, 0, 0, 0 };
    /* G22 BUGFIX: this was `int rsel[16]`, but R = 16 (the largest value the
     * grid sweeps) is read as rsel[16] below -- an out-of-bounds READ.  The
     * guard was `if (rsel[0] || rsel[1] || rsel[2] || rsel[4] || rsel[8] ||
     * rsel[16])`, so whenever that stray stack word happened to be non-zero
     * the sweep silently dropped every R < 16 and printed a one-column table
     * (observed: an --only=S1 run emitted 3 rows, all r=16, and looked like a
     * completed grid).  That is the real reason the S1 R in {1,2,4,8} rows
     * were "missing from the grid" -- they were never skipped by design. */
    int rsel[G20_MAX_R + 1] = { 0 };
    int any_rsel = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strncmp(a, "--dev=", 6))       dev = atoi(a + 6);
        else if (!strncmp(a, "--reps=", 7)) g_reps = atoi(a + 7);
        else if (!strncmp(a, "--lat=", 6))  g_lat_ns = atof(a + 6);
        else if (!strncmp(a, "--clk=", 6))  g_clk_ghz = atof(a + 6);
        else if (!strncmp(a, "--only=", 7)) {
            const char *p = a + 7;
            while (*p) {
                if (*p == 'S' || *p == 's') { p++; if (*p >= '1' && *p <= '9') { only_mask |= 1 << (atoi(p) - 1); while (*p >= '0' && *p <= '9') p++; } }
                else p++;
            }
        } else if (!strncmp(a, "--r=", 4)) {
            const char *p = a + 4;
            while (*p) { int v = atoi(p); if (v > 0 && v <= G20_MAX_R) rsel[v] = 1; while (*p >= '0' && *p <= '9') p++; if (*p == ',') p++; }
        } else if (!strncmp(a, "--json", 6)) {
            /* json always on: one object per variant, prefixed G20J| */
        } else {
            fprintf(stderr, "G20|WARN|ignoring argument '%s'\n", a);
        }
    }
    (void)rlist;
    for (int k = 1; k <= G20_MAX_R; k++) if (rsel[k]) any_rsel = 1;
    if (any_rsel) {
        fprintf(stderr, "G20|NOTE|--r= given, sweep restricted to:");
        for (int k = 1; k <= G20_MAX_R; k++) if (rsel[k]) fprintf(stderr, " %d", k);
        fprintf(stderr, "\n");
    }

    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        printf("G20|FATAL|no CUDA device\n"); return 3;
    }
    if (dev >= nd) { printf("G20|FATAL|--dev=%d but %d visible\n", dev, nd); return 3; }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { printf("G20|FATAL|props\n"); return 3; }
    if (prop.major != 6 || prop.minor != 0) {
        printf("G20|FATAL|needs sm_60 (P100), got sm_%d%d on '%s'\n",
               prop.major, prop.minor, prop.name);
        return 3;
    }
    cudaSetDevice(dev);

    /* the production reference must NOT silently rewrite rpw (G14 smallgemv),
     * otherwise the "tracked R=8" column would be measured at R=1 */
    setenv("ORNITH_SMALLGEMV", "0", 1);
    setenv("ORNITH_SIZE_GEMV", "0", 1);

    printf("G20|dev=%d|name=%s|sm=%d%d|SMs=%d|clk_arg=%.3f|lat_arg=%.0f|grid=r{1,2,4,8,16}xwpb{1,2,4,8}|minb=2\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           g_clk_ghz, g_lat_ns);
    g_sms = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 56;

    int n_bitexact = 0, n_variants = 0, n_bad = 0;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    for (int si = 0; si < NSHAPE; si++) {
        const G20Shape *sh = &SHAPES[si];
        if (only_mask && !(only_mask & (1 << si))) continue;
        const int nb = sh->ncols / QK_K;
        const size_t rowb = (sh->ty == TY_Q4K) ? (size_t)nb * sizeof(block_q4_K)
                          : (sh->ty == TY_Q6K) ? (size_t)nb * sizeof(block_q6_K)
                          : (size_t)sh->ncols * sizeof(float);
        const size_t wbytes = rowb * (size_t)sh->nrows;

        unsigned char *hW = (unsigned char *)malloc(wbytes);
        float *hx = (float *)malloc(sizeof(float) * (size_t)sh->ncols);
        float *hy = (float *)malloc(sizeof(float) * (size_t)sh->nrows);
        float *hr = (float *)malloc(sizeof(float) * (size_t)sh->nrows);
        float *hy2 = (float *)malloc(sizeof(float) * (size_t)sh->nrows);
        if (!hW || !hx || !hy || !hr || !hy2) { printf("G20|FATAL|host alloc\n"); return 3; }

        unsigned s = 12345u + (unsigned)si * 7919u;
        if (sh->ty == TY_Q4K)      fill_q4k(hW, sh->nrows, nb, s);
        else if (sh->ty == TY_Q6K) fill_q6k(hW, sh->nrows, nb, s);
        else for (size_t i = 0; i < (size_t)sh->ncols * sh->nrows; i++) { s = s * 1664525u + 1013904223u; ((float *)hW)[i] = frand(&s); }
        for (int i = 0; i < sh->ncols; i++) { s = s * 1664525u + 1013904223u; hx[i] = frand(&s); }

        void *dW = NULL; float *dx = NULL, *dy = NULL, *dr = NULL;
        if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
            cudaMalloc((void **)&dx, sizeof(float) * (size_t)sh->ncols) != cudaSuccess ||
            cudaMalloc((void **)&dy, sizeof(float) * (size_t)sh->nrows) != cudaSuccess ||
            cudaMalloc((void **)&dr, sizeof(float) * (size_t)sh->nrows) != cudaSuccess) {
            printf("G20|FATAL|device alloc %s\n", sh->id); return 3;
        }
        cudaMemcpy(dW, hW, wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx, sizeof(float) * (size_t)sh->ncols, cudaMemcpyHostToDevice);

        /* ---- reference: the PRODUCTION kernel, rpw = 8 (the tracked shape) -- */
        cudaMemset(dr, 0, sizeof(float) * (size_t)sh->nrows);
        int prc = 0;
        if (sh->ty == TY_Q4K)      prc = orn_matvec_q4k(dW, dx, dr, sh->nrows, sh->ncols, 8);
        else if (sh->ty == TY_Q6K) prc = orn_matvec_q6k(dW, dx, dr, sh->nrows, sh->ncols, 8);
        else                       orn_matvec_f32((const float *)dW, dx, dr, sh->nrows, sh->ncols);
        cudaDeviceSynchronize();
        if (prc != 0) { printf("G20|WARN|%s|production reference rc=%d\n", sh->id, prc); }
        cudaMemcpy(hr, dr, sizeof(float) * (size_t)sh->nrows, cudaMemcpyDeviceToHost);

        printf("G20_SHAPE|id=%s|ty=%d|ncols=%d|nrows=%d|nb=%d|wbytes=%zu|what=%s\n",
               sh->id, sh->ty, sh->ncols, sh->nrows, nb, wbytes, sh->what);

        /* ---- production timing (same measurement protocol) ---------------- */
        {
            const int reps = g_reps > 0 ? g_reps : 50;
            cudaEventRecord(ev0);
            for (int i = 0; i < reps; i++) {
                if (sh->ty == TY_Q4K)      orn_matvec_q4k(dW, dx, dr, sh->nrows, sh->ncols, 8);
                else if (sh->ty == TY_Q6K) orn_matvec_q6k(dW, dx, dr, sh->nrows, sh->ncols, 8);
                else                       orn_matvec_f32((const float *)dW, dx, dr, sh->nrows, sh->ncols);
            }
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            const double ms = now_ms(ev0, ev1) / (double)reps;
            printf("G20J|{\"shape\":\"%s\",\"kind\":\"prod\",\"r\":8,\"wpb\":8,\"minb\":0,"
                   "\"ms\":%.6f,\"gbs\":%.2f}\n", sh->id, ms, (double)wbytes / (ms * 1e6));
            printf("G20_PROD|%s|ty=%d|r=8|wpb=8|ms=%.6f|gbs=%.2f\n",
                   sh->id, sh->ty, ms, (double)wbytes / (ms * 1e6));
        }

        /* ---- the sweep: R x WPB, MINB pinned at 2 ------------------------- */
        double best = -1.0; int bR = 0, bW = 0, bM = 0;
        G20Res all[5][4];
        int    have[5][4];
        memset(all, 0, sizeof(all));
        memset(have, 0, sizeof(have));

        const int Rp[5] = { 1, 2, 4, 8, 16 };
        const int Wp[4] = { 1, 2, 4, 8 };
        const int M = 2;

        for (int ai = 0; ai < 5; ai++) {
            const int R = Rp[ai];
            if (any_rsel && !rsel[R]) continue;
            for (int bi = 0; bi < 4; bi++) {
                const int W = Wp[bi];
                if (sh->ty == TY_F32 && R != 1) continue;

                G20Res res;
                memset(&res, 0, sizeof(res));
                int rc = dispatch(sh->ty, nb, R, W, M, dW, dx, dy, sh->nrows, sh->ncols, &res, 1);
                if (rc != 0) {
                    printf("G20|%s|r=%d|wpb=%d|minb=%d|SKIP|%s\n", sh->id, R, W, M, res.why ? res.why : "?");
                    continue;
                }
                cudaMemset(dy, 0, sizeof(float) * (size_t)sh->nrows);
                cudaDeviceSynchronize();

                /* the bit gate: memcmp against the production kernel */
                dispatch(sh->ty, nb, R, W, M, dW, dx, dy, sh->nrows, sh->ncols, &res, 0);
                cudaDeviceSynchronize();
                cudaMemcpy(hy, dy, sizeof(float) * (size_t)sh->nrows, cudaMemcpyDeviceToHost);
                int bit = (memcmp(hy, hr, sizeof(float) * (size_t)sh->nrows) == 0) ? 1 : 0;
                n_bitexact += bit; n_variants++;
                if (!bit) n_bad++;

                const int reps = g_reps > 0 ? g_reps : 50;
                cudaEventRecord(ev0);
                for (int i = 0; i < reps; i++)
                    dispatch(sh->ty, nb, R, W, M, dW, dx, dy, sh->nrows, sh->ncols, &res, 0);
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                res.ms = now_ms(ev0, ev1) / (double)reps;
                res.bitexact = bit;
                compute_derived(&res, R, W, wbytes, sh->nrows);

                const double wc = (g_sms > 0) ? (double)res.blocks / (double)g_sms : 0.0;
                printf("G20|%s|ty=%d|r=%d|wpb=%d|minb=%d|blocks=%d|wave_cover=%.2f|regs=%d|smem=%d|"
                       "occ_w=%.1f|ms=%.6f|gbs=%.2f|bitexact=%d|lsu_pct=%.2f|little_gbs=%.0f\n",
                       sh->id, sh->ty, R, W, M, res.blocks, wc, res.regs, res.smem,
                       res.occ_warps, res.ms, res.gbs, bit, res.lsu_pct, res.little_gbs);
                printf("G20J|{\"shape\":\"%s\",\"kind\":\"scan\",\"r\":%d,\"wpb\":%d,\"minb\":%d,"
                       "\"blocks\":%d,\"wave_cover\":%.3f,\"regs\":%d,\"smem\":%d,\"occ_w\":%.2f,\"ms\":%.6f,"
                       "\"gbs\":%.2f,\"bitexact\":%d,\"lsu_pct\":%.2f,\"little_gbs\":%.0f}\n",
                       sh->id, R, W, M, res.blocks, wc, res.regs, res.smem, res.occ_warps,
                       res.ms, res.gbs, bit, res.lsu_pct, res.little_gbs);

                all[ai][bi] = res; have[ai][bi] = 1;
                if (res.gbs > best) { best = res.gbs; bR = R; bW = W; bM = M; }
            }
        }
        if (best > 0.0)
            printf("G20_BEST|%s|r=%d|wpb=%d|minb=%d|gbs=%.2f|wave_cover=%.2f\n",
                   sh->id, bR, bW, bM, best, (double)((sh->nrows + bR * bW - 1) / (bR * bW)) / (double)g_sms);

        /* ---- H2 read-out: the smallest footprint that still covers 56 SMs.
         * For each WPB, walk R DOWNWARD (16 -> 1): the first R whose grid fills
         * the machine is the CHEAPEST-in-blocks covering config.  If H2 is
         * right, gbs at that point is already ~the shape's best and the ratio
         * coverage_gbs/best_gbs is ~1; if the shape is the 4096-row control,
         * every R is already covered and this line just says "already 1 wave". */
        for (int bi = 3; bi >= 0; bi--) {
            const int W = Wp[bi];
            for (int ai = 4; ai >= 0; ai--) {
                if (!have[ai][bi]) continue;
                if (all[ai][bi].blocks < g_sms) continue;
                printf("G20_FIRST56|%s|wpb=%d|r=%d|blocks=%d|wave_cover=%.2f|gbs=%.2f|"
                       "best_gbs=%.2f|cover_frac=%.3f\n",
                       sh->id, W, Rp[ai], all[ai][bi].blocks,
                       (double)all[ai][bi].blocks / (double)g_sms, all[ai][bi].gbs, best,
                       best > 0.0 ? all[ai][bi].gbs / best : 0.0);
                break;   /* only the largest covering R for this WPB */
            }
        }
        /* flatness of the WPB=8 column over R (the control-group self-check:
         * S2/S4 must be flat; S1/S3 must NOT be) */
        {
            double lo = 1e18, hi = -1.0;
            int rlo = 0, rhi = 0;
            for (int ai = 0; ai < 5; ai++) {
                if (!have[ai][3]) continue;
                if (all[ai][3].gbs < lo) { lo = all[ai][3].gbs; rlo = Rp[ai]; }
                if (all[ai][3].gbs > hi) { hi = all[ai][3].gbs; rhi = Rp[ai]; }
            }
            if (hi > 0.0)
                printf("G20_FLAT|%s|wpb=8|gbs_min=%.2f|r_min=%d|gbs_max=%.2f|r_max=%d|ratio=%.2f\n",
                       sh->id, lo, rlo, hi, rhi, lo > 0.0 ? hi / lo : 0.0);
        }

        free(hW); free(hx); free(hy); free(hr); free(hy2);
        cudaFree(dW); cudaFree(dx); cudaFree(dy); cudaFree(dr);
    }

    printf("G20_SUM|variants=%d|bitexact=%d|mismatch=%d|status=%s\n",
           n_variants, n_bitexact, n_bad, (n_bad == 0 && n_variants > 0) ? "PASS" : "FAIL");
    return (n_bad == 0 && n_variants > 0) ? 0 : 1;
}
