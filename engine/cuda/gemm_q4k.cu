/* gemm_q4k.cu -- batched Q4_K / Q6_K GEMM, engineered from the G38 probe.
 *
 * G49.  New file; nothing in the engine is modified or included.  The kernel
 * is the G38 "v2" register-tiled variant (BM=128, BN=64, 256 threads, 8x4
 * accumulator micro-tile, double-buffered shared tiles, weight dequantized
 * from the packed blocks straight into shared memory), which measured
 *
 *     5.19 TFLOPS  gate/up  M=4096 N=512  K=2048   54.5% of P100 fp32 peak
 *     5.69 TFLOPS  down     M=4096 N=2048 K=512    59.7%
 *
 * what this file adds on top of the probe:
 *   - a real entry point (orn_gemm_q4k / orn_gemm_q6k) with no host state,
 *     no cudaMalloc, no main(); it takes raw device pointers and a stream
 *   - Q6_K, the type of ffn_down / lm_head, with the same tiling
 *   - bounds masks so M and N need not be multiples of the tile
 *   - an explicit weight row stride (wrow_blocks) so one binary can address
 *     a plain GGUF tensor and a g6 arena slab with the same code
 *   - shape rejection instead of silent corruption
 *
 * Build: nvcc -O3 -std=c++17 -arch=sm_60 -Xptxas -v -c gemm_q4k.cu
 *
 * ASCII only.
 */
#include "gemm_q4k.cuh"

#include <cstdint>
#include <cuda_fp16.h>

#define QK_K 256

struct block_q4_K_dev {
    unsigned short d;
    unsigned short dmin;
    unsigned char  scales[12];
    unsigned char  qs[128];
};

struct block_q6_K_dev {
    unsigned char  ql[128];
    unsigned char  qh[64];
    signed char    scales[16];
    unsigned short d;
};

static_assert(sizeof(block_q4_K_dev) == 144, "q4_K block must be 144 B");
static_assert(sizeof(block_q6_K_dev) == 210, "q6_K block must be 210 B");

/* ------------------------------------------------------------------ device */
__device__ __forceinline__ float orn_h2f(unsigned short h)
{
    return __half2float(__ushort_as_half(h));
}

/* llama.cpp's get_scale_min_k4: one 6-bit scale, one 6-bit min. */
__device__ __forceinline__ void orn_get_scale_min_k4(int j, const unsigned char *q,
                                                    unsigned int &d, unsigned int &m)
{
    if (j < 4) {
        d = (unsigned int)(q[j] & 63);
        m = (unsigned int)(q[j + 4] & 63);
    } else {
        d = (unsigned int)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (unsigned int)((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

/* -------------------------------------------------------------- tile config */
/* BM rows of M per block, BN cols of N per block, BK k per stage,
 * TM x TN accumulator micro-tile per thread, PREA float4 of X prefetched. */
template <int BM_, int BN_, int TM_, int TN_, int BK_, int PREA_>
struct Cfg {
    enum { BM = BM_, BN = BN_, TM = TM_, TN = TN_, BK = BK_, PREA = PREA_ };
    enum { NF4 = BK / 4 };
    enum { NTHREADS = (BM / TM) * (BN / TN) };
    enum { AS = BM + 4 };                       /* padded smem stride (floats) */
};

typedef Cfg<128, 64, 8, 4, 16, 2> OrnCfg;

/* ------------------------------------------------------------------ loaders */
/* Shared-memory staging helpers.  Both dequantize "column j of W" for a BK
 * slice of k, exactly as the G38 probe did; a tile never straddles a scale
 * group because BK divides 32 and k0 is a multiple of BK. */
template <class C>
__device__ __forceinline__ void orn_load_a(float *__restrict__ As4x,
                                           const float *__restrict__ X,
                                           int row0, int M, int K, int k0,
                                           int tid, int nt)
{
    /* stage BM x BK floats of X into As[k][m], float4 along k */
    const int nf4r = C::NF4;
    const int total = C::BM * nf4r;
    for (int i = tid; i < total; i += nt) {
        const int m  = i / nf4r;
        const int kq = i - m * nf4r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row0 + m < M) v = *(const float4 *)(X + (size_t)(row0 + m) * K + k0 + kq * 4);
        float *dst = As4x + (kq * 4) * (int)C::AS + m;
        dst[0] = v.x; dst[C::AS] = v.y; dst[2 * C::AS] = v.z; dst[3 * C::AS] = v.w;
    }
}

struct DeqQ4K {
    typedef block_q4_K_dev block_type;
    __device__ __forceinline__ static void load(float *__restrict__ Bs,
                                                const block_q4_K_dev *__restrict__ Wq,
                                                int col0, int N, int stride,
                                                int k0, int tid)
    {
        if (tid >= (int)OrnCfg::BN) return;
        const int j = tid;
        const bool live = (col0 + j) < N;
        /* ggml / llama.cpp nibble order: inside every 64-element group the
         * first 32 outputs are the LOW nibbles of qs[0..31] scaled by scale
         * 2g, the next 32 are the HIGH nibbles of the same bytes scaled by
         * scale 2g+1.  BK divides 32 and k0 is a multiple of BK, so a tile
         * lies entirely in one half of one group: (scale, min) are invariant
         * across the whole tile. */
        const int sb = k0 >> 8;
        const int g  = (k0 & 255) >> 6;
        const int e0 = k0 & 63;
        const bool hi = (e0 >= 32);

        float ds = 0.f, mn = 0.f;
        const unsigned char *src = nullptr;
        if (live) {
            const block_q4_K_dev *b = Wq + (size_t)(col0 + j) * stride + sb;
            unsigned int s0, mn0;
            orn_get_scale_min_k4(2 * g + (hi ? 1 : 0), b->scales, s0, mn0);
            const float d   = orn_h2f(b->d);
            const float dmn = orn_h2f(b->dmin);
            ds = d * (float)s0; mn = dmn * (float)mn0;
            src = b->qs + g * 32 + (hi ? (e0 - 32) : e0);
        }
        /* 16 source bytes per thread per tile: one 16 B vector load, then
         * nibble selects.  qs is 16 B aligned (144 B blocks, qs at +16). */
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (live) vv = *(const uint4 *)src;
        const unsigned int w[4] = { vv.x, vv.y, vv.z, vv.w };
        if (hi) {
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int b = 0; b < 4; b++)
                    Bs[(c * 4 + b) * (int)OrnCfg::BN + j] =
                        ds * (float)((w[c] >> (8 * b + 4)) & 0x0Fu) - mn;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int b = 0; b < 4; b++)
                    Bs[(c * 4 + b) * (int)OrnCfg::BN + j] =
                        ds * (float)((w[c] >> (8 * b)) & 0x0Fu) - mn;
        }
    }

    /* Same dequantization, into registers (used to overlap the next tile). */
    __device__ __forceinline__ static void load_reg(float *breg,
                                                    const block_q4_K_dev *__restrict__ Wq,
                                                    int col, int N, int stride,
                                                    int k0, bool live)
    {
        const int sb = k0 >> 8;
        const int g  = (k0 & 255) >> 6;
        const int e0 = k0 & 63;
        const bool hi = (e0 >= 32);
        float ds = 0.f, mn = 0.f;
        const unsigned char *src = nullptr;
        if (live) {
            const block_q4_K_dev *b = Wq + (size_t)col * stride + sb;
            unsigned int s0, mn0;
            orn_get_scale_min_k4(2 * g + (hi ? 1 : 0), b->scales, s0, mn0);
            const float d   = orn_h2f(b->d);
            const float dmn = orn_h2f(b->dmin);
            ds = d * (float)s0; mn = dmn * (float)mn0;
            src = b->qs + g * 32 + (hi ? (e0 - 32) : e0);
        }
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (live) vv = *(const uint4 *)src;
        const unsigned int w[4] = { vv.x, vv.y, vv.z, vv.w };
        if (hi) {
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int b = 0; b < 4; b++)
                    breg[c * 4 + b] = ds * (float)((w[c] >> (8 * b + 4)) & 0x0Fu) - mn;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int b = 0; b < 4; b++)
                    breg[c * 4 + b] = ds * (float)((w[c] >> (8 * b)) & 0x0Fu) - mn;
        }
    }
};

struct DeqQ6K {
    typedef block_q6_K_dev block_type;
    /*  block_q6_K packs 256 weights as 2 halves of 128; inside a half the
     *  128 outputs are 4 interleaved runs of 32 (q1..q4 in the reference
     *  dequantization).  output index r in [0,128) -> run = r >> 5,
     *  l = r & 31, scale = scales[(l >> 4) + 2 * run].  BK divides 32, so a
     *  tile sits in one run and the run/scale index are loop invariant. */
    __device__ __forceinline__ static void decode(const block_q6_K_dev *b,
                                                  int e, int t, float d, float *out)
    {
        const int half = e >> 7;
        const int r0   = e & 127;
        const int run  = r0 >> 5;
        const int l0   = r0 & 31;
        const unsigned char *ql = b->ql + half * 64;
        const unsigned char *qh = b->qh + half * 32;
        const signed char   *sc = b->scales + half * 8;

        if (run == 0) {
            #pragma unroll
            for (int i = 0; i < OrnCfg::BK; i++) {
                const int l = l0 + i;
                const int q = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                out[t + i] = d * (float)sc[(l >> 4) + 0] * (float)q;
            }
        } else if (run == 1) {
            #pragma unroll
            for (int i = 0; i < OrnCfg::BK; i++) {
                const int l = l0 + i;
                const int q = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                out[t + i] = d * (float)sc[(l >> 4) + 2] * (float)q;
            }
        } else if (run == 2) {
            #pragma unroll
            for (int i = 0; i < OrnCfg::BK; i++) {
                const int l = l0 + i;
                const int q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                out[t + i] = d * (float)sc[(l >> 4) + 4] * (float)q;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < OrnCfg::BK; i++) {
                const int l = l0 + i;
                const int q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                out[t + i] = d * (float)sc[(l >> 4) + 6] * (float)q;
            }
        }
    }

    __device__ __forceinline__ static void load(float *__restrict__ Bs,
                                                const block_q6_K_dev *__restrict__ Wq,
                                                int col0, int N, int stride,
                                                int k0, int tid)
    {
        if (tid >= (int)OrnCfg::BN) return;
        const int j = tid;
        const bool live = (col0 + j) < N;
        float breg[OrnCfg::BK];
        #pragma unroll
        for (int i = 0; i < OrnCfg::BK; i++) breg[i] = 0.f;
        if (live) {
            const block_q6_K_dev *b = Wq + (size_t)(col0 + j) * stride + (k0 >> 8);
            decode(b, k0 & 255, 0, orn_h2f(b->d), breg);
        }
        #pragma unroll
        for (int kk = 0; kk < OrnCfg::BK; kk++) Bs[kk * (int)OrnCfg::BN + j] = breg[kk];
    }

    __device__ __forceinline__ static void load_reg(float *breg,
                                                    const block_q6_K_dev *__restrict__ Wq,
                                                    int col, int N, int stride,
                                                    int k0, bool live)
    {
        #pragma unroll
        for (int i = 0; i < OrnCfg::BK; i++) breg[i] = 0.f;
        if (!live) return;
        const block_q6_K_dev *b = Wq + (size_t)col * stride + (k0 >> 8);
        decode(b, k0 & 255, 0, orn_h2f(b->d), breg);
    }
};

/* ------------------------------------------------------------- micro kernel */
template <class C>
__device__ __forceinline__ void orn_micro(const float *__restrict__ As,
                                          const float *__restrict__ Bs,
                                          int m0, int n0, float acc[C::TM][C::TN])
{
    #pragma unroll
    for (int kk = 0; kk < C::BK; kk++) {
        const float *ap = As + kk * (int)C::AS + m0;
        const float *bp = Bs + kk * (int)C::BN + n0;
        float b[C::TN];
        if (C::TN % 4 == 0) {
            #pragma unroll
            for (int j = 0; j < C::TN / 4; j++) {
                const float4 v = *(const float4 *)(bp + 4 * j);
                b[4 * j + 0] = v.x; b[4 * j + 1] = v.y; b[4 * j + 2] = v.z; b[4 * j + 3] = v.w;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < C::TN; j++) b[j] = bp[j];
        }
        if (C::TM % 4 == 0) {
            #pragma unroll
            for (int i = 0; i < C::TM / 4; i++) {
                const float4 v = *(const float4 *)(ap + 4 * i);
                const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
                #pragma unroll
                for (int j = 0; j < C::TN; j++) acc[4 * i + 0][j] += a0 * b[j];
                #pragma unroll
                for (int j = 0; j < C::TN; j++) acc[4 * i + 1][j] += a1 * b[j];
                #pragma unroll
                for (int j = 0; j < C::TN; j++) acc[4 * i + 2][j] += a2 * b[j];
                #pragma unroll
                for (int j = 0; j < C::TN; j++) acc[4 * i + 3][j] += a3 * b[j];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < C::TM; i++) {
                const float a = ap[i];
                #pragma unroll
                for (int j = 0; j < C::TN; j++) acc[i][j] += a * b[j];
            }
        }
    }
}

/* -------------------------------------------------------------- main kernel */
template <class C, class DQ>
__global__ void __launch_bounds__(C::NTHREADS, 2)
orn_gemm_qk(const float *__restrict__ X, const void *__restrict__ Wv,
            float *__restrict__ Y, int M, int N, int K, int stride)
{
    typedef typename DQ::block_type WBlk;
    const WBlk *__restrict__ Wq = (const WBlk *)Wv;

    extern __shared__ float smem[];
    const int ASz = (int)C::AS * (int)C::BK;
    const int BSz = (int)C::BN * (int)C::BK;
    float *As[2] = { smem,           smem + ASz };
    float *Bs[2] = { smem + 2 * ASz, smem + 2 * ASz + BSz };

    const int tid = threadIdx.x;
    const int nt  = (int)C::NTHREADS;
    const int nGroups = (int)C::BN / (int)C::TN;      /* n varies fastest */
    const int m0 = (tid / nGroups) * (int)C::TM;
    const int n0 = (tid % nGroups) * (int)C::TN;

    const int row0 = blockIdx.y * (int)C::BM;
    const int col0 = blockIdx.x * (int)C::BN;

    float acc[C::TM][C::TN];
    #pragma unroll
    for (int i = 0; i < C::TM; i++)
        #pragma unroll
        for (int j = 0; j < C::TN; j++) acc[i][j] = 0.0f;

    /* preload stage 0 */
    orn_load_a<C>(As[0], X, row0, M, K, 0, tid, nt);
    DQ::load(Bs[0], Wq, col0, N, stride, 0, tid);
    __syncthreads();

    int cur = 0;
    for (int k0 = C::BK; k0 < K; k0 += C::BK) {
        /* prefetch X of the next tile into registers (overlaps the MACs) */
        float4 areg[C::PREA];
        const int nf4r = C::NF4, totalA = C::BM * nf4r;
        #pragma unroll
        for (int p = 0; p < C::PREA; p++) {
            const int i = tid + p * nt;
            areg[p] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < totalA) {
                const int m = i / nf4r, kq = i - m * nf4r;
                if (row0 + m < M)
                    areg[p] = *(const float4 *)(X + (size_t)(row0 + m) * K + k0 + kq * 4);
            }
        }
        /* dequantize the next weight tile into registers */
        float breg[C::BK];
        const bool hascol = (tid < (int)C::BN);
        DQ::load_reg(breg, Wq, col0 + tid, N, stride, k0, hascol && (col0 + tid) < N);

        /* consume the current shared tile */
        orn_micro<C>(As[cur], Bs[cur], m0, n0, acc);

        /* publish the prefetched tile */
        const int nxt = cur ^ 1;
        #pragma unroll
        for (int p = 0; p < C::PREA; p++) {
            const int i = tid + p * nt;
            if (i < totalA) {
                const int m = i / nf4r, kq = i - m * nf4r;
                float *dst = As[nxt] + (kq * 4) * (int)C::AS + m;
                dst[0] = areg[p].x; dst[C::AS] = areg[p].y;
                dst[2 * C::AS] = areg[p].z; dst[3 * C::AS] = areg[p].w;
            }
        }
        if (hascol) {
            #pragma unroll
            for (int kk = 0; kk < C::BK; kk++)
                Bs[nxt][kk * (int)C::BN + tid] = breg[kk];
        }
        __syncthreads();
        cur = nxt;
    }
    orn_micro<C>(As[cur], Bs[cur], m0, n0, acc);

    /* epilogue */
    #pragma unroll
    for (int i = 0; i < C::TM; i++) {
        const int row = row0 + m0 + i;
        if (row >= M) continue;
        float *yp = Y + (size_t)row * N + col0 + n0;
        #pragma unroll
        for (int j = 0; j < C::TN; j++) {
            const int col = col0 + n0 + j;
            if (col < N) yp[j] = acc[i][j];
        }
    }
}

/* ------------------------------------------------------------------- launch */
template <class DQ>
static int orn_launch(const void *W, int wrow_blocks, const float *X, float *Y,
                      int M, int N, int K, cudaStream_t stream)
{
    if (!W || !X || !Y) return -1;
    if (M < 1 || N < 1 || K < 1) return -1;
    if ((K % QK_K) != 0) return -1;                       /* whole blocks only */
    if ((K % OrnCfg::BK) != 0) return -1;
    if (((uintptr_t)X & 15u) != 0) return -1;             /* float4 loads */
    if (wrow_blocks <= 0) wrow_blocks = K / QK_K;
    if (wrow_blocks < K / QK_K) return -1;

    const int smem = 2 * ((int)OrnCfg::AS * (int)OrnCfg::BK +
                          (int)OrnCfg::BN * (int)OrnCfg::BK) * (int)sizeof(float);
    dim3 grid((N + OrnCfg::BN - 1) / OrnCfg::BN, (M + OrnCfg::BM - 1) / OrnCfg::BM);
    orn_gemm_qk<OrnCfg, DQ><<<grid, OrnCfg::NTHREADS, smem, stream>>>(
        X, W, Y, M, N, K, wrow_blocks);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int orn_gemm_q4k_ex(const void *W_q4k, int wrow_blocks, const float *X, float *Y,
                    int M, int N, int K, cudaStream_t stream)
{
    return orn_launch<DeqQ4K>(W_q4k, wrow_blocks, X, Y, M, N, K, stream);
}

int orn_gemm_q6k_ex(const void *W_q6k, int wrow_blocks, const float *X, float *Y,
                    int M, int N, int K, cudaStream_t stream)
{
    return orn_launch<DeqQ6K>(W_q6k, wrow_blocks, X, Y, M, N, K, stream);
}

int orn_gemm_q4k(const void *W_q4k, const float *X, float *Y,
                 int M, int N, int K, cudaStream_t stream)
{
    return orn_gemm_q4k_ex(W_q4k, K / QK_K, X, Y, M, N, K, stream);
}

int orn_gemm_q6k(const void *W_q6k, const float *X, float *Y,
                 int M, int N, int K, cudaStream_t stream)
{
    return orn_gemm_q6k_ex(W_q6k, K / QK_K, X, Y, M, N, K, stream);
}

int orn_gemm_smem_bytes(void)
{
    return 2 * ((int)OrnCfg::AS * (int)OrnCfg::BK +
                (int)OrnCfg::BN * (int)OrnCfg::BK) * (int)sizeof(float);
}

/* ==================================================================== G50 ==
 * Expert-batched / token-gathered variant (see the header comment).  The tile
 * maths, the dequantizers and the smem layout are byte-for-byte the G49 ones;
 * only the two places that touch X by row and the epilogue's row index change.
 * ========================================================================= */
__device__ __forceinline__ void orn_load_a_rows(float *__restrict__ As4x,
                                                const float *__restrict__ X,
                                                const int *__restrict__ rows,
                                                int row0, int nrows, int K, int k0,
                                                int tid, int nt)
{
    const int nf4r = (int)OrnCfg::NF4;
    const int total = (int)OrnCfg::BM * nf4r;
    for (int i = tid; i < total; i += nt) {
        const int m  = i / nf4r;
        const int kq = i - m * nf4r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row0 + m < nrows) {
            const int src = rows[row0 + m];
            v = *(const float4 *)(X + (size_t)src * K + k0 + kq * 4);
        }
        float *dst = As4x + (kq * 4) * (int)OrnCfg::AS + m;
        dst[0] = v.x; dst[OrnCfg::AS] = v.y;
        dst[2 * OrnCfg::AS] = v.z; dst[3 * OrnCfg::AS] = v.w;
    }
}

template <class DQ>
__global__ void __launch_bounds__(OrnCfg::NTHREADS, 2)
orn_gemm_qk_rows(const float *__restrict__ X, const void *__restrict__ Wv,
                 float *__restrict__ Y,
                 const int *__restrict__ tok, const int *__restrict__ off,
                 const int *__restrict__ cnt, int cap, int N, int K,
                 int stride, const int *__restrict__ padoff)
{
    typedef typename DQ::block_type WBlk;

    const int e     = blockIdx.z;
    const int nrows = cnt[e];
    const int row0  = blockIdx.y * (int)OrnCfg::BM;
    if (row0 >= nrows) return;                        /* empty tail tile */

    const int *__restrict__ rows = tok + off[e];
    /* G73: padoff == 0 keeps the G50 uniform stride e*cap; otherwise the row
     * of expert e starts at padoff[e] (per-expert padded prefix). */
    const size_t rowoff = padoff ? (size_t)padoff[e] : (size_t)e * (size_t)cap;
    const WBlk *__restrict__ Wq  = (const WBlk *)Wv
                                 + (size_t)e * (size_t)N * (size_t)stride;

    extern __shared__ float smem[];
    const int ASz = (int)OrnCfg::AS * (int)OrnCfg::BK;
    const int BSz = (int)OrnCfg::BN * (int)OrnCfg::BK;
    float *As[2] = { smem,           smem + ASz };
    float *Bs[2] = { smem + 2 * ASz, smem + 2 * ASz + BSz };

    const int tid = threadIdx.x;
    const int nt  = (int)OrnCfg::NTHREADS;
    const int nGroups = (int)OrnCfg::BN / (int)OrnCfg::TN;
    const int m0 = (tid / nGroups) * (int)OrnCfg::TM;
    const int n0 = (tid % nGroups) * (int)OrnCfg::TN;
    const int col0 = blockIdx.x * (int)OrnCfg::BN;

    float acc[OrnCfg::TM][OrnCfg::TN];
    #pragma unroll
    for (int i = 0; i < OrnCfg::TM; i++)
        #pragma unroll
        for (int j = 0; j < OrnCfg::TN; j++) acc[i][j] = 0.0f;

    orn_load_a_rows(As[0], X, rows, row0, nrows, K, 0, tid, nt);
    DQ::load(Bs[0], Wq, col0, N, stride, 0, tid);
    __syncthreads();

    int cur = 0;
    for (int k0 = OrnCfg::BK; k0 < K; k0 += OrnCfg::BK) {
        float4 areg[OrnCfg::PREA];
        const int nf4r = (int)OrnCfg::NF4, totalA = (int)OrnCfg::BM * nf4r;
        #pragma unroll
        for (int p = 0; p < OrnCfg::PREA; p++) {
            const int i = tid + p * nt;
            areg[p] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < totalA) {
                const int m = i / nf4r, kq = i - m * nf4r;
                if (row0 + m < nrows) {
                    const int src = rows[row0 + m];
                    areg[p] = *(const float4 *)(X + (size_t)src * K + k0 + kq * 4);
                }
            }
        }
        float breg[OrnCfg::BK];
        const bool hascol = (tid < (int)OrnCfg::BN);
        DQ::load_reg(breg, Wq, col0 + tid, N, stride, k0, hascol && (col0 + tid) < N);

        orn_micro<OrnCfg>(As[cur], Bs[cur], m0, n0, acc);

        const int nxt = cur ^ 1;
        #pragma unroll
        for (int p = 0; p < OrnCfg::PREA; p++) {
            const int i = tid + p * nt;
            if (i < totalA) {
                const int m = i / nf4r, kq = i - m * nf4r;
                float *dst = As[nxt] + (kq * 4) * (int)OrnCfg::AS + m;
                dst[0] = areg[p].x; dst[OrnCfg::AS] = areg[p].y;
                dst[2 * OrnCfg::AS] = areg[p].z; dst[3 * OrnCfg::AS] = areg[p].w;
            }
        }
        if (hascol) {
            #pragma unroll
            for (int kk = 0; kk < OrnCfg::BK; kk++)
                Bs[nxt][kk * (int)OrnCfg::BN + tid] = breg[kk];
        }
        __syncthreads();
        cur = nxt;
    }
    orn_micro<OrnCfg>(As[cur], Bs[cur], m0, n0, acc);

    #pragma unroll
    for (int i = 0; i < OrnCfg::TM; i++) {
        const int r = row0 + m0 + i;
        if (r >= nrows) continue;
        float *yp = Y + (rowoff + (size_t)r) * N + col0 + n0;
        #pragma unroll
        for (int j = 0; j < OrnCfg::TN; j++) {
            const int col = col0 + n0 + j;
            if (col < N) yp[j] = acc[i][j];
        }
    }
}

template <class DQ>
static int orn_launch_rows(const void *W, int wrow_blocks, const float *X, float *Y,
                           const int *tok, const int *off, const int *cnt,
                           int ne, int cap, int mtiles, int N, int K,
                           const int *padoff, cudaStream_t stream)
{
    if (!W || !X || !Y || !tok || !off || !cnt) return -1;
    if (ne < 1 || N < 1 || K < 1 || mtiles < 1 || cap < 1) return -1;
    if ((K % QK_K) != 0) return -1;
    if ((K % OrnCfg::BK) != 0) return -1;
    if (((uintptr_t)X & 15u) != 0) return -1;
    if (wrow_blocks <= 0) wrow_blocks = K / QK_K;
    if (wrow_blocks < K / QK_K) return -1;

    const int smem = 2 * ((int)OrnCfg::AS * (int)OrnCfg::BK +
                          (int)OrnCfg::BN * (int)OrnCfg::BK) * (int)sizeof(float);
    dim3 grid((N + OrnCfg::BN - 1) / OrnCfg::BN, mtiles, ne);
    orn_gemm_qk_rows<DQ><<<grid, OrnCfg::NTHREADS, smem, stream>>>(
        X, W, Y, tok, off, cnt, cap, N, K, wrow_blocks, padoff);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int orn_gemm_q4k_rows(const void *W_q4k, int wrow_blocks, const float *X, float *Y,
                      const int *tok, const int *off, const int *cnt,
                      int ne, int cap, int mtiles, int N, int K, cudaStream_t stream)
{
    return orn_launch_rows<DeqQ4K>(W_q4k, wrow_blocks, X, Y, tok, off, cnt,
                                   ne, cap, mtiles, N, K, 0, stream);
}

int orn_gemm_q6k_rows(const void *W_q6k, int wrow_blocks, const float *X, float *Y,
                      const int *tok, const int *off, const int *cnt,
                      int ne, int cap, int mtiles, int N, int K, cudaStream_t stream)
{
    return orn_launch_rows<DeqQ6K>(W_q6k, wrow_blocks, X, Y, tok, off, cnt,
                                   ne, cap, mtiles, N, K, 0, stream);
}

/* G73: per-expert padded prefix in place of the uniform stride. */
int orn_gemm_q4k_rows_pad(const void *W_q4k, int wrow_blocks, const float *X,
                          float *Y, const int *tok, const int *off,
                          const int *cnt, int ne, int cap, int mtiles, int N,
                          int K, const int *padoff, cudaStream_t stream)
{
    if (!padoff) return -1;
    return orn_launch_rows<DeqQ4K>(W_q4k, wrow_blocks, X, Y, tok, off, cnt,
                                   ne, cap, mtiles, N, K, padoff, stream);
}

int orn_gemm_q6k_rows_pad(const void *W_q6k, int wrow_blocks, const float *X,
                          float *Y, const int *tok, const int *off,
                          const int *cnt, int ne, int cap, int mtiles, int N,
                          int K, const int *padoff, cudaStream_t stream)
{
    if (!padoff) return -1;
    return orn_launch_rows<DeqQ6K>(W_q6k, wrow_blocks, X, Y, tok, off, cnt,
                                   ne, cap, mtiles, N, K, padoff, stream);
}
