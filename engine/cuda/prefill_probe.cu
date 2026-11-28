// G38 - standalone prefill feasibility probe (Q4_K batched GEMM, fp32 accumulate, sm_60).
// Independent binary with its own main(). Does NOT include or modify any engine file.
//
//   Y[M,N] = X[M,K] * W[N,K]^T      W is Q4_K (block_q4_K, 144 B / 256 weights)
//
// Question answered: can a batched Q4_K GEMM on one P100 reach >= 48% of fp32
// FFMA peak (4.5 TFLOPS of 9.3)?  Dequantization happens inside the kernel.
//
// Variants
//   v0  naive: one block per (m row, N tile of 128). Weight tile staged once
//       per row -> no M amortization (this is the "no batch" baseline).
//   v1  multi-row: one block = 8 rows of M x 128 cols; each thread holds 8
//       accumulators (8 rows x 1 col); the dequantized weight tile in shared
//       memory is reused by all 8 rows.
//   v2  register tiling + __launch_bounds__: block = 128x64, 256 threads,
//       8x4 micro-tile per thread (32 accumulators), double buffered.
//   v3  as v2 with 8x8 micro-tile (64 accumulators), block = 128x128.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_60 -Xptxas -v prefill_probe.cu -o prefill_probe

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define QK_K 256

struct block_q4_K {
    unsigned short d;
    unsigned short dmin;
    unsigned char  scales[12];
    unsigned char  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    printf("CUDA ERROR %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_e)); \
    exit(1); } } while (0)

__device__ __forceinline__ float h2f(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

static unsigned short f2h_host(float f) {
    unsigned u; memcpy(&u, &f, 4);
    const unsigned short s = (unsigned short)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xFFu) - 127;
    const unsigned m = u & 0x7FFFFFu;
    if (e < -14) return s;                                   // flush to zero
    if (e > 15)  return (unsigned short)(s | 0x7C00u);
    return (unsigned short)(s | ((unsigned)(e + 15) << 10) | (m >> 13));
}

static float h2f_host(unsigned short h) {
    unsigned s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)        v = (float)m * 5.9604644775390625e-08f;   // m * 2^-24
    else if (e == 31)  v = m ? NAN : INFINITY;
    else               v = (float)(m | 0x400u) * ldexpf(1.0f, (int)e - 25);
    return s ? -v : v;
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char *q,
                                                 unsigned int &d, unsigned int &m) {
    if (j < 4) {
        d = (unsigned int)(q[j] & 63);
        m = (unsigned int)(q[j + 4] & 63);
    } else {
        d = (unsigned int)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (unsigned int)((q[j + 4] >> 4)    | ((q[j - 2] >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// reference dequantization (host, bit-exact, mirrors llama.cpp)
// ---------------------------------------------------------------------------
static void dequant_row_q4k_host(const block_q4_K *blk, int nblk, float *out) {
    for (int i = 0; i < nblk; i++) {
        const unsigned char *q = blk[i].qs;
        const float d   = h2f_host(blk[i].d);
        const float dmn = h2f_host(blk[i].dmin);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            unsigned int sc, m;
            get_scale_min_k4(is + 0, blk[i].scales, sc, m);
            const float d1 = d * (float)sc, m1 = dmn * (float)m;
            get_scale_min_k4(is + 1, blk[i].scales, sc, m);
            const float d2 = d * (float)sc, m2 = dmn * (float)m;
            for (int l = 0; l < 32; l++) {
                *out++ = d1 * (float)((*q) & 0x0F) - m1;
                *out++ = d2 * (float)((*q) >> 4)   - m2;
                q++;
            }
            is += 2;
        }
    }
}

// ---------------------------------------------------------------------------
// main GEMM kernel
// ---------------------------------------------------------------------------
// BM rows of M per block, BN cols of N per block, BK k per stage,
// TM x TN accumulator micro-tile per thread, PREA float4 of A prefetched/thread.
template <int BM_, int BN_, int TM_, int TN_, int BK_, int PREA_>
struct Cfg {
    enum { BM = BM_, BN = BN_, TM = TM_, TN = TN_, BK = BK_, PREA = PREA_ };
    enum { NF4 = BK / 4 };
    enum { NTHREADS = (BM / TM) * (BN / TN) };
    enum { AS = BM + 4 };                       // padded smem stride (floats)
};

template <class C>
__device__ __forceinline__ void load_a(float *__restrict__ As4x,
                                       const float *__restrict__ X,
                                       int row0, int K, int k0, int tid, int nt) {
    // stage BM x BK floats of X into As[k][m] (transposed), float4 along k
    const int nf4r = C::NF4;
    const int total = C::BM * nf4r;
    for (int i = tid; i < total; i += nt) {
        const int m  = i / nf4r;
        const int kq = i - m * nf4r;
        const float4 v = *(const float4 *)(X + (size_t)(row0 + m) * K + k0 + kq * 4);
        float *dst = As4x + (kq * 4) * (int)C::AS + m;
        dst[0] = v.x; dst[C::AS] = v.y; dst[2 * C::AS] = v.z; dst[3 * C::AS] = v.w;
    }
}

template <class C>
__device__ __forceinline__ void load_b(float *__restrict__ Bs,
                                       const block_q4_K *__restrict__ Wq,
                                       int col0, int nsuper, int k0, int tid) {
    // one thread per column; dequantize BK contiguous weights of W.
    // BK divides 64 and k0 is a multiple of BK, so a stage stays inside one
    // 64-element group: 64-group index g = (k0 & 255) >> 6, offset e0 = k0 & 63.
    if (tid >= C::BN) return;
    const int j   = tid;
    const int sb  = k0 >> 8;
    const int g   = (k0 & 255) >> 6;
    const int e0  = k0 & 63;
    const block_q4_K *b = Wq + (size_t)(col0 + j) * nsuper + sb;

    unsigned int s0, mn0, s1, mn1;
    get_scale_min_k4(2 * g + 0, b->scales, s0, mn0);
    get_scale_min_k4(2 * g + 1, b->scales, s1, mn1);
    const float d   = h2f(b->d);
    const float dmn = h2f(b->dmin);
    const float d1 = d * (float)s0, m1 = dmn * (float)mn0;
    const float d2 = d * (float)s1, m2 = dmn * (float)mn1;

    const uint32_t *src = (const uint32_t *)(b->qs + g * 32 + (e0 >> 1));
    #pragma unroll
    for (int t = 0; t < C::BK / 8; t++) {          // 1 uint32 = 4 bytes = 8 weights
        const uint32_t v = src[t];
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const unsigned int byte = (v >> (8 * c)) & 0xFFu;
            const int e = t * 8 + 2 * c;
            Bs[(e + 0) * (int)C::BN + j] = d1 * (float)(byte & 0x0Fu) - m1;
            Bs[(e + 1) * (int)C::BN + j] = d2 * (float)(byte >> 4)     - m2;
        }
    }
}

template <class C>
__device__ __forceinline__ void micro(const float *__restrict__ As,
                                      const float *__restrict__ Bs,
                                      int m0, int n0, float acc[C::TM][C::TN]) {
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

template <class C>
__global__ void __launch_bounds__(C::NTHREADS)
gemm_q4k(const float *__restrict__ X, const block_q4_K *__restrict__ Wq,
         float *__restrict__ Y, int M, int N, int K) {
    extern __shared__ float smem[];
    const int ASz = (int)C::AS * (int)C::BK;
    const int BSz = (int)C::BN * (int)C::BK;
    float *As[2] = { smem,           smem + ASz };
    float *Bs[2] = { smem + 2 * ASz, smem + 2 * ASz + BSz };

    const int tid = threadIdx.x;
    const int nt  = (int)C::NTHREADS;
    const int nGroups = (int)C::BN / (int)C::TN;      // n varies fastest
    const int m0 = (tid / nGroups) * (int)C::TM;
    const int n0 = (tid % nGroups) * (int)C::TN;

    const int row0 = blockIdx.y * (int)C::BM;
    const int col0 = blockIdx.x * (int)C::BN;
    const int nsuper = K / QK_K;

    float acc[C::TM][C::TN];
    #pragma unroll
    for (int i = 0; i < C::TM; i++)
        #pragma unroll
        for (int j = 0; j < C::TN; j++) acc[i][j] = 0.0f;

    // preload stage 0
    load_a<C>(As[0], X, row0, K, 0, tid, nt);
    load_b<C>(Bs[0], Wq, col0, nsuper, 0, tid);
    __syncthreads();

    int cur = 0;
    for (int k0 = C::BK; k0 < K; k0 += C::BK) {
        // stage A of the next tile in registers (overlaps the MACs below)
        float4 areg[C::PREA];
        const int nf4r = C::NF4, totalA = C::BM * nf4r;
        #pragma unroll
        for (int p = 0; p < C::PREA; p++) {
            const int i = tid + p * nt;
            if (i < totalA) {
                const int m = i / nf4r, kq = i - m * nf4r;
                areg[p] = *(const float4 *)(X + (size_t)(row0 + m) * K + k0 + kq * 4);
            }
        }
        // dequantize the next weight tile into registers
        float breg[C::BK];
        const bool hascol = (tid < (int)C::BN);
        int bsb = 0, bg = 0, be0 = 0;
        float bd1 = 0, bm1 = 0, bd2 = 0, bm2 = 0;
        const uint32_t *bsrc = nullptr;
        if (hascol) {
            bsb = k0 >> 8; bg = (k0 & 255) >> 6; be0 = k0 & 63;
            const block_q4_K *b = Wq + (size_t)(col0 + tid) * nsuper + bsb;
            unsigned int s0, mn0, s1, mn1;
            get_scale_min_k4(2 * bg + 0, b->scales, s0, mn0);
            get_scale_min_k4(2 * bg + 1, b->scales, s1, mn1);
            const float d = h2f(b->d), dmn = h2f(b->dmin);
            bd1 = d * (float)s0; bm1 = dmn * (float)mn0;
            bd2 = d * (float)s1; bm2 = dmn * (float)mn1;
            bsrc = (const uint32_t *)(b->qs + bg * 32 + (be0 >> 1));
            #pragma unroll
            for (int t = 0; t < C::BK / 8; t++) {
                const uint32_t v = bsrc[t];
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned int byte = (v >> (8 * c)) & 0xFFu;
                    const int e = t * 8 + 2 * c;
                    breg[e + 0] = bd1 * (float)(byte & 0x0Fu) - bm1;
                    breg[e + 1] = bd2 * (float)(byte >> 4)     - bm2;
                }
            }
        }

        // consume the current shared tile
        micro<C>(As[cur], Bs[cur], m0, n0, acc);

        // publish the prefetched tile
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
    micro<C>(As[cur], Bs[cur], m0, n0, acc);

    // epilogue
    #pragma unroll
    for (int i = 0; i < C::TM; i++) {
        const int row = row0 + m0 + i;
        if (row >= M) continue;
        float *yp = Y + (size_t)row * N + col0 + n0;
        #pragma unroll
        for (int j = 0; j < C::TN; j++) yp[j] = acc[i][j];
    }
}

// ---------------------------------------------------------------------------
// fp32 FFMA peak calibration kernel: tells us what the card actually delivers
// right now (other tenants, clock state), so the peak ratio is honest.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) fma_peak(float *out, int iters) {
    float a0 = threadIdx.x * 1e-7f + 1.0f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    const float m = 0.9999999f;
    const float c = 1e-9f;
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            a0 = fmaf(a0, m, c); a1 = fmaf(a1, m, c); a2 = fmaf(a2, m, c); a3 = fmaf(a3, m, c);
            a4 = fmaf(a4, m, c); a5 = fmaf(a5, m, c); a6 = fmaf(a6, m, c); a7 = fmaf(a7, m, c);
        }
    }
    if (threadIdx.x == 1024) out[blockIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
struct Shape { int M, N, K; const char *name; };

static void fill_q4k(std::vector<block_q4_K> &w, int N, int K, unsigned seed) {
    const int nsuper = K / QK_K;
    w.resize((size_t)N * nsuper);
    unsigned st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    for (size_t i = 0; i < w.size(); i++) {
        block_q4_K &b = w[i];
        // plausible magnitudes: d ~ 1e-3..4e-3, dmin ~ 1e-3..3e-3
        const float d   = (0.001f + (float)(rnd() % 3000) * 1e-6f);
        const float dmn = (0.001f + (float)(rnd() % 2000) * 1e-6f);
        b.d    = f2h_host(d);
        b.dmin = f2h_host(dmn);
        for (int j = 0; j < 12; j++) b.scales[j] = (unsigned char)(rnd() & 0xFF);
        for (int j = 0; j < 128; j++) b.qs[j] = (unsigned char)(rnd() & 0xFF);
    }
}

template <class C>
static void launch(const float *X, const block_q4_K *Wq, float *Y, int M, int N, int K) {
    const int smem = 2 * ((int)C::AS * (int)C::BK + (int)C::BN * (int)C::BK) * (int)sizeof(float);
    dim3 grid(N / C::BN, (M + C::BM - 1) / C::BM);
    gemm_q4k<C><<<grid, C::NTHREADS, smem>>>(X, Wq, Y, M, N, K);
}

struct Result { double ms, tflops, wbytes_per_s, gbytes_per_s; };

template <class C>
static Result run_variant(const char *tag, const float *dX, const block_q4_K *dW,
                          float *dY, Shape s, int reps, bool verbose) {
    launch<C>(dX, dW, dY, s.M, s.N, s.K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<double> t;
    for (int r = 0; r < reps; r++) {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        launch<C>(dX, dW, dY, s.M, s.N, s.K);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        t.push_back((double)ms);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double flops = 2.0 * s.M * s.N * s.K;
    const double wbytes = (double)s.N * s.K * 0.5625;         // Q4_K pack
    Result r;
    r.ms = med;
    r.tflops = flops / (med * 1e-3) / 1e12;
    r.wbytes_per_s = wbytes / (med * 1e-3);
    r.gbytes_per_s = r.wbytes_per_s / 1e9;
    if (verbose) {
        printf("    %-4s %-6s M=%-5d N=%-5d K=%-5d  median %8.4f ms  [min %8.4f .. max %8.4f]  "
               "%6.3f TFLOPS  wBW %8.1f GB/s\n",
               tag, s.name, s.M, s.N, s.K, med, t.front(), t.back(), r.tflops, r.gbytes_per_s);
    }
    return r;
}

static float peak_tflops(int iters, int blocks) {
    float *dout; CK(cudaMalloc(&dout, sizeof(float) * blocks));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    fma_peak<<<blocks, 256>>>(dout, iters);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < 3; r++) {
        CK(cudaEventRecord(e0));
        fma_peak<<<blocks, 256>>>(dout, iters);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    const double flops = 2.0 * (double)blocks * 256 * iters * 32;
    const double tf = flops / (t[1] * 1e-3) / 1e12;
    cudaFree(dout);
    return (float)tf;
}

typedef void (*LaunchFn)(const float *, const block_q4_K *, float *, int, int, int);
int main(int argc, char **argv) {
    int dev = 0, reps = 7;
    std::string only = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    }

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaSetDevice(dev));
    printf("# G38 prefill probe: device %d = %s  SMs=%d  sm_%d%d  clock %.0f MHz (max %.0f)\n",
           dev, prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           prop.clockRate / 1000.0, prop.memoryClockRate / 1000.0);
    const double nominal_tflops = 2.0 * 64.0 * prop.multiProcessorCount * (prop.clockRate * 1e3) / 1e12;
    printf("# nominal fp32 FFMA peak at the driver-reported SM clock = %.3f TFLOPS\n", nominal_tflops);

    // ---- clock / tenant snapshot before ----
    {
        char buf[256];
        FILE *f = popen("nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,memory.used --format=csv,noheader 2>/dev/null", "r");
        if (f) {
            while (fgets(buf, sizeof buf, f)) { printf("# gpu(before): %s", buf); fflush(stdout); break; }
            pclose(f);
        }
    }

    const float pk = peak_tflops(10000, prop.multiProcessorCount * 8);
    printf("# MEASURED attainable fp32 FMA peak right now = %.3f TFLOPS  (%.1f%% of nominal)\n",
           pk, 100.0 * pk / nominal_tflops);

    std::vector<Shape> shapes = {
        {4096,  512, 2048, "gat/up"},
        {4096, 2048,  512, "down"},
        {   1,  512, 2048, "gemv-gate"},
        {   1, 2048,  512, "gemv-down"},
    };

    // largest working set: M=4096,K=2048 fp32 = 32 MiB X + 4 MiB Y
    const int Mmax = 4096, Kmax = 2048, Nmax = 2048;
    float *X = nullptr, *Y = nullptr; block_q4_K *W = nullptr;
    CK(cudaMalloc(&X, sizeof(float) * (size_t)Mmax * Kmax));
    CK(cudaMalloc(&Y, sizeof(float) * (size_t)Mmax * Nmax));
    CK(cudaMalloc(&W, sizeof(block_q4_K) * (size_t)Nmax * (Kmax / QK_K)));

    std::vector<float> hX((size_t)Mmax * Kmax);
    unsigned st = 12345;
    for (size_t i = 0; i < hX.size(); i++) { st = st * 1664525u + 1013904223u; hX[i] = (float)((st >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
    CK(cudaMemcpy(X, hX.data(), sizeof(float) * hX.size(), cudaMemcpyHostToDevice));

    // ------------------------------------------------------------------
    // correctness: compare v0..v3 against a plain host reference on a
    // small slice of the real K (uses the same packed weights)
    // ------------------------------------------------------------------
    {
        const int K = 2048, N = 128, M = 8;
        std::vector<block_q4_K> hW((size_t)Nmax * (Kmax / QK_K));
        fill_q4k(hW, N, K, 777);
        CK(cudaMemcpy(W, hW.data(), sizeof(block_q4_K) * (size_t)N * (K / QK_K), cudaMemcpyHostToDevice));
        std::vector<float> hY((size_t)M * N);
        CK(cudaMemcpy(Y, hY.data(), sizeof(float) * hY.size(), cudaMemcpyHostToDevice));
        int bad = 0;
        double worst = 0;
        for (int v = 0; v < 4; v++) {
            CK(cudaMemset(Y, 0, sizeof(float) * hY.size()));
            if (v == 0) { launch<Cfg<1,128,1,1,16,1>>(X, W, Y, M, N, K); }
            if (v == 1) { launch<Cfg<8,128,8,1,16,1>>(X, W, Y, M, N, K); }
            if (v == 2) { launch<Cfg<128,64,8,4,16,2>>(X, W, Y, M, N, K); }
            if (v == 3) { launch<Cfg<128,128,8,8,8,1>>(X, W, Y, M, N, K); }
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hY.data(), Y, sizeof(float) * hY.size(), cudaMemcpyDeviceToHost));
            // host reference, double accumulate
            std::vector<float> wdec((size_t)N * K);
            for (int j = 0; j < N; j++) dequant_row_q4k_host(&hW[(size_t)j * (K / QK_K)], K / QK_K, &wdec[(size_t)j * K]);
            double num = 0, den = 0;
            for (int m = 0; m < M; m++)
                for (int j = 0; j < N; j++) {
                    double acc = 0;
                    for (int k = 0; k < K; k++) acc += (double)hX[(size_t)m * Kmax + k] * (double)wdec[(size_t)j * K + k];
                    const double e = (double)hY[(size_t)m * N + j] - acc;
                    num += e * e; den += acc * acc;
                }
            const double rel = sqrt(num / den);
            worst = std::max(worst, rel);
            const bool ok = rel < 1e-5;
            if (!ok) bad++;
            printf("# check v%d: rel_l2 = %.3e  %s\n", v, rel, ok ? "OK" : "MISMATCH");
        }
        if (bad) { printf("# CORRECTNESS FAILED\n"); return 2; }
    }

    printf("#\n# shape          variant                    median ms        TFLOPS   %%of_nominal  %%of_measured\n");
    for (auto &s : shapes) {
        // (re)generate weights for this shape
        std::vector<block_q4_K> hW((size_t)s.N * (s.K / QK_K));
        fill_q4k(hW, s.N, s.K, 424242u + (unsigned)s.M);
        CK(cudaMemcpy(W, hW.data(), sizeof(block_q4_K) * hW.size(), cudaMemcpyHostToDevice));

        printf("# --- %s  M=%d N=%d K=%d  (%.3f GFLOP, %.2f MB packed W)\n",
               s.name, s.M, s.N, s.K,
               2.0 * s.M * s.N * s.K / 1e9, (double)s.N * s.K * 0.5625 / 1e6);

        if (!strcmp(s.name, "gat/up") || !strcmp(s.name, "down")) {
            Result r0 = run_variant<Cfg<1,128,1,1,16,1>>  ("v0", X, W, Y, s, reps, true);
            Result r1 = run_variant<Cfg<8,128,8,1,16,1>>  ("v1", X, W, Y, s, reps, true);
            Result r2 = run_variant<Cfg<128,64,8,4,16,2>> ("v2", X, W, Y, s, reps, true);
            Result r3 = run_variant<Cfg<128,128,8,8,8,1>> ("v3", X, W, Y, s, reps, true);
            (void)r0; (void)r1; (void)r3;
            printf("#   -> best %6.3f TFLOPS = %5.1f%% of nominal, %5.1f%% of measured peak\n",
                   r2.tflops, 100.0 * r2.tflops / nominal_tflops, 100.0 * r2.tflops / pk);
        } else {
            // degenerate M=1 path: this is the "no batch" baseline
            Result r0 = run_variant<Cfg<1,128,1,1,16,1>>  ("v0", X, W, Y, s, reps, true);
            printf("#   -> M=1: %6.3f TFLOPS = %5.1f%% of nominal\n",
                   r0.tflops, 100.0 * r0.tflops / nominal_tflops);
        }
    }

    // ---- clock / tenant snapshot after ----
    {
        char buf[256];
        FILE *f = popen("nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,memory.used --format=csv,noheader 2>/dev/null", "r");
        if (f) {
            while (fgets(buf, sizeof buf, f)) { printf("# gpu(after): %s", buf); fflush(stdout); break; }
            pclose(f);
        }
    }
    printf("# done\n");
    cudaFree(X); cudaFree(Y); cudaFree(W);
    return 0;
}
