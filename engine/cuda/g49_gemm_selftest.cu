/* g49_gemm_selftest.cu -- G49 acceptance harness for engine/cuda/gemm_q4k.cu.
 *
 * Standalone main(), new file, nothing in the engine touched.  It links
 * gemm_q4k.cu and checks it against a host fp32/double reference on REAL
 * weights sliced out of ornith-q4.gguf by g49_extract.py:
 *
 *   w_q4k_gate.bin  blk.0.ffn_gate_exps.weight, expert 0 : 512 x 2048 Q4_K
 *   w_q6k_down.bin  blk.0.ffn_down_exps.weight, expert 0 : 2048 x 512 Q6_K
 *
 * which are exactly the per-card EP2 slab shapes the engine packs
 * (T_GE rows=nf 512, cols=ne 2048; T_DE rows=ne 2048, cols=nf 512).
 *
 * For each M in {128, 512, 4096}: rel_l2 versus the reference and TFLOPS.
 *
 * Build:
 *   nvcc -O3 -std=c++17 -arch=sm_60 -Xptxas -v g49_gemm_selftest.cu \
 *        gemm_q4k.cu -o g49_gemm_selftest
 *
 * ASCII only.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "gemm_q4k.cuh"

#define QK_K 256

static uint16_t f2h_host(float f)
{
    unsigned u; memcpy(&u, &f, 4);
    const unsigned short s = (unsigned short)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xFFu) - 127;
    const unsigned m = u & 0x7FFFFFu;
    if (e < -14) return s;
    if (e > 15)  return (unsigned short)(s | 0x7C00u);
    return (unsigned short)(s | ((unsigned)(e + 15) << 10) | (m >> 13));
}

/* mirrors engine/src/dequant.c f16_to_f32 */
static float h2f_host(unsigned short h)
{
    unsigned s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)        v = (float)m * 5.9604644775390625e-08f;
    else if (e == 31)  v = m ? NAN : INFINITY;
    else               v = (float)(m | 0x400u) * ldexpf(1.0f, (int)e - 25);
    return s ? -v : v;
}

static void get_scale_min_k4_host(int j, const unsigned char *q, unsigned &d, unsigned &m)
{
    if (j < 4) {
        d = (unsigned)(q[j] & 63);
        m = (unsigned)(q[j + 4] & 63);
    } else {
        d = (unsigned)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (unsigned)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* dequantize nrows x K of packed Q4_K (nrows rows, nsuper blocks each) */
static void deq_q4k_host(const unsigned char *src, int stride_blk, int nrows, int nsuper,
                         int row_begin, int row_end, float *dst)
{
    for (int r = row_begin; r < row_end; r++) {
        float *out = dst + (size_t)(r - row_begin) * (size_t)(nsuper * QK_K);
        for (int i = 0; i < nsuper; i++) {
            const unsigned char *blk = src + (size_t)(((size_t)r * stride_blk + i) * 144);
            const float d   = h2f_host((unsigned short)(blk[0] | (blk[1] << 8)));
            const float dmn = h2f_host((unsigned short)(blk[2] | (blk[3] << 8)));
            const unsigned char *scales = blk + 4;
            const unsigned char *q = blk + 16;
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                unsigned sc, m;
                float d1, m1, d2, m2;
                get_scale_min_k4_host(is + 0, scales, sc, m);
                d1 = d * (float)sc; m1 = dmn * (float)m;
                get_scale_min_k4_host(is + 1, scales, sc, m);
                d2 = d * (float)sc; m2 = dmn * (float)m;
                for (int l = 0; l < 32; l++) *out++ = d1 * (float)(q[l] & 0x0Fu) - m1;
                for (int l = 0; l < 32; l++) *out++ = d2 * (float)(q[l] >> 4) - m2;
                q += 32;
                is += 2;
            }
        }
    }
}

/* mirrors engine/src/dequant.c dequant_q6_K */
static void deq_q6k_host(const unsigned char *src, int stride_blk, int nrows, int nsuper,
                         int row_begin, int row_end, float *dst)
{
    for (int r = row_begin; r < row_end; r++) {
        float *out = dst + (size_t)(r - row_begin) * (size_t)(nsuper * QK_K);
        for (int i = 0; i < nsuper; i++) {
            const unsigned char *blk = src + (size_t)(((size_t)r * stride_blk + i) * 210);
            const unsigned char *ql = blk;
            const unsigned char *qh = blk + 128;
            const signed char   *sc = (const signed char *)(blk + 192);
            const float d = h2f_host((unsigned short)(blk[208] | (blk[209] << 8)));
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    out[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    out[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    out[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    out[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                out += 128;
                ql  += 64;
                qh  += 32;
                sc  += 8;
            }
        }
    }
}


#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    printf("CUDA ERROR %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_e)); \
    exit(1); } } while (0)

__global__ void __launch_bounds__(256) fma_peak_k(float *out, int iters)
{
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

static float peak_tflops(int iters, int blocks)
{
    float *dout; CK(cudaMalloc(&dout, sizeof(float) * blocks));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    fma_peak_k<<<blocks, 256>>>(dout, iters);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < 3; r++) {
        CK(cudaEventRecord(e0));
        fma_peak_k<<<blocks, 256>>>(dout, iters);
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

static std::vector<unsigned char> slurp(const char *path, size_t want)
{
    FILE *f = fopen(path, "rb");
    if (!f) { printf("# FATAL cannot open %s\n", path); exit(3); }
    std::vector<unsigned char> v(want);
    const size_t n = fread(v.data(), 1, want, f);
    fclose(f);
    if (n != want) { printf("# FATAL %s short read %zu / %zu\n", path, n, want); exit(3); }
    return v;
}

struct Case {
    const char *tag;
    int M, N, K;
    const char *wfile;
    int is_q6;
    size_t wbytes;
};

/* rel_l2 of kernel output vs host double reference, over cols [0,nchk) */
static double rel_l2_check(Case &c, const std::vector<unsigned char> &hW,
                           const std::vector<float> &hX, const std::vector<float> &hY,
                           int nchk)
{
    const int nsuper = c.K / QK_K;
    const int blk    = c.is_q6 ? 210 : 144;
    std::vector<float> wdec((size_t)nchk * (size_t)c.K);
    if (c.is_q6) deq_q6k_host(hW.data(), nsuper, c.N, nsuper, 0, nchk, wdec.data());
    else         deq_q4k_host(hW.data(), nsuper, c.N, nsuper, 0, nchk, wdec.data());
    (void)blk;
    double num = 0.0, den = 0.0;
    for (int m = 0; m < c.M; m++) {
        for (int j = 0; j < nchk; j++) {
            const float *w = &wdec[(size_t)j * c.K];
            const float *x = &hX[(size_t)m * c.K];
            double acc = 0.0;
            for (int k = 0; k < c.K; k++) acc += (double)x[k] * (double)w[k];
            const double err = (double)hY[(size_t)m * c.N + j] - acc;
            num += err * err;
            den += acc * acc;
        }
    }
    return sqrt(num / den);
}

/* debug: tiny M, print kernel vs reference side by side */
static void dbg_case(void *dW4, void *dX, void *dY, const std::vector<unsigned char> &hW4)
{
    const int M = 8, N = 512, K = 2048;
    std::vector<float> hX((size_t)M * K);
    unsigned st = 999u;
    for (size_t i = 0; i < hX.size(); i++) { st = st * 1664525u + 1013904223u; hX[i] = (float)((st >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
    CK(cudaMemcpy(dX, hX.data(), sizeof(float) * hX.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(dY, 0, sizeof(float) * (size_t)M * N));
    int rc = orn_gemm_q4k(dW4, (const float *)dX, (float *)dY, M, N, K, 0);
    printf("# dbg launch rc=%d\n", rc);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> hY((size_t)M * N);
    CK(cudaMemcpy(hY.data(), dY, sizeof(float) * hY.size(), cudaMemcpyDeviceToHost));
    std::vector<float> wdec((size_t)8 * K);
    deq_q4k_host(hW4.data(), K / QK_K, N, K / QK_K, 0, 8, wdec.data());
    for (int m = 0; m < 2; m++) {
        for (int j = 0; j < 4; j++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)hX[(size_t)m * K + k] * (double)wdec[(size_t)j * K + k];
            printf("# dbg m=%d j=%d  kern=%12.6f  ref=%12.6f\n", m, j, hY[(size_t)m * N + j], (float)acc);
        }
    }
    /* also: does column j of Y match reference row j' for some shift? */
    for (int m = 0; m < 1; m++) {
        for (int j = 0; j < 3; j++) {
            double best = 1e30; int bj = -1;
            for (int j2 = 0; j2 < 8; j2++) {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double)hX[(size_t)m * K + k] * (double)wdec[(size_t)j2 * K + k];
                const double e = fabs(acc - (double)hY[(size_t)m * N + j]);
                if (e < best) { best = e; bj = j2; }
            }
            printf("# dbg col %d best ref row %d (err %.4f)\n", j, bj, best);
        }
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "--dbg")) {
        cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); CK(cudaSetDevice(0));
        const size_t n4 = (size_t)512 * 8 * 144;
        std::vector<unsigned char> hW4 = slurp("/home/yu/g49/w_q4k_gate.bin", n4);
        void *dW = nullptr, *dX = nullptr, *dY = nullptr;
        CK(cudaMalloc(&dW, n4)); CK(cudaMalloc(&dX, sizeof(float) * 8 * 2048)); CK(cudaMalloc(&dY, sizeof(float) * 8 * 512));
        CK(cudaMemcpy(dW, hW4.data(), n4, cudaMemcpyHostToDevice));
        dbg_case(dW, dX, dY, hW4);
        return 0;
    }
    int dev = 0, reps = 5;
    const char *wq4 = "/home/yu/g49/w_q4k_gate.bin";
    const char *wq6 = "/home/yu/g49/w_q6k_down.bin";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--q4") && i + 1 < argc) wq4 = argv[++i];
        else if (!strcmp(argv[i], "--q6") && i + 1 < argc) wq6 = argv[++i];
    }

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaSetDevice(dev));
    printf("# G49 gemm_q4k selftest: device %d = %s  SMs=%d  sm_%d%d  clock %.0f MHz\n",
           dev, prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           prop.clockRate / 1000.0);
    const double nominal = 2.0 * 64.0 * prop.multiProcessorCount * (prop.clockRate * 1e3) / 1e12;
    printf("# nominal fp32 FFMA peak at driver clock = %.3f TFLOPS ; smem/kernel = %d B\n",
           nominal, orn_gemm_smem_bytes());
    const float pk = peak_tflops(10000, prop.multiProcessorCount * 8);
    printf("# MEASURED attainable fp32 FMA peak right now = %.3f TFLOPS (%.1f%% of nominal)\n",
           pk, 100.0 * pk / nominal);

    const size_t n4 = (size_t)512 * 8 * 144;      /* 512 rows x 2048 K, Q4_K */
    const size_t n6 = (size_t)2048 * 2 * 210;     /* 2048 rows x 512 K, Q6_K */
    std::vector<unsigned char> hW4 = slurp(wq4, n4);
    std::vector<unsigned char> hW6 = slurp(wq6, n6);

    void *dW4 = nullptr, *dW6 = nullptr, *dX = nullptr, *dY = nullptr;
    CK(cudaMalloc(&dW4, n4)); CK(cudaMalloc(&dW6, n6));
    CK(cudaMalloc(&dX, sizeof(float) * (size_t)4096 * 2048));
    CK(cudaMalloc(&dY, sizeof(float) * (size_t)4096 * 2048));
    CK(cudaMemcpy(dW4, hW4.data(), n4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW6, hW6.data(), n6, cudaMemcpyHostToDevice));

    std::vector<int> Mlist = {128, 512, 4096};
    int ms_arr[3] = {128, 512, 4096};
    (void)Mlist;

    for (int pass = 0; pass < 2; pass++) {
        const bool is_q6 = (pass == 1);
        std::vector<Case> cases;
        for (int a = 0; a < 3; a++) {
            Case c;
            if (!is_q6) {
                c.tag = "q4k gate/up"; c.M = ms_arr[a]; c.N = 512; c.K = 2048;
                c.wfile = wq4; c.is_q6 = 0; c.wbytes = n4;
            } else {
                c.tag = "q6k down";    c.M = ms_arr[a]; c.N = 2048; c.K = 512;
                c.wfile = wq6; c.is_q6 = 1; c.wbytes = n6;
            }
            cases.push_back(c);
        }
        printf("#\n# ===== %s =====\n", is_q6 ? "Q6_K (ffn_down / lm_head type)"
                                               : "Q4_K (ffn_gate / ffn_up type)");
        for (size_t ci = 0; ci < cases.size(); ci++) {
            Case &c = cases[ci];
            const float *X = (const float *)dX;
            float *Y = (float *)dY;
            const void *W = is_q6 ? dW6 : dW4;
            const size_t xsz = sizeof(float) * (size_t)c.M * c.K;
            std::vector<float> hX((size_t)c.M * c.K);
            unsigned st = 12345u + (unsigned)c.M;
            for (size_t i = 0; i < hX.size(); i++) {
                st = st * 1664525u + 1013904223u;
                hX[i] = (float)((st >> 8) & 0xFFFF) / 32768.0f - 1.0f;
            }
            CK(cudaMemcpy(dX, hX.data(), xsz, cudaMemcpyHostToDevice));
            CK(cudaMemset(dY, 0, sizeof(float) * (size_t)c.M * c.N));

            int rc = is_q6 ? orn_gemm_q6k(W, X, Y, c.M, c.N, c.K, 0)
                           : orn_gemm_q4k(W, X, Y, c.M, c.N, c.K, 0);
            if (rc != 0) { printf("# FATAL launch rc=%d\n", rc); return 3; }
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());

            std::vector<float> hY((size_t)c.M * c.N);
            CK(cudaMemcpy(hY.data(), dY, sizeof(float) * hY.size(), cudaMemcpyDeviceToHost));
            const int nchk = (c.M <= 128) ? c.N : 64;
            const double rel = rel_l2_check(c, is_q6 ? hW6 : hW4, hX, hY, nchk);

            std::vector<double> t;
            for (int r = 0; r < reps; r++) {
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                CK(cudaEventRecord(e0));
                if (is_q6) orn_gemm_q6k(W, X, Y, c.M, c.N, c.K, 0);
                else       orn_gemm_q4k(W, X, Y, c.M, c.N, c.K, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                t.push_back((double)ms);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
            std::sort(t.begin(), t.end());
            const double med = t[t.size() / 2];
            const double tf = 2.0 * c.M * c.N * c.K / (med * 1e-3) / 1e12;
            printf("%-11s M=%-5d N=%-5d K=%-5d  median %8.4f ms [%.4f..%.4f]  "
                   "%6.3f TFLOPS = %5.1f%%nom / %5.1f%%meas  rel_l2(cols=%d) %.3e  %s\n",
                   c.tag, c.M, c.N, c.K, med, t.front(), t.back(), tf,
                   100.0 * tf / nominal, 100.0 * tf / pk, nchk, rel,
                   (rel < 1e-5) ? "OK" : "MISMATCH");
            if (!(rel < 1e-5)) { printf("# CORRECTNESS FAILED\n"); return 2; }
        }
    }

    /* shape rejection: K not a whole number of 256-blocks must refuse */
    {
        float *y = (float *)dY;
        const int rc = orn_gemm_q4k(dW4, (const float *)dX, y, 8, 512, 192, 0);
        printf("#\n# guard: orn_gemm_q4k(K=192) -> rc=%d (expect -1)\n", rc);
        if (rc != -1) { printf("# GUARD FAILED\n"); return 4; }
    }

    printf("# done\n");
    cudaFree(dW4); cudaFree(dW6); cudaFree(dX); cudaFree(dY);
    return 0;
}
