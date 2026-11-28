/* g50_moe_selftest.cu -- G50 probe: batched (expert-parallel) MoE on real
 * weights, checked against the per-expert sequential path.
 *
 *   weights : /home/yu/g50/w_{gate,up,down}.bin  (128 real expert slabs of
 *             blk.0.ffn_{gate,up,down}_exps.weight, packed Q4_K / Q6_K,
 *             expert-major, exactly the g6 arena layout)
 *   routing : synthetic top-8 over 256 experts (partial Fisher-Yates, gate
 *             weights ~ -log(U) normalised), card 0 owns experts [0,128).
 *
 * Paths
 *   BATCH : orn_moe_group -> orn_gemm_q4k_rows(gate) -> _rows(up)
 *           -> orn_moe_swiglu -> orn_gemm_q6k_rows(down) -> orn_moe_scatter
 *           (6 launches per layer on this card, weights streamed once per
 *            expert M-tile)
 *   REF   : for each expert e: orn_moe_gather_x -> orn_gemm_q4k -> swiglu
 *           -> orn_gemm_q6k -> orn_moe_scatter  (the shipped per-expert
 *           sequential shape, 3 launches x 128 experts)
 *
 * Build (from engine/cuda):
 *   nvcc -O3 -std=c++17 -arch=sm_60 -o bin/g50-moe-selftest \
 *        gemm_q4k.cu moe_batch.cu g50_moe_selftest.cu
 * ASCII only.
 */
#include "gemm_q4k.cuh"
#include "moe_batch.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

#define QKK 256
#define BM  128

static int g_dev = 0;

static void ck(const char *what, cudaError_t e)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "FATAL|%s|cuda=%s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

/* ------------------------------------------------------------------ input */
static unsigned rng_state = 0x12345678u;
static unsigned xr(void)
{
    unsigned x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x; return x;
}
static float frand(void) { return (float)((xr() >> 8) + 0.5) / 16777216.0f; }

static unsigned char *read_file(const char *path, size_t *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL|open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = (unsigned char *)malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "FATAL|read %s\n", path); exit(2);
    }
    fclose(f); *n_out = (size_t)n; return b;
}

static void *to_dev(const void *h, size_t n)
{
    void *d = nullptr;
    ck("malloc", cudaMalloc(&d, n));
    ck("copy", cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    return d;
}

/* --------------------------------------------------------------- timing */
static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}

template <class F>
static double bench_ms(F f, int reps, cudaStream_t s)
{
    std::vector<double> t;
    for (int i = 0; i < reps + 2; i++) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, s);
        f();
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back((double)ms);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char **argv)
{
    int bat = 4096, reps = 9, nel = 128, ktop = 8, e0 = 0;
    const char *dir = "/home/yu/g50";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--batch") && i + 1 < argc) bat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) g_dev = atoi(argv[++i]);
    }
    ck("setdev", cudaSetDevice(g_dev));

    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, g_dev);

    char p[512];
    size_t nb_g, nb_u, nb_d;
    snprintf(p, sizeof p, "%s/w_gate.bin", dir);
    unsigned char *hg = read_file(p, &nb_g);
    snprintf(p, sizeof p, "%s/w_up.bin", dir);
    unsigned char *hu = read_file(p, &nb_u);
    snprintf(p, sizeof p, "%s/w_down.bin", dir);
    unsigned char *hd = read_file(p, &nb_d);

    /* shapes: gate/up  N=512 rows  K=2048 (8 x 144 B/row); down N=2048 K=512 */
    const int Nf = 512, Kf = 2048, Nd = 2048, Kd = 512;
    const size_t slab_g = (size_t)Nf * (Kf / QKK) * 144;
    const size_t slab_d = (size_t)Nd * (Kd / QKK) * 210;
    if (nb_g / slab_g < (size_t)nel || nb_u / slab_g < (size_t)nel ||
        nb_d / slab_d < (size_t)nel) {
        fprintf(stderr, "FATAL|weights too small for nel=%d\n", nel); return 2;
    }

    void *dWg = to_dev(hg, (size_t)nel * slab_g);
    void *dWu = to_dev(hu, (size_t)nel * slab_g);
    void *dWd = to_dev(hd, (size_t)nel * slab_d);
    free(hg); free(hu); free(hd);

    /* ---- routing (synthetic, uniform top-8 over 256 experts) ---------- */
    const size_t ntok = (size_t)bat;
    std::vector<int32_t> hidx(ntok * ktop);
    std::vector<float>   hw(ntok * ktop);
    {
        std::vector<int> perm(256);
        for (size_t t = 0; t < ntok; t++) {
            for (int i = 0; i < 256; i++) perm[i] = i;
            for (int j = 0; j < ktop; j++) {
                const int r = j + (int)(xr() % (unsigned)(256 - j));
                const int tmp = perm[j]; perm[j] = perm[r]; perm[r] = tmp;
                hidx[t * ktop + j] = perm[j];
                hw[t * ktop + j] = -logf(frand());
            }
            float s = 0.f;
            for (int j = 0; j < ktop; j++) s += hw[t * ktop + j];
            for (int j = 0; j < ktop; j++) hw[t * ktop + j] /= s;
        }
    }
    int32_t *dIdx = (int32_t *)to_dev(hidx.data(), ntok * ktop * 4);
    float   *dW   = (float *)to_dev(hw.data(), ntok * ktop * 4);

    cudaStream_t s; ck("stream", cudaStreamCreate(&s));

    /* ---- activations ------------------------------------------------- */
    float *dX = nullptr, *dY = nullptr, *dYref = nullptr;
    ck("m", cudaMalloc(&dX, ntok * Kf * 4));
    ck("m", cudaMalloc(&dY, ntok * Nd * 4));
    ck("m", cudaMalloc(&dYref, ntok * Nd * 4));
    {
        std::vector<float> hx(ntok * Kf);
        for (size_t i = 0; i < hx.size(); i++) hx[i] = frand() * 2.f - 1.f;
        ck("cp", cudaMemcpyAsync(dX, hx.data(), hx.size() * 4,
                                 cudaMemcpyHostToDevice, s));
    }

    /* ---- grouping ---------------------------------------------------- */
    int32_t *dCnt, *dOff, *dCur, *dTok, *dSlot;
    float *dSel;
    ck("m", cudaMalloc(&dCnt, (nel + 1) * 4));
    ck("m", cudaMalloc(&dOff, (nel + 1) * 4));
    ck("m", cudaMalloc(&dCur, nel * 4));
    ck("m", cudaMalloc(&dTok, ntok * ktop * 4));
    ck("m", cudaMalloc(&dSlot, ntok * ktop * 4));
    ck("m", cudaMalloc(&dSel, ntok * ktop * 4));

    int cap0 = (int)((ntok * ktop / nel) * 3 + BM);
    if (cap0 > (int)ntok) cap0 = (int)ntok;
    int rc = orn_moe_group(dIdx, dW, bat, ktop, e0, nel, cap0,
                           dCnt, dOff, dCur, dTok, dSlot, dSel, s);
    if (rc) { fprintf(stderr, "FATAL|group rc=%d\n", rc); return 2; }
    std::vector<int32_t> hCnt(nel + 1);
    ck("cp", cudaMemcpyAsync(hCnt.data(), dCnt, nel * 4,
                             cudaMemcpyDeviceToHost, s));
    ck("sync", cudaStreamSynchronize(s));
    int maxc = 0; long long tot = 0;
    for (int e = 0; e < nel; e++) { maxc = std::max(maxc, (int)hCnt[e]); tot += hCnt[e]; }
    int cap = ((maxc + BM - 1) / BM) * BM;
    const int mtiles = cap / BM;

    /* re-group with the exact cap (cheap, and makes tok[] consistent) */
    ck("free", cudaFree(dTok)); ck("free", cudaFree(dSel));
    ck("free", cudaFree(dSlot));
    const size_t nslot = (size_t)nel * cap;
    ck("m", cudaMalloc(&dTok, nslot * 4));
    ck("m", cudaMalloc(&dSlot, nslot * 4));
    ck("m", cudaMalloc(&dSel, nslot * 4));
    rc = orn_moe_group(dIdx, dW, bat, ktop, e0, nel, cap,
                       dCnt, dOff, dCur, dTok, dSlot, dSel, s);
    if (rc) { fprintf(stderr, "FATAL|group2 rc=%d\n", rc); return 2; }
    ck("sync", cudaStreamSynchronize(s));

    /* ---- gathered buffers -------------------------------------------- */
    float *dG, *dU, *dA, *dD, *dXg;
    ck("m", cudaMalloc(&dG, nslot * Nf * 4));
    ck("m", cudaMalloc(&dU, nslot * Nf * 4));
    ck("m", cudaMalloc(&dA, nslot * Nf * 4));
    ck("m", cudaMalloc(&dD, nslot * Nd * 4));
    ck("m", cudaMalloc(&dXg, (size_t)cap * Kf * 4));

    const size_t wbytes = (size_t)nel * (2 * slab_g + slab_d);   /* per layer */

    /* ---- stage-by-stage debug (G50_STAGE=1) --------------------------- */
    if (getenv("G50_STAGE")) {
        std::vector<float> b_g(nslot * Nf), r_g(nslot * Nf);
        std::vector<float> b_a(nslot * Nf), r_a(nslot * Nf);
        std::vector<float> b_d(nslot * Nd), r_d(nslot * Nd);
        std::vector<float> b_y(ntok * Nd), r_y(ntok * Nd);
        std::vector<int32_t> tk(nslot), of2(nel);
        orn_moe_group(dIdx, dW, bat, ktop, e0, nel, cap, dCnt, dOff, dCur, dTok, dSlot, dSel, s);
        ck("cp", cudaMemcpyAsync(tk.data(), dTok, nslot * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(of2.data(), dOff, nel * 4, cudaMemcpyDeviceToHost, s));
        {
            std::vector<int32_t> sl(nslot);
            ck("cp", cudaMemcpyAsync(sl.data(), dSlot, nslot * 4, cudaMemcpyDeviceToHost, s));
            ck("sync", cudaStreamSynchronize(s));
            long long badslot = 0, nslot2 = 0;
            for (int e = 0; e < nel; e++)
                for (int r = 0; r < hCnt[e]; r++) {
                    nslot2++;
                    if (sl[of2[e] + r] != e * cap + r) badslot++;
                }
            printf("STAGE slot entries=%lld bad=%lld | e0 %d %d | e1 %d %d\n",
                   nslot2, badslot, sl[of2[0]], sl[of2[0] + 1],
                   sl[of2[1]], sl[of2[1] + 1]);
        }
        orn_gemm_q4k_rows(dWg, Kf / QKK, dX, dG, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_gemm_q4k_rows(dWu, Kf / QKK, dX, dU, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_moe_swiglu(dG, dU, dA, nslot * (size_t)Nf, s);
        ck("sync", cudaStreamSynchronize(s));
        orn_gemm_q6k_rows(dWd, Kd / QKK, dA, dD, dSlot, dOff, dCnt,
                          nel, cap, mtiles, Nd, Kd, s);
        ck("sync", cudaStreamSynchronize(s));
        cudaMemsetAsync(dY, 0, ntok * Nd * 4, s);
        orn_moe_scatter(dD, dTok, dSel, dOff, dCnt, dY, nel, cap, bat, Nd, s);
        ck("cp", cudaMemcpyAsync(b_g.data(), dG, b_g.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(b_a.data(), dA, b_a.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(b_d.data(), dD, b_d.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(b_y.data(), dY, b_y.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("sync", cudaStreamSynchronize(s));

        for (int e = 0; e < nel; e++) {
            if (hCnt[e] <= 0) continue;
            orn_moe_gather_x(dX, dTok, dOff + e, dCnt + e, dXg, 1, cap, Kf, s);
            orn_gemm_q4k((const char *)dWg + (size_t)e * slab_g, dXg,
                         dG + (size_t)e * cap * Nf, hCnt[e], Nf, Kf, s);
            orn_gemm_q4k((const char *)dWu + (size_t)e * slab_g, dXg,
                         dU + (size_t)e * cap * Nf, hCnt[e], Nf, Kf, s);
            orn_moe_swiglu(dG + (size_t)e * cap * Nf, dU + (size_t)e * cap * Nf,
                           dA + (size_t)e * cap * Nf, (size_t)hCnt[e] * Nf, s);
            orn_gemm_q6k((const char *)dWd + (size_t)e * slab_d,
                         dA + (size_t)e * cap * Nf, dD + (size_t)e * cap * Nd,
                         hCnt[e], Nd, Kd, s);
        }
        cudaMemsetAsync(dYref, 0, ntok * Nd * 4, s);
        orn_moe_scatter(dD, dTok, dSel, dOff, dCnt, dYref, nel, cap, bat, Nd, s);
        ck("cp", cudaMemcpyAsync(r_g.data(), dG, r_g.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(r_a.data(), dA, r_a.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(r_d.data(), dD, r_d.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("cp", cudaMemcpyAsync(r_y.data(), dYref, r_y.size() * 4, cudaMemcpyDeviceToHost, s));
        ck("sync", cudaStreamSynchronize(s));

        struct { const char *nm; const std::vector<float> *x, *y; int ncol; }
        st[4] = { { "gate", &b_g, &r_g, Nf }, { "act", &b_a, &r_a, Nf },
                  { "down", &b_d, &r_d, Nd }, { "scatter", &b_y, &r_y, Nd } };
        for (int k = 0; k < 4; k++) {
            double se = 0, sr = 0, mx = 0, sum_b = 0;
            for (int e = 0; e < 6; e++) {
                const int rows = (k == 3) ? bat : hCnt[e];
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < st[k].ncol; c++) {
                        const size_t i = (k == 3) ? (size_t)r * st[k].ncol + c
                                                  : (size_t)(e * cap + r) * st[k].ncol + c;
                        const double xv = (*st[k].x)[i], yv = (*st[k].y)[i];
                        se += (xv - yv) * (xv - yv); sr += yv * yv; sum_b += xv;
                        if (fabs(xv - yv) > mx) mx = fabs(xv - yv);
                    }
            }
            printf("STAGE %-7s rel_l2 %.3e max %.3e sum_b %.6f\n", st[k].nm,
                   sqrt(se / (sr > 0 ? sr : 1)), mx, sum_b);
            if (k == 2 || k == 0) {
                for (int e = 0; e < 4; e++) {
                    double e2 = 0, r2 = 0, v0a = 0, v0b = 0;
                    for (int r = 0; r < hCnt[e]; r++)
                        for (int c = 0; c < st[k].ncol; c++) {
                            const size_t i = (size_t)(e * cap + r) * st[k].ncol + c;
                            e2 += ((*st[k].x)[i] - (*st[k].y)[i]) * ((*st[k].x)[i] - (*st[k].y)[i]);
                            r2 += (double)(*st[k].y)[i] * (*st[k].y)[i];
                        }
                    v0a = (*st[k].x)[(size_t)(e * cap) * st[k].ncol];
                    v0b = (*st[k].y)[(size_t)(e * cap) * st[k].ncol];
                    printf("   %s e=%d cnt=%d rel %.3e  y_b %.6f y_r %.6f\n", st[k].nm, e,
                           hCnt[e], sqrt(e2 / (r2 > 0 ? r2 : 1)), v0a, v0b);
                }
            }
        }
    }

    /* ---- BATCH path -------------------------------------------------- */
    auto group_now = [&]() {
        orn_moe_group(dIdx, dW, bat, ktop, e0, nel, cap, dCnt, dOff, dCur, dTok, dSlot, dSel, s);
    };
    auto batch_path = [&]() {
        orn_gemm_q4k_rows(dWg, Kf / QKK, dX, dG, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_gemm_q4k_rows(dWu, Kf / QKK, dX, dU, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_moe_swiglu(dG, dU, dA, nslot * (size_t)Nf, s);
        ck("sync", cudaStreamSynchronize(s));
        orn_gemm_q6k_rows(dWd, Kd / QKK, dA, dD, dSlot, dOff, dCnt,
                          nel, cap, mtiles, Nd, Kd, s);
        ck("sync", cudaStreamSynchronize(s));
        cudaMemsetAsync(dY, 0, ntok * Nd * 4, s);
        orn_moe_scatter(dD, dTok, dSel, dOff, dCnt, dY, nel, cap, bat, Nd, s);
    };
    batch_path();
    ck("sync", cudaStreamSynchronize(s));

    /* ---- GEMM-only (no group / no swiglu / no scatter) --------------- */
    auto gemm_only = [&]() {
        orn_gemm_q4k_rows(dWg, Kf / QKK, dX, dG, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_gemm_q4k_rows(dWu, Kf / QKK, dX, dU, dTok, dOff, dCnt,
                          nel, cap, mtiles, Nf, Kf, s);
        orn_gemm_q6k_rows(dWd, Kd / QKK, dA, dD, dSlot, dOff, dCnt,
                          nel, cap, mtiles, Nd, Kd, s);
    };

    /* ---- REF path: one launch set per expert (the shipped shape) ------ */
    auto ref_seq = [&]() {
        for (int e = 0; e < nel; e++) {
            const int ce = hCnt[e];
            if (ce <= 0) continue;
            /* one-expert view: rows are tok[off[e] .. off[e]+cnt[e]) */
            float *gg = dG + (size_t)e * cap * Nf;
            float *ug = dU + (size_t)e * cap * Nf;
            float *ag = dA + (size_t)e * cap * Nf;
            float *dg = dD + (size_t)e * cap * Nd;
            orn_moe_gather_x(dX, dTok, dOff + e, dCnt + e, dXg, 1, cap, Kf, s);
            orn_gemm_q4k((const char *)dWg + (size_t)e * slab_g, dXg, gg, ce, Nf, Kf, s);
            orn_gemm_q4k((const char *)dWu + (size_t)e * slab_g, dXg, ug, ce, Nf, Kf, s);
            orn_moe_swiglu(gg, ug, ag, (size_t)ce * Nf, s);
            orn_gemm_q6k((const char *)dWd + (size_t)e * slab_d, ag, dg, ce, Nd, Kd, s);
        }
        cudaMemsetAsync(dYref, 0, ntok * Nd * 4, s);
        orn_moe_scatter(dD, dTok, dSel, dOff, dCnt, dYref, nel, cap, bat, Nd, s);
    };
    ref_seq();
    ck("sync", cudaStreamSynchronize(s));

    /* ---- correctness: batched vs per-expert -------------------------- */
    std::vector<float> hA(ntok * Nd), hB(ntok * Nd);
    group_now();
    batch_path();
    ck("cp", cudaMemcpyAsync(hA.data(), dY, hA.size() * 4, cudaMemcpyDeviceToHost, s));
    ck("sync", cudaStreamSynchronize(s));
    ref_seq();
    ck("cp", cudaMemcpyAsync(hB.data(), dYref, hB.size() * 4, cudaMemcpyDeviceToHost, s));
    ck("sync", cudaStreamSynchronize(s));
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < hA.size(); i++) {
        const double a = hA[i], b = hB[i];
        se += (a - b) * (a - b); sr += b * b;
        const double ad = fabs(a - b); if (ad > mx) mx = ad;
    }
    const double rel = sqrt(se / (sr > 0 ? sr : 1.0));

    /* ---- shared expert (dense, 3 launches instead of ~120) ----------- */
    const int Nsh = 256, Ksh = 2048;
    float *dShG, *dShA, *dShO;
    ck("m", cudaMalloc(&dShG, ntok * Nsh * 4));
    ck("m", cudaMalloc(&dShA, ntok * Nsh * 4));
    ck("m", cudaMalloc(&dShO, ntok * Nd * 4));
    auto shared_path = [&]() {
        orn_gemm_q4k(dWg, dX, dShG, bat, Nsh, Ksh, s);
        orn_gemm_q4k(dWu, dX, dShA, bat, Nsh, Ksh, s);
        orn_moe_swiglu(dShG, dShA, dShG, (size_t)bat * Nsh, s);
        orn_gemm_q6k_ex(dWd, Kd / QKK, dShG, dShO, bat, Nd, 256, s);
    };
    shared_path();
    ck("sync", cudaStreamSynchronize(s));

    /* ---- timings ----------------------------------------------------- */
    const double t_all  = bench_ms([&]() { group_now(); batch_path(); }, reps, s);
    const double t_gemm = bench_ms(gemm_only,   reps, s);
    const double t_ref  = bench_ms([&]() { group_now(); ref_seq(); }, reps, s);
    const double t_sh   = bench_ms(shared_path, reps, s);
    const double t_group = bench_ms([&]() {
        orn_moe_group(dIdx, dW, bat, ktop, e0, nel, cap, dCnt, dOff, dCur, dTok, dSlot, dSel, s);
    }, reps, s);
    const double t_swiglu = bench_ms([&]() {
        orn_moe_swiglu(dG, dU, dA, nslot * (size_t)Nf, s);
    }, reps, s);
    const double t_scatter = bench_ms([&]() {
        cudaMemsetAsync(dY, 0, ntok * Nd * 4, s);
        orn_moe_scatter(dD, dTok, dSel, dOff, dCnt, dY, nel, cap, bat, Nd, s);
    }, reps, s);

    /* ---- report ------------------------------------------------------ */
    const double pairs = (double)tot;                 /* token-expert pairs */
    const double flop_gate = pairs * (double)Nf * (double)Kf * 2.0;
    const double flop_down = pairs * (double)Nd * (double)Kd * 2.0;
    const double flop = flop_gate * 2.0 + flop_down;  /* gate + up + down */
    const double gb = (double)wbytes / 1e9;
    const double gb_issued = gb * (double)mtiles;     /* weights per M-tile */

    printf("# G50 batched MoE | dev=%s SMs=%d sm_%d%d | batch=%d nel=%d topk=%d\n",
           pr.name, pr.multiProcessorCount, pr.major, pr.minor, bat, nel, ktop);
    printf("# smem/kernel=%d B | mtiles=%d cap=%d | pairs=%lld (%.1f/expert, max %d)\n",
           orn_gemm_smem_bytes(), mtiles, cap, tot, pairs / nel, maxc);
    printf("# weight bytes/layer/card = %.1f MB unique, x%d M-tile pass = %.1f MB issued\n",
           gb * 1e3, mtiles, gb_issued * 1e3);
    printf("CORRECT rel_l2 %.3e  max_abs %.3e\n", rel, mx);
    printf("TIME   batch_all %.3f ms | gemm_only %.3f ms | group %.3f | swiglu %.3f"
           " | scatter %.3f | ref_perexp %.3f ms\n",
           t_all, t_gemm, t_group, t_swiglu, t_scatter, t_ref);
    printf("FLOP   %.1f GFLOP/card/layer (gate+up+down) -> %.2f TFLOPS in gemm_only,"
           " %.2f TFLOPS in batch_all\n",
           flop / 1e9, flop / (t_gemm * 1e9), flop / (t_all * 1e9));
    printf("BANDWIDTH unique %.1f GB/s (%.1f GB/s issued) over batch_all;"
           " %.1f GB/s issued over gemm_only\n",
           gb / (t_all * 1e-3), gb_issued / (t_all * 1e-3),
           gb_issued / (t_gemm * 1e-3));
    printf("SHARED dense N=256 K=2048 + N=2048 K=256 : %.3f ms/layer (3 launches)\n", t_sh);
    {
        const double layer = t_all + t_sh;
        printf("LAYER  MoE %.3f ms + shared %.3f ms = %.3f ms/layer/card\n",
               t_all, t_sh, layer);
        printf("PREFILL synthetic 40 layers: %.3f s for %d tokens -> %.1f tok/s"
               " (MoE+shared only, no attention)\n",
               40.0 * layer / 1e3, bat, (double)bat / (40.0 * layer / 1e3));
        printf("SPEEDUP vs per-expert sequential: %.2fx (%.3f -> %.3f ms)\n",
               t_ref / t_all, t_ref, t_all);
    }
    printf("done\n");
    return 0;
}
