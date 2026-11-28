/* dbg_g50.cu -- reproduce the G50 driver's down-GEMM mismatch in isolation.
 * 3 experts, cnt {82,60,82}, cap=128 (mtiles=1), token map arbitrary.
 * Compares orn_gemm_q4k_rows / orn_gemm_q6k_rows against per-expert launches.
 * ASCII only. */
#include "gemm_q4k.cuh"
#include "moe_batch.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static unsigned st = 99991u;
static float fr(void) { st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                        return (float)((st >> 8) + 0.5) / 16777216.0f * 2.f - 1.f; }

static void run(const char *tag, const char *wpath, int kind, int N, int K,
                int nblk, int cap, int nel, int *cnt, int *off, int ntot)
{
    const size_t slab = (size_t)N * (K / 256) * nblk;
    unsigned char *h = (unsigned char *)malloc(slab * nel);
    FILE *f = fopen(wpath, "rb");
    if (!f || fread(h, 1, slab * nel, f) != slab * nel) { printf("FATAL %s\n", wpath); return; }
    fclose(f);
    void *dW; cudaMalloc(&dW, slab * nel);
    cudaMemcpy(dW, h, slab * nel, cudaMemcpyHostToDevice);
    free(h);

    const int Mtok = (kind == 4) ? 2048 : nel * cap;   /* down: A is slot-major */
    std::vector<float> hx((size_t)Mtok * K);
    for (auto &v : hx) v = fr();
    float *dX; cudaMalloc(&dX, hx.size() * 4);
    cudaMemcpy(dX, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);

    std::vector<int32_t> tok(ntot), slot(ntot);
    std::vector<float> w(ntot);
    for (int e = 0; e < nel; e++)
        for (int r = 0; r < cnt[e]; r++) {
            tok[off[e] + r] = (int32_t)((e * 977 + r * 131) % Mtok);
            slot[off[e] + r] = e * cap + r;
        }
    int32_t *dTok, *dSlot, *dOff, *dCnt;
    cudaMalloc(&dTok, ntot * 4); cudaMalloc(&dSlot, ntot * 4);
    cudaMalloc(&dOff, (nel + 1) * 4); cudaMalloc(&dCnt, nel * 4);
    cudaMemcpy(dTok, tok.data(), ntot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSlot, slot.data(), ntot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dOff, off, (nel + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dCnt, cnt, nel * 4, cudaMemcpyHostToDevice);

    const size_t nslot = (size_t)nel * cap;
    float *dY1, *dY2, *dXg;
    cudaMalloc(&dY1, nslot * N * 4);
    cudaMalloc(&dY2, nslot * N * 4);
    cudaMalloc(&dXg, (size_t)cap * K * 4);
    cudaMemset(dY1, 0, nslot * N * 4);
    cudaMemset(dY2, 0, nslot * N * 4);

    const int mtiles = cap / 128;
    int rc;
    if (kind == 4)
        rc = orn_gemm_q4k_rows(dW, K / 256, dX, dY1, dTok, dOff, dCnt,
                               nel, cap, mtiles, N, K, 0);
    else
        rc = orn_gemm_q6k_rows(dW, K / 256, dX, dY1, dSlot, dOff, dCnt,
                               nel, cap, mtiles, N, K, 0);
    printf("%s rows rc=%d\n", tag, rc);
    for (int e = 0; e < nel; e++) {
        if (cnt[e] <= 0) continue;
        if (kind == 4) orn_moe_gather_x(dX, dTok, dOff + e, dCnt + e, dXg, 1, cap, K, 0);
        if (kind == 4)
            rc = orn_gemm_q4k((const char *)dW + e * slab, dXg,
                              dY2 + (size_t)e * cap * N, cnt[e], N, K, 0);
        else
            rc = orn_gemm_q6k((const char *)dW + e * slab, dX + (size_t)e * cap * K,
                              dY2 + (size_t)e * cap * N, cnt[e], N, K, 0);
    }
    cudaDeviceSynchronize();
    printf("%s perexp rc=%d err=%s\n", tag, rc, cudaGetErrorString(cudaGetLastError()));

    std::vector<float> a(nslot * N), b(nslot * N);
    cudaMemcpy(a.data(), dY1, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), dY2, b.size() * 4, cudaMemcpyDeviceToHost);
    for (int e = 0; e < nel; e++) {
        double se = 0, sr = 0, mx = 0;
        int badr = -1;
        for (int r = 0; r < cnt[e]; r++) {
            double rse = 0;
            for (int c = 0; c < N; c++) {
                const size_t i = (size_t)(e * cap + r) * N + c;
                const double d = a[i] - b[i];
                se += d * d; sr += (double)b[i] * b[i]; rse += d * d;
                if (fabs(d) > mx) mx = fabs(d);
            }
            if (badr < 0 && rse > 1e-12) badr = r;
        }
        printf("%s e=%d cnt=%d rel_l2 %.3e max %.3e first_bad_row %d\n",
               tag, e, cnt[e], sqrt(se / (sr > 0 ? sr : 1)), mx, badr);
    }
    cudaFree(dY1); cudaFree(dY2); cudaFree(dXg); cudaFree(dTok); cudaFree(dSlot);
    cudaFree(dOff); cudaFree(dCnt); cudaFree(dX); cudaFree(dW);
}

int main(int argc, char **argv)
{
    cudaSetDevice(0);
    int nel = (argc > 1) ? atoi(argv[1]) : 3;
    int c0 = (argc > 2) ? atoi(argv[2]) : 82;
    std::vector<int> cntv(nel, c0), offv(nel + 1, 0);
    for (int e = 0; e < nel; e++) offv[e + 1] = offv[e] + c0;
    run("down", "/home/yu/g50/w_down.bin", 6, 2048, 512, 210, 128, nel,
        cntv.data(), offv.data(), offv[nel]);
    printf("done\n");
    return 0;
}
