/* ============================================================ g7_reduce_probe
 * G7 diagnosis: where do the ~199 us of one cross-card reduction go?
 *
 * One command, no arguments:
 *     sh engine/cuda/g7_reduce_probe.sh
 *
 * It needs a window (2 P100s, CUDA_VISIBLE_DEVICES=1,2) but allocates nothing
 * but 8 KiB per card, so it can run even while the engine would not fit.
 *
 * Method A -- PREFIX DECOMPOSITION of the G6 bounce reduce.  The individual
 * API calls are not additive (most are async), so we time P0..P7 where each Pk
 * is the full reduce truncated after step k, and report the marginal cost
 * Pk - P(k-1).  Those marginals ARE the decomposition.
 *
 * Method B -- the G7 zero-copy device-side reduce, timed two ways: host issue
 * cost only (what sync_ms would report) and true per-reduce cost (loop + drain
 * / N).
 *
 * Also prints the STATE s13.1 budget model for the same wire size, so the
 * measured numbers can be read against the probe constant instead of a guess.
 *
 * ASCII only.  Never touches a service, never opens/stops anything.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>

#define NE      2048                 /* n_embd -> 8 KiB per card per direction */
#define WIRE    (4 * NE * 4)         /* 32 KiB of wire per reduction           */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void ck(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "G7_PROBE_ERR|%s|%s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

/* ---------- the G7 kernel: identical to model_gpu2.cu g7_zc_reduce_kernel -- */
#define G7_SPIN_ABORT_CYCLES 200000000LL

__global__ void g7_zc_reduce_kernel(float *mine, float *dslice0, float *dslice1,
                                    volatile int *dflag, volatile int *dtmo,
                                    int seq, int card, int ne)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float *dself = (card == 0) ? dslice0 : dslice1;
    float *dpeer = (card == 0) ? dslice1 : dslice0;

    for (int i = tid; i < ne; i += stride) dself[i] = mine[i];
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const int peer = 1 - card;
        __threadfence_system();
        dflag[card] = seq;
        const long long t0 = clock64();
        while (dflag[peer] < seq) {
            __threadfence_system();
            if (clock64() - t0 > G7_SPIN_ABORT_CYCLES) { dtmo[card] = 1; break; }
        }
        __threadfence_system();
    }
    __syncthreads();

    for (int i = tid; i < ne; i += stride) mine[i] = mine[i] + dpeer[i];
}

int main(int argc, char **argv)
{
    const int N = (argc > 1) ? atoi(argv[1]) : 2000;
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "device count");
    printf("G7 PROBE|devices=%d|iters=%d|payload=%d B/card|wire=%d B/reduce\n",
           ndev, N, NE * 4, WIRE);
    if (ndev < 2) { printf("G7 PROBE|status=SKIP|need 2 devices\n"); return 0; }

    int id0 = 0, id1 = 1;
    cudaDeviceProp p0, p1;
    ck(cudaGetDeviceProperties(&p0, id0), "prop0");
    ck(cudaGetDeviceProperties(&p1, id1), "prop1");
    printf("G7 PROBE|card0=%s|card1=%s|map0=%d map1=%d\n", p0.name, p1.name,
           p0.canMapHostMemory, p1.canMapHostMemory);

    float *da = NULL, *db = NULL;
    float *pin0 = NULL, *pin1 = NULL, *pinS = NULL;
    float *mapbuf = NULL;
    int   *mapflag = NULL, *maptmo = NULL;
    float *mdev[2] = {NULL, NULL};
    int   *fdev[2] = {NULL, NULL}, *tdev[2] = {NULL, NULL};

    ck(cudaSetDevice(id0), "set0"); ck(cudaMalloc(&da, NE * 4), "malloc a");
    ck(cudaMemset(da, 0, NE * 4), "memset a");
    ck(cudaSetDevice(id1), "set1"); ck(cudaMalloc(&db, NE * 4), "malloc b");
    ck(cudaMemset(db, 0, NE * 4), "memset b");

    ck(cudaMallocHost((void **)&pin0, NE * 4), "pin0");
    ck(cudaMallocHost((void **)&pin1, NE * 4), "pin1");
    ck(cudaMallocHost((void **)&pinS, NE * 4), "pinS");
    memset(pin0, 0, NE * 4); memset(pin1, 0, NE * 4); memset(pinS, 0, NE * 4);

    ck(cudaHostAlloc((void **)&mapbuf, 2 * NE * 4,
                     cudaHostAllocMapped | cudaHostAllocPortable), "mapbuf");
    ck(cudaHostAlloc((void **)&mapflag, 2 * sizeof(int),
                     cudaHostAllocMapped | cudaHostAllocPortable), "flag");
    ck(cudaHostAlloc((void **)&maptmo, 2 * sizeof(int),
                     cudaHostAllocMapped | cudaHostAllocPortable), "tmo");
    mapflag[0] = mapflag[1] = 0;
    maptmo[0] = maptmo[1] = 0;
    memset(mapbuf, 0, 2 * NE * 4);
    ck(cudaSetDevice(id0), "set0");
    ck(cudaHostGetDevicePointer((void **)&mdev[0], mapbuf, 0), "gdp0");
    ck(cudaHostGetDevicePointer((void **)&fdev[0], mapflag, 0), "gdpf0");
    ck(cudaHostGetDevicePointer((void **)&tdev[0], maptmo, 0), "gdpt0");
    ck(cudaSetDevice(id1), "set1");
    ck(cudaHostGetDevicePointer((void **)&mdev[1], mapbuf, 0), "gdp1");
    ck(cudaHostGetDevicePointer((void **)&fdev[1], mapflag, 0), "gdpf1");
    ck(cudaHostGetDevicePointer((void **)&tdev[1], maptmo, 0), "gdpt1");

    /* ===================== Method A: prefix decomposition ================== */
    /* stage k truncates the G6 reduce after step k.  Marginal = Pk - P(k-1). */
    double t[8];
    const char *name[8] = {
        "P0 setdev0", "P1 D2H#0 issue", "P2 setdev1+D2H#1 issue",
        "P3 devSync card1", "P4 setdev0+devSync card0",
        "P5 host add 2048", "P6 H2D#0 issue", "P7 setdev1+H2D#1 issue"
    };

    for (int k = 0; k < 8; k++) {
        /* warm */
        for (int rep = 0; rep < 50; rep++) {
            cudaSetDevice(id0); cudaMemcpyAsync(pin0, da, NE * 4, cudaMemcpyDeviceToHost, 0);
            cudaSetDevice(id1); cudaMemcpyAsync(pin1, db, NE * 4, cudaMemcpyDeviceToHost, 0);
            cudaDeviceSynchronize();
            cudaSetDevice(id0); cudaDeviceSynchronize();
            for (int i = 0; i < NE; i++) pinS[i] = pin0[i] + pin1[i];
            cudaMemcpyAsync(da, pinS, NE * 4, cudaMemcpyHostToDevice, 0);
            cudaSetDevice(id1); cudaMemcpyAsync(db, pinS, NE * 4, cudaMemcpyHostToDevice, 0);
        }
        cudaSetDevice(id0); cudaDeviceSynchronize();
        cudaSetDevice(id1); cudaDeviceSynchronize();

        double t0 = now_s();
        for (int rep = 0; rep < N; rep++) {
            cudaSetDevice(id0);
            if (k >= 1) cudaMemcpyAsync(pin0, da, NE * 4, cudaMemcpyDeviceToHost, 0);
            if (k >= 2) { cudaSetDevice(id1);
                          cudaMemcpyAsync(pin1, db, NE * 4, cudaMemcpyDeviceToHost, 0); }
            if (k >= 3) cudaDeviceSynchronize();
            if (k >= 4) { cudaSetDevice(id0); cudaDeviceSynchronize(); }
            if (k >= 5) for (int i = 0; i < NE; i++) pinS[i] = pin0[i] + pin1[i];
            if (k >= 6) { cudaMemcpyAsync(da, pinS, NE * 4, cudaMemcpyHostToDevice, 0); }
            if (k >= 7) { cudaSetDevice(id1);
                          cudaMemcpyAsync(db, pinS, NE * 4, cudaMemcpyHostToDevice, 0); }
        }
        cudaSetDevice(id0); cudaDeviceSynchronize();
        cudaSetDevice(id1); cudaDeviceSynchronize();
        t[k] = (now_s() - t0) * 1e6 / (double)N;
    }

    printf("\n--- A. G6 bounce reduce, prefix decomposition (us per reduction) ---\n");
    double prev = 0.0;
    for (int k = 0; k < 8; k++) {
        printf("  %-28s prefix=%8.2f   marginal=%8.2f\n", name[k], t[k], t[k] - prev);
        prev = t[k];
    }
    const double g6_total = t[7];
    printf("  %-28s          %8.2f\n", "TOTAL (today's g6_reduce)", g6_total);

    /* ===================== Method B: G7 zero-copy ========================= */
    int seq = 0;
    /* warm */
    for (int rep = 0; rep < 20; rep++) {
        seq++;
        cudaSetDevice(id0);
        g7_zc_reduce_kernel<<<1, 1024>>>(da, mdev[0], mdev[0] + NE, fdev[0], tdev[0],
                                         seq, 0, NE);
        cudaSetDevice(id1);
        g7_zc_reduce_kernel<<<1, 1024>>>(db, mdev[1], mdev[1] + NE, fdev[1], tdev[1],
                                         seq, 1, NE);
    }
    ck(cudaDeviceSynchronize(), "zc warm drain");
    ck(cudaSetDevice(id0), "set0");
    ck(cudaDeviceSynchronize(), "zc warm drain0");
    if (maptmo[0] || maptmo[1]) {
        printf("G7 PROBE|status=FAIL|zc warmup spin timed out (tmo=%d,%d)\n",
               maptmo[0], maptmo[1]);
        return 3;
    }

    /* B1: host issue cost only -- this is what sync_ms would report */
    double hsum = 0.0;
    for (int rep = 0; rep < N; rep++) {
        seq++;
        double a = now_s();
        cudaSetDevice(id0);
        g7_zc_reduce_kernel<<<1, 1024>>>(da, mdev[0], mdev[0] + NE, fdev[0], tdev[0],
                                         seq, 0, NE);
        cudaSetDevice(id1);
        g7_zc_reduce_kernel<<<1, 1024>>>(db, mdev[1], mdev[1] + NE, fdev[1], tdev[1],
                                         seq, 1, NE);
        hsum += (now_s() - a) * 1e6;
    }
    ck(cudaDeviceSynchronize(), "zc drain1");
    ck(cudaSetDevice(id0), "set0");
    ck(cudaDeviceSynchronize(), "zc drain0");
    const double zc_host = hsum / (double)N;

    /* B2: true per-reduce cost = whole loop (both cards, back to back) / N */
    ck(cudaSetDevice(id0), "set0");
    ck(cudaDeviceSynchronize(), "drain");
    ck(cudaSetDevice(id1), "set1");
    ck(cudaDeviceSynchronize(), "drain");
    double t0 = now_s();
    for (int rep = 0; rep < N; rep++) {
        seq++;
        cudaSetDevice(id0);
        g7_zc_reduce_kernel<<<1, 1024>>>(da, mdev[0], mdev[0] + NE, fdev[0], tdev[0],
                                         seq, 0, NE);
        cudaSetDevice(id1);
        g7_zc_reduce_kernel<<<1, 1024>>>(db, mdev[1], mdev[1] + NE, fdev[1], tdev[1],
                                         seq, 1, NE);
    }
    ck(cudaDeviceSynchronize(), "zc drainA");
    ck(cudaSetDevice(id0), "set0");
    ck(cudaDeviceSynchronize(), "zc drainB");
    const double zc_true = (now_s() - t0) * 1e6 / (double)N;

    printf("\n--- B. G7 device-side zero-copy reduce (us per reduction) --------\n");
    printf("  host issue cost (what sync_ms reports)   %8.2f\n", zc_host);
    printf("  true per-reduce cost (loop+N drain)      %8.2f\n", zc_true);
    printf("  timeout latch                            %8d / %d\n",
           maptmo[0], maptmo[1]);

    /* ===================== budget model (STATE s13.1) ===================== */
    const double fit_us = 17.0 + 6.06e-4 * (double)WIRE;
    printf("\n--- C. what STATE s13.1 says the wire itself should cost ----------\n");
    printf("  t = 17.0 us + 6.06e-4 us/B  x  %d B wire  = %6.2f us\n",
           WIRE, fit_us);
    printf("  G6 marginal over that budget             %8.2f us\n",
           g6_total - fit_us);

    /* ===================== projection ==================================== */
    const int R = 80;                 /* reductions per token, measured */
    printf("\n--- D. projection over %d reductions/token ----------------------\n", R);
    printf("  sync  today        %7.1f ms   (measured in the G6 window)\n",
           (double)R * 199.0 / 1000.0);
    printf("  sync  bounce, this probe  %7.2f ms\n", (double)R * g6_total / 1000.0);
    printf("  sync  zero-copy           %7.2f ms  (sync_ms) / %7.2f ms true\n",
           (double)R * zc_host / 1000.0, (double)R * zc_true / 1000.0);
    printf("  wall  = 25.7 - (15.9 - sync)  ->  bounce %.1f ms / zero-copy %.2f ms\n",
           25.7 - 15.9 + (double)R * g6_total / 1000.0,
           25.7 - 15.9 + (double)R * zc_true / 1000.0);
    printf("G7 PROBE|status=OK|g6_us=%.2f|zc_host_us=%.2f|zc_true_us=%.2f\n",
           g6_total, zc_host, zc_true);

    if (mapbuf) cudaFreeHost(mapbuf);
    if (mapflag) cudaFreeHost(mapflag);
    if (maptmo) cudaFreeHost(maptmo);
    cudaFreeHost(pin0); cudaFreeHost(pin1); cudaFreeHost(pinS);
    cudaSetDevice(id0); cudaFree(da);
    cudaSetDevice(id1); cudaFree(db);
    return 0;
}

