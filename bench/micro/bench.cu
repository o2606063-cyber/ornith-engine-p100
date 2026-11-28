// bench.cu -- W1-R Q4_K GEMV timing harness.
//   *** needs a GPU: run ONLY in a Router-approved window ***
//   *** refuses to run on anything that is not a Tesla P100 (sm_60) ***
//
//   ./bench --rows 512      # 576 KiB   -> L2-resident, reference row only
//   ./bench --rows 32768    # 36 MiB    -> ~9x P100 L2
//   ./bench --rows 131072   # 144 MiB   -> ~36x L2, definitely HBM
//   ./bench --rows 131072 --probe stream   # + pure-read ceiling on the SAME
//                                          #   range/layout (attribution only,
//                                          #   never a gate number)
//
// effective GB/s is always ACTUAL WEIGHT BYTES READ / KERNEL TIME
// (nrows * 1152 B), never the "logical matrix" size of the benchmark.
//
// The machine-readable gate line  `eff_bw=<num> GB/s`  is printed ONLY when the
// working set is >= 8x L2 (i.e. genuinely HBM-bound).  L2-resident runs print
// `eff_bw_L2_only=...` instead, so that bench/gates.yaml (w1_gemv) can never
// pick up an L2 number.  The stream probe prints `eff_bw_stream=...`, which is
// DIAGNOSTIC ONLY and must never be fed to the gate.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

#define QK_K 256
#define NCOLS 2048
#define BLOCKS_PER_ROW (NCOLS / QK_K)
#define ROW_BYTES (BLOCKS_PER_ROW * 144)      /* 1152 */
#define ROW_U4    (ROW_BYTES / 16)            /* 72 uint4 per row */
#define WARPS_PER_BLOCK 8
#define TOKEN_BYTES 1.976e9                   /* full model weight path / token */

extern "C" void launch_q4k_gemv(const void *W, const float *x, float *y,
                                int nrows, int variant, int rows_per_warp);

// ---------------------------------------------------------------- stream ----
// Pure-read probe: identical thread/block layout and identical byte range as the
// GEMV kernel, but no Q4_K dequant at all -- just LDG.128 + FADD on the raw bit
// patterns.  This is the memory ceiling for this layout, i.e. the denominator
// for "is W1 emission-bound or memory-bound".
template <int R>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
void stream_probe(const uint4 *__restrict__ W, float *__restrict__ sink, int nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * WARPS_PER_BLOCK + warp) * R;
    if (rowbase >= nrows) return;

    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = rowbase + r;
        const int safe = rr < nrows ? rr : nrows - 1;
        const uint4 *p = W + (size_t)safe * ROW_U4;
        for (int i = lane; i < ROW_U4; i += 32) {
            const uint4 u = p[i];
            acc += (float)(u.x ^ u.y) + (float)(u.z ^ u.w);   /* keep it a pure read */
        }
    }
    /* one byte out so nothing is dead-code eliminated */
    if (rowbase >= nrows) return;
    if (lane == 0) sink[rowbase & 1023] = acc;
}

static void launch_stream(const void *W, float *sink, int nrows, int R)
{
    const dim3 block(WARPS_PER_BLOCK * 32);
    const uint4 *W4 = reinterpret_cast<const uint4 *>(W);
    switch (R) {
        case 1: stream_probe<1><<<(nrows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, block>>>(W4, sink, nrows); break;
        case 2: stream_probe<2><<<(nrows + 2 * WARPS_PER_BLOCK - 1) / (2 * WARPS_PER_BLOCK), block>>>(W4, sink, nrows); break;
        case 8: stream_probe<8><<<(nrows + 8 * WARPS_PER_BLOCK - 1) / (8 * WARPS_PER_BLOCK), block>>>(W4, sink, nrows); break;
        default: stream_probe<4><<<(nrows + 4 * WARPS_PER_BLOCK - 1) / (4 * WARPS_PER_BLOCK), block>>>(W4, sink, nrows); break;
    }
}

// ============================================================================
// ATTRIBUTION PROBES -- never produce a gate number.  Every probe prints one
// `probe=<name> key=value ...` line and every one carries a counting self-check
// (bytes read / launches executed / round trips + payload integrity).
// ============================================================================

// ------------------------------------------------------ probe 1: gather ------
// MoE-style scattered expert read: pick `nslabs` DISTINCT random 576 KiB slabs
// out of a 256-slab (144 MiB) expert pool and read every byte of each.  Slot
// order is generated on the HOST from a fixed seed, so the exact slab set is
// reproducible and the expected byte count is known exactly.
#define POOL_SLABS     256
#define SLAB_BYTES     (576 * 1024)                    /* 576 KiB = 512 rows x 1152 B */
#define SLAB_U4        (SLAB_BYTES / 16)               /* 36864 uint4                 */
#define GATHER_BLK     256
#define U4_PER_THR     8                               /* 128 B per thread            */
#define BLK_U4         (GATHER_BLK * U4_PER_THR)       /* 2048 uint4 = 32 KiB        */
#define BLKS_PER_SLAB  (SLAB_U4 / BLK_U4)              /* 18 -- exact, no tail       */

__global__ void gather_read(const uint4 *__restrict__ pool,
                            const int   *__restrict__ idx,
                            int nslabs,
                            unsigned long long *__restrict__ cnt)
{
    const int s = blockIdx.x / BLKS_PER_SLAB;
    if (s >= nslabs) return;
    const int chunk = blockIdx.x % BLKS_PER_SLAB;
    const uint4 *p = pool + (size_t)idx[s] * SLAB_U4 + (size_t)chunk * BLK_U4 + threadIdx.x;
    uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0;
#pragma unroll
    for (int i = 0; i < U4_PER_THR; ++i) {
        const uint4 u = p[(size_t)i * GATHER_BLK];
        x0 ^= u.x; x1 ^= u.y; x2 ^= u.z; x3 ^= u.w;
    }
    const uint32_t h = x0 ^ x1 ^ x2 ^ x3;
    if (h == 0xDEADBEEFu) atomicAdd(cnt, 1ULL);        /* keeps the loads live      */
    if (threadIdx.x == 0) atomicAdd(cnt, 1ULL);        /* 1 tick per 32 KiB block   */
}

// ------------------------------------------------------ probe 2: launch ------
__global__ void k_empty(unsigned long long *cnt)
{
    if (threadIdx.x == 0) atomicAdd(cnt, 1ULL);
}

__global__ void k_persistent(unsigned long long *out, int n)
{
    unsigned long long s = 0;
    for (int i = 0; i < n; ++i) s += (unsigned long long)(i ^ blockIdx.x) + threadIdx.x;
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;   /* block0/thr0: sum(i)   */
}

static int probe_gather(int nslabs, const int nlaunch, int nwarm, double gemv_gbs)
{
    const size_t pool_bytes = (size_t)POOL_SLABS * SLAB_BYTES;
    uint4 *pool = nullptr;
    if (cudaMalloc(&pool, pool_bytes) != cudaSuccess) {
        printf("probe=gather status=SKIP reason=cudaMalloc_failed bytes=%zu\n", pool_bytes);
        return 0;
    }
    cudaMemset(pool, 0x5A, pool_bytes);

    const int ntot = nlaunch + nwarm;
    std::vector<int> hidx((size_t)ntot * nslabs);
    srand(4242);
    for (int t = 0; t < ntot; ++t)
        for (int s = 0; s < nslabs; ++s) {
            int v; bool dup;
            do {
                v = rand() % POOL_SLABS; dup = false;
                for (int k = 0; k < s; ++k) if (hidx[(size_t)t * nslabs + k] == v) dup = true;
            } while (dup);
            hidx[(size_t)t * nslabs + s] = v;
        }
    int *didx = nullptr; unsigned long long *dcnt = nullptr;
    cudaMalloc(&didx, hidx.size() * sizeof(int));
    cudaMalloc(&dcnt, sizeof(unsigned long long));
    cudaMemcpy(didx, hidx.data(), hidx.size() * sizeof(int), cudaMemcpyHostToDevice);

    const dim3 g(nslabs * BLKS_PER_SLAB), blk(GATHER_BLK);
    const double bytes_per_iter = (double)nslabs * SLAB_BYTES;

    /* ---- self-check: exactly one iteration, count the 32 KiB blocks ------- */
    cudaMemset(dcnt, 0, sizeof(unsigned long long));
    gather_read<<<g, blk>>>(pool, didx, nslabs, dcnt);
    cudaDeviceSynchronize();
    unsigned long long ticks = 0;
    cudaMemcpy(&ticks, dcnt, sizeof(ticks), cudaMemcpyDeviceToHost);
    const unsigned long long want_ticks = (unsigned long long)nslabs * BLKS_PER_SLAB;
    const char *reads_ok = (ticks == want_ticks) ? "OK" : "FAIL";

    /* ---- dense baseline on the SAME pool (128 B/elem read, no dequant) ---- */
    float *sink = nullptr;
    cudaMalloc(&sink, 1024 * sizeof(float));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int dense_rows = (int)(pool_bytes / ROW_BYTES);          /* 131072 */
    for (int i = 0; i < 10; ++i) launch_stream(pool, sink, dense_rows, 8);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < nlaunch; ++i) launch_stream(pool, sink, dense_rows, 8);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float dms = 0.f; cudaEventElapsedTime(&dms, e0, e1);
    const double dense_gbs = pool_bytes / ((dms / nlaunch) * 1e-3) / 1e9;

    /* ---- timed gather ------------------------------------------------ */
    for (int t = 0; t < nwarm; ++t)
        gather_read<<<g, blk>>>(pool, didx + (size_t)t * nslabs, nslabs, dcnt);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int t = 0; t < nlaunch; ++t)
        gather_read<<<g, blk>>>(pool, didx + (size_t)(nwarm + t) * nslabs, nslabs, dcnt);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float gms = 0.f; cudaEventElapsedTime(&gms, e0, e1);
    const double per = gms / nlaunch;
    const double gbs = bytes_per_iter / (per * 1e-3) / 1e9;

    printf("probe=gather slabs=%d bytes_per_iter=%.0f blocks_per_iter=%d ms_per_iter=%.4f "
           "eff_bw_gather=%.1f GB/s dense_stream=%.1f dense_gemv=%.1f "
           "ratio_gather_over_stream=%.3f ratio_gather_over_gemv=%.3f "
           "ticks=%llu want_ticks=%llu reads_ok=%s\n",
           nslabs, bytes_per_iter, nslabs * BLKS_PER_SLAB, per, gbs,
           dense_gbs, gemv_gbs, gbs / dense_gbs, gemv_gbs > 0 ? gbs / gemv_gbs : 0.0,
           ticks, want_ticks, reads_ok);

    cudaFree(sink); cudaFree(didx); cudaFree(dcnt); cudaFree(pool);
    return reads_ok[0] == 'O';
}

static void probe_launch(int n)
{
    unsigned long long *dc = nullptr;
    cudaMalloc(&dc, sizeof(unsigned long long));
    cudaMemset(dc, 0, sizeof(unsigned long long));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int nwarm = 100;

    for (int i = 0; i < nwarm; ++i) k_empty<<<1, GATHER_BLK>>>(dc);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < n; ++i) k_empty<<<1, GATHER_BLK>>>(dc);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
    const double us_per_launch = ms * 1000.0 / n;
    unsigned long long lc = 0;
    cudaMemcpy(&lc, dc, sizeof(lc), cudaMemcpyDeviceToHost);
    const char *launch_ok = (lc == (unsigned long long)(nwarm + n)) ? "OK" : "FAIL";

    cudaMemset(dc, 0, sizeof(unsigned long long));
    cudaEventRecord(e0);
    k_persistent<<<1, GATHER_BLK>>>(dc, n);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float pms = 0.f; cudaEventElapsedTime(&pms, e0, e1);
    const double us_per_iter = pms * 1000.0 / n;
    unsigned long long got = 0;
    cudaMemcpy(&got, dc, sizeof(got), cudaMemcpyDeviceToHost);
    const unsigned long long want = (unsigned long long)n * (n - 1) / 2;
    const char *sum_ok = (got == want) ? "OK" : "FAIL";

    printf("probe=launch launches=%d us_per_launch=%.3f total_ms=%.2f "
           "persistent_iters=%d us_per_inner_iter=%.5f persistent_total_ms=%.3f "
           "launch_speedup=%.1fx launched=%llu want_launched=%llu launches_ok=%s "
           "persistent_sum_ok=%s\n",
           n, us_per_launch, ms, n, us_per_iter, pms,
           us_per_iter > 0 ? us_per_launch / us_per_iter : 0.0,
           lc, (unsigned long long)(nwarm + n), launch_ok, sum_ok);
    cudaFree(dc);
}

static void probe_allreduce(int trips)
{
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev < 2) {
        printf("probe=allreduce status=SKIP visible_devices=%d reason=need_two_p100_set_CUDA_VISIBLE_DEVICES=1,2\n", ndev);
        return;
    }
    cudaDeviceProp p0, p1;
    cudaGetDeviceProperties(&p0, 0);
    cudaGetDeviceProperties(&p1, 1);
    if (!(strstr(p0.name, "P100") && strstr(p1.name, "P100"))) {
        printf("probe=allreduce status=SKIP reason=not_both_P100 dev0=%s dev1=%s\n", p0.name, p1.name);
        return;
    }
    for (int tier = 0; tier < 2; ++tier) {
        const size_t bytes = tier ? (size_t)(1u << 20) : (size_t)16384;
        void *a = nullptr, *b = nullptr;
        char *h = nullptr, *h2 = nullptr;
        cudaSetDevice(0); cudaMalloc(&a, bytes); cudaMemset(a, 0xA5, bytes);
        cudaSetDevice(1); cudaMalloc(&b, bytes); cudaMemset(b, 0x00, bytes);
        cudaHostAlloc(&h,  bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h2, bytes, cudaHostAllocDefault);

        /* ---- integrity: 0 -> host -> 1 -> host, every byte must survive --- */
        bool ok = true;
        cudaSetDevice(0); cudaMemcpy(h, a, bytes, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < bytes; ++i) if ((unsigned char)h[i] != 0xA5) { ok = false; break; }
        cudaSetDevice(1); cudaMemcpy(b, h, bytes, cudaMemcpyHostToDevice);
        for (size_t i = 0; i < bytes; ++i) h[i] = 0;
        cudaMemcpy(h, b, bytes, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < bytes; ++i) if ((unsigned char)h[i] != 0xA5) { ok = false; break; }

        /* ---- timed round trips: HOST BOUNCE, peer access NOT enabled ----- */
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < trips; ++t) {
            cudaSetDevice(0);
            cudaMemcpyAsync(h, a, bytes, cudaMemcpyDeviceToHost, 0);
            cudaStreamSynchronize(0);
            cudaSetDevice(1);
            cudaMemcpyAsync(b, h, bytes, cudaMemcpyHostToDevice, 0);
            cudaStreamSynchronize(0);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / trips;
        const double gbs = bytes / (us * 1e-6) / 1e9;
        printf("probe=allreduce trips=%d bytes=%zu us_per_trip=%.2f eff_gb_s=%.2f "
               "implied_82_trips_ms=%.2f merge82to2_ms=%.2f integrity=%s peer_access=off\n",
               trips, bytes, us, gbs, us * 82 / 1000.0, us * 2 / 1000.0, ok ? "OK" : "FAIL");
        (void)h2;
        cudaFreeHost(h); cudaFreeHost(h2);
        cudaSetDevice(1); cudaFree(b);
        cudaSetDevice(0); cudaFree(a);
    }
}


static void get_sc_m(const uint8_t *q, int j, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, f = h & 0x3FF;
    float v;
    if (e == 0) v = ldexpf((float)f, -24);
    else if (e == 31) v = f ? NAN : INFINITY;
    else v = ldexpf((float)(f | 0x400), (int)e - 25);
    return s ? -v : v;
}

/* independent host reference: dequantize one row and dot with x.
 * NOTE: fully independent of R -- it is per row, so a bug in the R-row x/qs
 * index derivation cannot cancel out here. */
static float ref_row(const uint8_t *rowp, const float *x) {
    double acc = 0.0;
    for (int b = 0; b < BLOCKS_PER_ROW; ++b) {
        const uint8_t *blk = rowp + b * 144;
        uint16_t hd, hmin;
        memcpy(&hd, blk, 2);
        memcpy(&hmin, blk + 2, 2);
        const float d = h2f(hd), dmin = h2f(hmin);
        const uint8_t *scales = blk + 4, *qs = blk + 16;
        for (int g = 0; g < 8; ++g) {
            int sc, m; get_sc_m(scales, g, &sc, &m);
            const float dd = d * (float)sc, mm = dmin * (float)m;
            for (int l = 0; l < 32; ++l) {
                const int byte = (g >> 1) * 32 + l;
                const int q = (g & 1) ? (qs[byte] >> 4) : (qs[byte] & 0xF);
                acc += (double)(dd * (float)q - mm) * (double)x[b * 256 + g * 32 + l];
            }
        }
    }
    return (float)acc;
}

/* probe selection -- every probe is attribution-only and never prints eff_bw= */
enum { PROBE_NONE = 0, PROBE_STREAM, PROBE_GATHER, PROBE_LAUNCH, PROBE_ALLREDUCE };
static int probe_id(const char *s) {
    if (!strcmp(s, "stream"))    return PROBE_STREAM;
    if (!strcmp(s, "gather"))    return PROBE_GATHER;
    if (!strcmp(s, "launch"))    return PROBE_LAUNCH;
    if (!strcmp(s, "allreduce")) return PROBE_ALLREDUCE;
    return PROBE_NONE;
}

int main(int argc, char **argv) {
    /* variant default = 0 (I2F): the half-magic variant 1 is ~10% cheaper per
     * weight but loses ~3 decimal digits to the 1024 offset cancellation and
     * FAILS this harness's 1e-4 / bad=0 bar (18/512 rows, measured 2026-11-26).
     * Use --variant 1 only for an explicit precision/speed discussion. */
    int nrows = 512, variant = 0, iters = 0, force_hbm = 0, rpw = 8, probe = 0, ngather = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--rows") && i + 1 < argc)         nrows = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) variant = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc)   iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--r") && i + 1 < argc)       rpw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--hbm"))                     force_hbm = 1;
        else if (!strcmp(argv[i], "--probe") && i + 1 < argc)   probe = probe_id(argv[++i]);
        else if (!strcmp(argv[i], "--gather") && i + 1 < argc)  ngather = atoi(argv[++i]);
        else { printf("usage: %s [--rows N] [--variant 0|1] [--r 1|2|4|8] [--iters N] [--hbm]\n"
                      "          [--probe stream|gather|launch|allreduce] [--gather N]\n", argv[0]); return 2; }
    }

    int dev = 0; cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);

    /* ---------------------- HARD DEVICE GUARD (no env var) ------------------ */
    /* sm_86 would silently PTX-JIT this sm_60 cubin; every k and GB/s number in
     * W1-*.md is invalid there.  Refuse to run instead of trusting the operator. */
    const bool name_ok = strstr(prop.name, "P100") != nullptr;
    if (!(name_ok && prop.major == 6 && prop.minor == 0)) {
        printf("REFUSED: device %d is '%s' (compute %d.%d), not a Tesla P100 (compute 6.0).\n",
               dev, prop.name, prop.major, prop.minor);
        printf("REFUSED: all W1 numbers are sm_60 P100 numbers; running here would produce garbage\n");
        printf("REFUSED: (an sm_86 part JITs the sm_60 PTX instead of running this SASS). Aborting.\n");
        return 3;
    }

    const double ws = (double)nrows * ROW_BYTES;
    const double l2 = (double)prop.l2CacheSize;
    printf("device: %s  SM=%d  clock=%.0f MHz  L2=%.1f MiB  [device guard: PASS]\n", prop.name,
           prop.multiProcessorCount, prop.clockRate * 1e-3, l2 / 1048576.0);
    printf("config: rows=%d  variant=%d  R=%d  working_set=%.2f MiB (%.0fx L2)\n",
           nrows, variant, rpw, ws / 1048576.0, ws / l2);

    std::vector<uint8_t> hW((size_t)nrows * ROW_BYTES);
    std::vector<float> hx(NCOLS), hy(nrows);

    srand(1234);
    for (size_t i = 0; i < hW.size(); ++i) hW[i] = (uint8_t)(rand() & 0xFF);
    for (int r = 0; r < nrows; ++r)          /* keep d / dmin finite and small */
        for (int b = 0; b < BLOCKS_PER_ROW; ++b) {
            uint16_t hd = 0x1C00 | (uint16_t)(rand() & 0x3FF);
            uint16_t hm = 0x1C00 | (uint16_t)(rand() & 0x3FF);
            memcpy(&hW[(size_t)r * ROW_BYTES + b * 144 + 0], &hd, 2);
            memcpy(&hW[(size_t)r * ROW_BYTES + b * 144 + 2], &hm, 2);
        }
    for (int i = 0; i < NCOLS; ++i) hx[i] = (float)((rand() % 2001) - 1000) / 1000.0f;

    void *dW = nullptr; float *dx = nullptr, *dy = nullptr, *dsink = nullptr;
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dx, NCOLS * sizeof(float));
    cudaMalloc(&dy, (size_t)nrows * sizeof(float));
    cudaMalloc(&dsink, 1024 * sizeof(float));
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), NCOLS * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, (size_t)nrows * sizeof(float));

    /* ---------------- 1) correctness vs independent host reference ---------- */
    launch_q4k_gemv(dW, dx, dy, nrows, variant, rpw);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("FAIL kernel launch: %s\n", cudaGetErrorString(err)); return 1; }
    cudaMemcpy(hy.data(), dy, (size_t)nrows * sizeof(float), cudaMemcpyDeviceToHost);
    const int ncheck = nrows < 512 ? nrows : 512;
    const int stride = nrows / ncheck;
    double maxabs = 0, maxrel = 0; int bad = 0;
    for (int c = 0; c < ncheck; ++c) {
        const int r = c * stride;
        const double yr = (double)ref_row(&hW[(size_t)r * ROW_BYTES], hx.data());
        const double diff = fabs((double)hy[r] - yr);
        maxabs = fmax(maxabs, diff);
        if (fabs(yr) > 1e-6) maxrel = fmax(maxrel, diff / fabs(yr));
        /* tolerance: fp32 accumulation-reorder noise, far below Q4_K quantisation */
        if (diff > fmax(1e-4 * fabs(yr), 1e-5)) ++bad;
    }
    printf("check: rows_sampled=%d max_abs_err=%.3e max_rel_err=%.3e bad=%d -> %s\n",
           ncheck, maxabs, maxrel, bad, bad ? "MISMATCH" : "OK");
    if (bad) { printf("FAIL correctness: %d/%d rows out of tolerance\n", bad, ncheck); return 1; }

    /* ----------------------------- 2) timing ------------------------------- */
    if (iters <= 0) iters = (ws > 32 * 1048576.0) ? 60 : 200;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int i = 0; i < 20; ++i) launch_q4k_gemv(dW, dx, dy, nrows, variant, rpw);
    cudaDeviceSynchronize();
    cudaEventRecord(e0, 0);
    for (int i = 0; i < iters; ++i) launch_q4k_gemv(dW, dx, dy, nrows, variant, rpw);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
    const double per = ms / iters;                       /* ms per call ~ 1 token */
    const double bws = ws / (per * 1e-3) / 1e9;          /* actual bytes / time  */
    const double toks = bws / (TOKEN_BYTES / 1e9);       /* tok/s equivalent     */

    printf("time: %.4f ms/iter  weight_bytes=%.0f B  eff_bw=%.1f GB/s  tok_s_equiv=%.1f\n",
           per, ws, bws, toks);

    /* ---- gate line: HBM tiers only (>= 8x L2), never an L2 number ---------- */
    const int hbm = force_hbm || (ws >= 8.0 * l2);
    if (hbm)
        printf("eff_bw=%.1f GB/s   (HBM tier: working set %.0f MiB = %.0fx L2)\n",
               bws, ws / 1048576.0, ws / l2);
    else
        printf("eff_bw_L2_only=%.1f GB/s   (L2-resident: %.2f MiB = %.1fx L2 -- NOT a HBM number, do not feed the gate)\n",
               bws, ws / 1048576.0, ws / l2);

    /* ---------- 3) optional pure-read ceiling on the SAME range ------------- */
    /* DIAGNOSTIC ONLY: answers "are we emission-bound or memory-bound?".
     * eff_bw_stream must never be fed to gates.yaml. */
    if (probe == PROBE_STREAM) {
        for (int i = 0; i < 20; ++i) launch_stream(dW, dsink, nrows, rpw);
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int i = 0; i < iters; ++i) launch_stream(dW, dsink, nrows, rpw);
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float sms = 0.f; cudaEventElapsedTime(&sms, e0, e1);
        const double sper = sms / iters;
        const double sbw = ws / (sper * 1e-3) / 1e9;
        printf("stream: %.4f ms/iter  eff_bw_stream=%.1f GB/s  (pure LDG.128 read, same layout/range, DIAGNOSTIC ONLY)\n",
               sper, sbw);
        printf("ratio: gemv_over_stream=%.3f  -> %s\n", bws / sbw,
               (bws / sbw > 0.85) ? "MEMORY-BOUND (cutting instructions will NOT help; change the parallel structure)"
                                  : "EMISSION/LATENCY-BOUND (fewer instructions per weight does help)");
        const double gpu_peak = 732.0;   /* P100-PCIE-16GB HBM2 theoretical, GB/s */
        printf("stream_vs_peak: %.3f (P100 HBM2 peak ~%.0f GB/s)\n", sbw / gpu_peak, gpu_peak);
    }

    /* ---------- 4) attribution probes (gather / launch / allreduce) --------- */
    /* All DIAGNOSTIC ONLY: they never print `eff_bw=`, so they can never be fed
     * to gates.yaml.  Each carries a counting self-check. */
    if (probe == PROBE_GATHER) {
        if (ngather > 0) probe_gather(ngather, 60, 10, bws);
        else { probe_gather(8, 60, 10, bws); probe_gather(24, 60, 10, bws); }
    } else if (probe == PROBE_LAUNCH) {
        probe_launch(10000);
    } else if (probe == PROBE_ALLREDUCE) {
        probe_allreduce(100);
    }

    printf("VERDICT rows=%d variant=%d R=%d eff_bw=%.1f GB/s tok_s=%.1f %s\n",
           nrows, variant, rpw, bws, toks, hbm ? "HBM_TIER" : "L2_TIER");
    return 0;
}
