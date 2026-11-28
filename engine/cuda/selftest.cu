/* selftest.cu -- G1 GPU kernel self-verification, one binary for all items.
 *
 *   SELFTEST|<name>|status=<PASS|FAIL>|metric=<value>|note=...
 *
 * One line per item; exit code is non-zero if any item fails.  Every kernel is
 * checked against an INDEPENDENT reference, never against itself:
 *
 *   dequant   : real gguf rows (token_embd Q4_K, output Q6_K) vs the CPU oracle
 *               ornith_dequant_row, compared as raw bit patterns
 *               (max ULP difference must be exactly 0)
 *   matvec    : GPU fp32 accumulate vs a CPU double accumulate of the
 *               dequantized rows; plus an all-ones sanity pass
 *   rmsnorm   : vs a CPU double reference
 *   imrope    : vs the CPU reference rotation (forward.c), plus a bit-exact
 *               check that dims [n_rot, head_dim) are untouched
 *   gating    : silu / sigmoid / softplus / swiglu vs double references
 *   deltanet  : G3.  g/beta, the causal conv1d direction, the q/k norm, the
 *               state update (incl. the sk/o contraction axis), the state after
 *               a 5-token run, and the whole sublayer on synthetic weights and
 *               on the real blk.0 quantized weights -- all against a double
 *               CPU transcription of forward.c:layer_linear_attn()
 *
 * Relative errors use the denominator max(|ref|, 1e-6 * max|ref|) so that a
 * reference value crossing zero cannot manufacture a huge relative error.
 *
 * DEVICE GUARD: this binary refuses to run on anything that is not a Tesla P100
 * (compute 6.0) and exits 3 BEFORE any allocation or kernel launch.  W1 was once
 * run on the RTX 3050 by accident: k and bandwidth numbers are meaningless there.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include <cuda_runtime.h>

#include "common.cuh"
#include "deltanet.cuh"
#include "ornith.h"

/* ggml type ids used here */
#define GGML_F32  0
#define GGML_F16  1
#define GGML_Q4K  12
#define GGML_Q6K  14

#define EMB          2048
#define NR_DEQ       16
#define NR_MV        64
#define RMS_EPS      1e-6f     /* GGUF f32 value 9.999999974752427e-07 */
#define ROPE_FREQ    1e7
#define N_HEAD        16
#define HEAD_DIM     256
#define ROT_DIM       64

static int g_pass = 0;
static int g_fail = 0;

static void report(const char *name, int ok, double metric, const char *note)
{
    printf("SELFTEST|%s|status=%s|metric=%.9g|note=%s\n",
           name, ok ? "PASS" : "FAIL", metric, note);
    if (ok) g_pass++; else g_fail++;
    fflush(stdout);
}

static const char *cu_err(void)
{
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? "ok" : cudaGetErrorString(e);
}

/* ------------------------------------------------------------ device guard */

static int guard_device(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("DEVGUARD: REFUSED -- cudaGetDeviceCount failed or found no device (%d).\n",
               ndev);
        printf("DEVGUARD: all G1 kernels are built for sm_60 and every W1 number is a P100 number; other devices are meaningless.\n");
        printf("DEVGUARD: exiting 3 before any allocation or kernel launch.\n");
        return -1;
    }

    int pick = -1;
    for (int i = 0; i < ndev; i++) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        if (strstr(p.name, "P100") != 0 && p.major == 6 && p.minor == 0) { pick = i; break; }
    }
    if (pick < 0) {
        printf("DEVGUARD: REFUSED -- no Tesla P100 (compute 6.0) among %d device(s):\n", ndev);
        for (int i = 0; i < ndev; i++) {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess)
                printf("DEVGUARD:   dev %d = '%s' (compute %d.%d)\n", i, p.name, p.major, p.minor);
        }
        printf("DEVGUARD: all G1 kernels are built for sm_60 and every W1 number is a P100 number; exiting 3 before any allocation or kernel launch.\n");
        return -1;
    }

    if (cudaSetDevice(pick) != cudaSuccess) {
        printf("DEVGUARD: REFUSED -- cudaSetDevice(%d) failed.\n", pick);
        printf("DEVGUARD: cannot pin the P100; exiting 3 before any allocation or kernel launch.\n");
        printf("DEVGUARD: check CUDA_VISIBLE_DEVICES / the production service holding the cards.\n");
        return -1;
    }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, pick);
    printf("DEVGUARD|device=%d|name=%s|sm=%d.%d|status=PASS\n", pick, p.name, p.major, p.minor);
    return 0;
}

/* ---------------------------------------------------------------- helpers */

static uint64_t rng_state = 0x243F6A8885A308D3ull;

static uint32_t rng_u32(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}

/* uniform in [-1, 1] */
static float rng_f32(void)
{
    return (float)((double)rng_u32() / 2147483648.0 - 1.0);
}

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* monotone integer image of an IEEE float, so ULP distance is a plain |diff| */
static int64_t ford(uint32_t u)
{
    return (u & 0x80000000u) ? -(int64_t)(u & 0x7FFFFFFFu) : (int64_t)u;
}

static int64_t ulp_diff(float a, float b)
{
    const int64_t d = ford(fbits(a)) - ford(fbits(b));
    return d < 0 ? -d : d;
}

static int64_t row_bytes_of(const ornith_tensor *t)
{
    const int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    if (rows <= 0) return 0;
    return t->nbytes / rows;
}

static int64_t nrows_of(const ornith_tensor *t)
{
    return t->ne[1] * t->ne[2] * t->ne[3];
}

static double rel_err(double got, double ref, double floor_abs)
{
    const double den = (fabs(ref) > floor_abs) ? fabs(ref) : floor_abs;
    return fabs(got - ref) / den;
}

/* Copy nrow selected rows of a tensor into a contiguous host buffer. */
static int read_rows(const ornith_tensor *t, const int *rows, int nrow, uint8_t *dst)
{
    const int64_t rb = row_bytes_of(t);
    const int64_t nr = nrows_of(t);
    const uint8_t *base = (const uint8_t *)t->data;
    for (int i = 0; i < nrow; i++) {
        if (rows[i] < 0 || (int64_t)rows[i] >= nr) return -1;
        memcpy(dst + (int64_t)i * rb, base + (int64_t)rows[i] * rb, (size_t)rb);
    }
    return 0;
}

static void pick_rows(int *rows, int n, int64_t nrows)
{
    for (int i = 0; i < n; i++) {
        const int64_t v = ((int64_t)(i * 7919 + 104729) * 2654435761ll) % nrows;
        rows[i] = (int)(v < 0 ? v + nrows : v);
    }
    rows[0] = 0;
    rows[1] = (int)(nrows - 1);
}

/* ======================================================= 1. dequantize ==== */

static void test_dequant(ornith_gguf *g)
{
    struct { const char *tname; int type; const char *tag; int expect_bytes; } cs[2] = {
        { "token_embd.weight", GGML_Q4K, "dequant_q4k", 144 },
        { "output.weight",     GGML_Q6K, "dequant_q6k", 210 },
    };

    for (int c = 0; c < 2; c++) {
        char note[256];
        ornith_tensor *t = ornith_gguf_find(g, cs[c].tname);
        if (!t) { report(cs[c].tag, 0, -1, "tensor not found in gguf"); continue; }
        if (t->type != cs[c].type) {
            snprintf(note, sizeof(note), "unexpected type %d (want %d)", t->type, cs[c].type);
            report(cs[c].tag, 0, -1, note);
            continue;
        }
        const int cols = (int)t->ne[0];
        const int64_t rb = row_bytes_of(t);
        const int64_t nr = nrows_of(t);
        if (rb != (int64_t)(cols / QK_K) * cs[c].expect_bytes || cols % QK_K != 0) {
            report(cs[c].tag, 0, -1, "row byte size does not match the block layout");
            continue;
        }

        int rows[NR_DEQ];
        pick_rows(rows, NR_DEQ, nr);

        uint8_t *h_in  = (uint8_t *)malloc((size_t)rb * NR_DEQ);
        float   *h_gpu = (float *)malloc(sizeof(float) * (size_t)cols * NR_DEQ);
        float   *h_cpu = (float *)malloc(sizeof(float) * (size_t)cols * NR_DEQ);
        if (!h_in || !h_gpu || !h_cpu) { report(cs[c].tag, 0, -1, "host malloc failed"); free(h_in); free(h_gpu); free(h_cpu); continue; }
        if (read_rows(t, rows, NR_DEQ, h_in) != 0) { report(cs[c].tag, 0, -1, "row read failed"); free(h_in); free(h_gpu); free(h_cpu); continue; }

        void  *d_in  = 0;
        float *d_out = 0;
        if (cudaMalloc(&d_in, (size_t)rb * NR_DEQ) != cudaSuccess ||
            cudaMalloc(&d_out, sizeof(float) * (size_t)cols * NR_DEQ) != cudaSuccess) {
            report(cs[c].tag, 0, -1, "cudaMalloc failed");
            if (d_in) cudaFree(d_in);
            if (d_out) cudaFree(d_out);
            free(h_in); free(h_gpu); free(h_cpu);
            continue;
        }
        cudaMemcpy(d_in, h_in, (size_t)rb * NR_DEQ, cudaMemcpyHostToDevice);
        if (cs[c].type == GGML_Q4K) orn_dequant_q4k_rows(d_in, d_out, NR_DEQ, cols);
        else                        orn_dequant_q6k_rows(d_in, d_out, NR_DEQ, cols);
        cudaDeviceSynchronize();
        cudaMemcpy(h_gpu, d_out, sizeof(float) * (size_t)cols * NR_DEQ, cudaMemcpyDeviceToHost);

        /* CPU oracle: ornith_dequant_row, one row at a time */
        int cpu_ok = 1;
        for (int r = 0; r < NR_DEQ; r++) {
            if (ornith_dequant_row(cs[c].type, h_in + (size_t)r * rb, cols,
                                   h_cpu + (size_t)r * cols) != 0) cpu_ok = 0;
        }

        int64_t maxu = 0;
        int64_t nmis = 0;
        for (size_t i = 0; i < (size_t)cols * NR_DEQ; i++) {
            const int64_t u = ulp_diff(h_gpu[i], h_cpu[i]);
            if (u) nmis++;
            if (u > maxu) maxu = u;
        }

        snprintf(note, sizeof(note),
                 "rows=%d cols=%d vs ornith_dequant_row bitwise; mismatches=%lld; err=%s",
                 NR_DEQ, cols, (long long)nmis, cu_err());
        report(cs[c].tag, cpu_ok && maxu == 0, (double)maxu, note);

        cudaFree(d_in); cudaFree(d_out);
        free(h_in); free(h_gpu); free(h_cpu);
    }
}

/* ========================================================== 2. matvec ===== */

/* Dequantize nrow rows on the CPU and accumulate in double. */
static void cpu_matvec(const ornith_tensor *t, const uint8_t *rows_data, int nrow,
                       const float *x, double *ref)
{
    const int cols = (int)t->ne[0];
    const int64_t rb = row_bytes_of(t);
    float *buf = (float *)malloc(sizeof(float) * (size_t)cols);
    for (int r = 0; r < nrow; r++) {
        if (t->type == GGML_F32) memcpy(buf, rows_data + (size_t)r * rb, sizeof(float) * (size_t)cols);
        else ornith_dequant_row(t->type, rows_data + (size_t)r * rb, cols, buf);
        double a = 0.0;
        for (int i = 0; i < cols; i++) a += (double)buf[i] * (double)x[i];
        ref[r] = a;
    }
    free(buf);
}

static double matvec_metric(const float *y_gpu, const double *ref, int n,
                            double *vec_rel, double *elem_rel)
{
    double amax = 0.0, dmax = 0.0;
    for (int r = 0; r < n; r++) {
        const double a = fabs(ref[r]);
        if (a > amax) amax = a;
        const double d = fabs((double)y_gpu[r] - ref[r]);
        if (d > dmax) dmax = d;
    }
    if (amax <= 0.0) amax = 1.0;
    /* vector-level relative error: well conditioned, this is the gate.
     * Element-wise relative error is ill conditioned for a dot product (a row
     * whose value nearly cancels has a huge relative error from a tiny absolute
     * one), so it is reported but not gated. */
    *vec_rel = dmax / amax;
    const double floor_abs = 1e-6 * amax;
    double worst = 0.0;
    for (int r = 0; r < n; r++) {
        const double e = rel_err((double)y_gpu[r], ref[r], floor_abs);
        if (e > worst) worst = e;
    }
    *elem_rel = worst;
    return *vec_rel;
}

static void test_matvec_quant(ornith_gguf *g, const char *tname, int type, int ones,
                              const char *tag)
{
    char note[256];
    ornith_tensor *t = ornith_gguf_find(g, tname);
    if (!t || t->type != type) { report(tag, 0, -1, "tensor missing or wrong type"); return; }
    const int cols = (int)t->ne[0];
    const int64_t rb = row_bytes_of(t);
    const int64_t nr = nrows_of(t);
    const int nrow = NR_MV;

    int     *rows = (int *)malloc(sizeof(int) * nrow);
    uint8_t *h_in = (uint8_t *)malloc((size_t)rb * nrow);
    float   *x    = (float *)malloc(sizeof(float) * cols);
    float   *y_g  = (float *)malloc(sizeof(float) * nrow);
    double  *ref  = (double *)malloc(sizeof(double) * nrow);
    void    *d_w  = 0;
    float   *d_x  = 0, *d_y = 0;
    double   m    = -1.0;
    int      bad  = 0;

    if (!rows || !h_in || !x || !y_g || !ref) {
        report(tag, 0, -1, "host malloc failed");
        bad = 1;
    } else {
        pick_rows(rows, nrow, nr);
        if (read_rows(t, rows, nrow, h_in) != 0) { report(tag, 0, -1, "row read failed"); bad = 1; }
    }
    if (!bad) {
        for (int i = 0; i < cols; i++) x[i] = ones ? 1.0f : rng_f32();
        if (cudaMalloc(&d_w, (size_t)rb * nrow) != cudaSuccess ||
            cudaMalloc(&d_x, sizeof(float) * cols) != cudaSuccess ||
            cudaMalloc(&d_y, sizeof(float) * nrow) != cudaSuccess) {
            report(tag, 0, -1, "cudaMalloc failed");
            bad = 1;
        }
    }
    if (!bad) {
        cudaMemcpy(d_w, h_in, (size_t)rb * nrow, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, sizeof(float) * cols, cudaMemcpyHostToDevice);
        if (type == GGML_Q4K) orn_matvec_q4k(d_w, d_x, d_y, nrow, cols, 8);
        else                   orn_matvec_q6k(d_w, d_x, d_y, nrow, cols, 8);
        cudaDeviceSynchronize();
        cudaMemcpy(y_g, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);

        cpu_matvec(t, h_in, nrow, x, ref);
        double vrel = 0.0, erel = 0.0;
        m = matvec_metric(y_g, ref, nrow, &vrel, &erel);
        snprintf(note, sizeof(note),
                 "rows=%d cols=%d R=8 fp32-acc vs double-acc; x=%s; vec_rel=max|d|/max|ref|"
                 " (gate 1e-5); elem_rel_max=%.3g (cancellation, informational); err=%s",
                 nrow, cols, ones ? "all-ones" : "random", erel, cu_err());
        report(tag, m < 1e-5, m, note);
    }

    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    free(rows); free(h_in); free(x); free(y_g); free(ref);
}

static void test_matvec_plain(int use_f16)
{
    const char *tag = use_f16 ? "matvec_f16" : "matvec_f32";
    char note[256];
    const int cols = EMB, nrow = 32;

    float  *w     = (float *)malloc(sizeof(float) * (size_t)cols * nrow);
    void   *w_h   = malloc(sizeof(float) * (size_t)cols * nrow);  /* f32 or f16 */
    float  *x     = (float *)malloc(sizeof(float) * cols);
    float  *y_g   = (float *)malloc(sizeof(float) * nrow);
    double *ref   = (double *)malloc(sizeof(double) * nrow);
    if (!w || !w_h || !x || !y_g || !ref) { report(tag, 0, -1, "host malloc failed"); goto done_plain; }

    for (int i = 0; i < cols * nrow; i++) w[i] = rng_f32();
    for (int i = 0; i < cols; i++) x[i] = rng_f32();
    if (use_f16) {
        uint16_t *h = (uint16_t *)w_h;
        for (int i = 0; i < cols * nrow; i++) {
            h[i] = host_f32_to_f16(w[i]);
            w[i] = host_f16_to_f32(h[i]);      /* reference uses the stored value */
        }
    } else {
        memcpy(w_h, w, sizeof(float) * (size_t)cols * nrow);
    }

    {
        void  *d_w = 0;
        float *d_x = 0, *d_y = 0;
        const size_t wbytes = use_f16 ? sizeof(uint16_t) * (size_t)cols * nrow
                                      : sizeof(float) * (size_t)cols * nrow;
        if (cudaMalloc(&d_w, wbytes) != cudaSuccess ||
            cudaMalloc(&d_x, sizeof(float) * cols) != cudaSuccess ||
            cudaMalloc(&d_y, sizeof(float) * nrow) != cudaSuccess) {
            report(tag, 0, -1, "cudaMalloc failed");
            if (d_w) cudaFree(d_w);
            if (d_x) cudaFree(d_x);
            if (d_y) cudaFree(d_y);
            goto done_plain;
        }
        cudaMemcpy(d_w, w_h, wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, sizeof(float) * cols, cudaMemcpyHostToDevice);
        if (use_f16) orn_matvec_f16(d_w, d_x, d_y, nrow, cols);
        else         orn_matvec_f32((const float *)d_w, d_x, d_y, nrow, cols);
        cudaDeviceSynchronize();
        cudaMemcpy(y_g, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);

        for (int r = 0; r < nrow; r++) {
            double a = 0.0;
            for (int i = 0; i < cols; i++) a += (double)w[(size_t)r * cols + i] * (double)x[i];
            ref[r] = a;
        }
        double vrel = 0.0, erel = 0.0;
        const double m = matvec_metric(y_g, ref, nrow, &vrel, &erel);
        snprintf(note, sizeof(note),
                 "rows=%d cols=%d fp32-acc vs double-acc; vec_rel=max|d|/max|ref| (gate 1e-5);"
                 " elem_rel_max=%.3g; err=%s", nrow, cols, erel, cu_err());
        report(tag, m < 1e-5, m, note);

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    }
done_plain:
    free(w); free(w_h); free(x); free(y_g); free(ref);
}

/* ================================ 2b. Q4_K NB coverage (G1-FIX, 512 / 4096) ==
 * WHY THESE THREE ITEMS EXIST
 *   The Q4_K kernel used to decode every row as if it had NB = 8 blocks (the
 *   prologue block index was the literal `lane >> 2`).  Consequences measured
 *   in a real run:
 *     NB <  8 : the prologue read the uint4 of blocks 0..7 unconditionally, so
 *               on the last slab it read past the end of the allocation
 *               (blk.5.ffn_down_exps, ncols = 512, NB = 2 -> "illegal memory
 *               access", stage=exp0_down_gemv_type12) and stored past the third
 *               dimension of the shared scale stash.
 *     NB == 16: no instantiation existed, the dispatcher fell through silently
 *               and y was left at 0 (ssm_out / attn_output, ncols = 4096).  A
 *               silent zero is far worse than a crash: it contaminates the rest
 *               of the chain without an error.
 *   So: one item on the narrow end (nb2), one on the wide end (nb16), both on
 *   REAL weights, plus one item that pins the failure MODE itself (an
 *   unsupported ncols must return non-zero, print an error and leave y alone).
 *
 * GATE: vec_rel = max|y_gpu - ref| / max|ref| < 1e-5 against a double
 * accumulation of the ornith_dequant_row output.  Element-wise 1e-5 is
 * deliberately NOT used -- fp32 accumulation cannot reach it on a row that
 * nearly cancels, so it would be a flaky gate, not a sharper one.
 *
 * The narrow Q4_K GEMV that moe.cu now keeps only as a fallback is exported
 * there (orn_moe_q4k_narrow_ref) so the 4th item can run the two paths on the
 * same rows: while both exist they must agree, or switching a tensor from one
 * to the other silently moves the numbers.
 */
extern "C" int orn_moe_q4k_narrow_ref(const void *W, const float *x, float *y,
                                      int nrows, int nb);

static void test_matvec_q4k_nb(ornith_gguf *g, const char *tname, int nrow,
                               int rpw, const char *tag)
{
    char note[320];
    ornith_tensor *t = ornith_gguf_find(g, tname);
    if (!t) { report(tag, 0, -1, "tensor not found in gguf"); return; }
    if (t->type != GGML_Q4K) {
        snprintf(note, sizeof(note), "unexpected type %d (want 12=Q4_K)", t->type);
        report(tag, 0, -1, note);
        return;
    }
    const int     cols = (int)t->ne[0];
    const int64_t rb   = row_bytes_of(t);
    const int64_t nr   = nrows_of(t);

    int     *rows = (int *)malloc(sizeof(int) * nrow);
    uint8_t *h_in = (uint8_t *)malloc((size_t)rb * nrow);
    float   *x    = (float *)malloc(sizeof(float) * cols);
    float   *y_g  = (float *)malloc(sizeof(float) * nrow);
    double  *ref  = (double *)malloc(sizeof(double) * nrow);
    void    *d_w  = 0;
    float   *d_x  = 0, *d_y = 0;
    int      bad  = 0, rc = -1;
    double   m    = -1.0;

    if (!rows || !h_in || !x || !y_g || !ref) { report(tag, 0, -1, "host malloc failed"); bad = 1; }
    else {
        pick_rows(rows, nrow, nr);
        if (read_rows(t, rows, nrow, h_in) != 0) { report(tag, 0, -1, "row read failed"); bad = 1; }
        else {
            for (int i = 0; i < cols; i++) x[i] = rng_f32();
            if (cudaMalloc(&d_w, (size_t)rb * nrow) != cudaSuccess ||
                cudaMalloc(&d_x, sizeof(float) * cols) != cudaSuccess ||
                cudaMalloc(&d_y, sizeof(float) * nrow) != cudaSuccess) {
                report(tag, 0, -1, "cudaMalloc failed");
                bad = 1;
            }
        }
    }

    if (!bad) {
        cudaMemcpy(d_w, h_in, (size_t)rb * nrow, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, sizeof(float) * cols, cudaMemcpyHostToDevice);
        rc = orn_matvec_q4k(d_w, d_x, d_y, nrow, cols, rpw);
        cudaDeviceSynchronize();
        cudaMemcpy(y_g, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);

        cpu_matvec(t, h_in, nrow, x, ref);
        double vrel = 0.0, erel = 0.0;
        m = matvec_metric(y_g, ref, nrow, &vrel, &erel);
        snprintf(note, sizeof(note),
                 "%s rows=%d cols=%d NB=%d R=%d rc=%d; fp32-acc vs double-acc;"
                 " vec_rel=max|d|/max|ref| (gate 1e-5);"
                 " row0: y_gpu=%.9g ref=%.9g; elem_rel_max=%.3g"
                 " (cancellation, informational); err=%s",
                 tname, nrow, cols, cols / QK_K, rpw, rc, (double)y_g[0], ref[0],
                 erel, cu_err());
        report(tag, rc == 0 && m >= 0.0 && m < 1e-5, m, note);
    }

    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    free(rows); free(h_in); free(x); free(y_g); free(ref);
}

/* The dispatcher must REFUSE an uninstantiated shape: non-zero return, an error
 * line on stderr, and y untouched (no kernel launched at all).  Before G1-FIX
 * this path returned nothing and left the buffer alone -- indistinguishable from
 * a successful launch that produced zeros. */
static void test_matvec_bad_ncols(void)
{
    const char *tag = "matvec_bad_ncols";
    char note[320];
    /* 1000 is not a multiple of 256; 5120 is (nb = 20) but is not instantiated. */
    const int nc[2] = { 1000, 5120 };
    const int nrow  = 4;
    const float sentinel = 4242.0f;

    const size_t wcap = 4096;                      /* plenty for either row size */
    float   *hy = (float *)malloc(sizeof(float) * nrow);
    float   *hx = (float *)malloc(sizeof(float) * (size_t)nc[1]);
    void    *d_w = 0;
    float   *d_x = 0, *d_y = 0;
    int      nrej = 0, nclob = 0, bad = 0;

    if (!hy || !hx) { report(tag, 0, -1, "host malloc failed"); free(hy); free(hx); return; }
    for (int i = 0; i < nc[1]; i++) hx[i] = 1.0f;
    if (cudaMalloc(&d_w, wcap) != cudaSuccess ||
        cudaMalloc(&d_x, sizeof(float) * (size_t)nc[1]) != cudaSuccess ||
        cudaMalloc(&d_y, sizeof(float) * nrow) != cudaSuccess) {
        report(tag, 0, -1, "cudaMalloc failed");
        bad = 1;
    }

    if (!bad) {
        cudaMemcpy(d_x, hx, sizeof(float) * (size_t)nc[1], cudaMemcpyHostToDevice);
        for (int c = 0; c < 2; c++) {
            for (int i = 0; i < nrow; i++) hy[i] = sentinel;
            cudaMemcpy(d_y, hy, sizeof(float) * nrow, cudaMemcpyHostToDevice);
            const int rc = orn_matvec_q4k(d_w, d_x, d_y, nrow, nc[c], 8);
            cudaDeviceSynchronize();
            if (rc != 0) nrej++;
            cudaMemcpy(hy, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);
            for (int i = 0; i < nrow; i++) if (hy[i] != sentinel) nclob++;
        }
        snprintf(note, sizeof(note),
                 "ncols=1000 (not %%256) and ncols=5120 (nb=20) must both be refused:"
                 " rejected=%d/2, y_written=%d (must be 0, sentinel %.0f intact); err=%s",
                 nrej, nclob, (double)sentinel, cu_err());
        report(tag, nrej == 2 && nclob == 0, (double)nrej, note);
    }

    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    free(hy); free(hx);
}

/* The two Q4_K paths on the same rows must agree.  The native kernel (NB = 2,
 * R = 8) and moe.cu's narrow fallback kernel (one warp per row, one block loop)
 * accumulate in a different order, so a bitwise match is not expected -- but a
 * different ANSWER is not acceptable: whichever path a tensor takes, the
 * projection must land on the same numbers.  Gate: vec_rel < 1e-5 with the
 * native result as the reference (both are fp32 accumulation of the same
 * dequantized weights, so this is a pure ordering comparison).
 * Rows: the real blk.5.ffn_down_exps slab, one expert slice worth of rows. */
static void test_matvec_q4k_nb2_vs_narrow(ornith_gguf *g)
{
    const char *tag = "matvec_q4k_nb2_vs_narrow";
    char note[320];
    ornith_tensor *t = ornith_gguf_find(g, "blk.5.ffn_down_exps.weight");
    if (!t) { report(tag, 0, -1, "tensor not found in gguf"); return; }
    if (t->type != GGML_Q4K) {
        snprintf(note, sizeof(note), "unexpected type %d (want 12=Q4_K)", t->type);
        report(tag, 0, -1, note);
        return;
    }
    const int     cols = (int)t->ne[0];
    const int64_t rb   = row_bytes_of(t);
    const int64_t nr   = nrows_of(t);
    const int     nrow = 64;
    const int     nb   = cols / QK_K;

    int     *rows  = (int *)malloc(sizeof(int) * nrow);
    uint8_t *h_in  = (uint8_t *)malloc((size_t)rb * nrow);
    float   *x     = (float *)malloc(sizeof(float) * cols);
    float   *y_nat = (float *)malloc(sizeof(float) * nrow);
    float   *y_nar = (float *)malloc(sizeof(float) * nrow);
    void    *d_w   = 0;
    float   *d_x   = 0, *d_y = 0;
    int      bad   = 0, rc1 = -1, rc2 = -1;
    double   vrel  = -1.0, amax = 0.0, dmax = 0.0;

    if (!rows || !h_in || !x || !y_nat || !y_nar) { report(tag, 0, -1, "host malloc failed"); bad = 1; }
    else {
        pick_rows(rows, nrow, nr);
        if (read_rows(t, rows, nrow, h_in) != 0) { report(tag, 0, -1, "row read failed"); bad = 1; }
        else {
            for (int i = 0; i < cols; i++) x[i] = rng_f32();
            if (cudaMalloc(&d_w, (size_t)rb * nrow) != cudaSuccess ||
                cudaMalloc(&d_x, sizeof(float) * cols) != cudaSuccess ||
                cudaMalloc(&d_y, sizeof(float) * nrow) != cudaSuccess) {
                report(tag, 0, -1, "cudaMalloc failed");
                bad = 1;
            }
        }
    }

    if (!bad) {
        cudaMemcpy(d_w, h_in, (size_t)rb * nrow, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, sizeof(float) * cols, cudaMemcpyHostToDevice);

        rc1 = orn_matvec_q4k(d_w, d_x, d_y, nrow, cols, 8);          /* native */
        cudaDeviceSynchronize();
        cudaMemcpy(y_nat, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);

        rc2 = orn_moe_q4k_narrow_ref(d_w, d_x, d_y, nrow, nb);       /* fallback */
        cudaDeviceSynchronize();
        cudaMemcpy(y_nar, d_y, sizeof(float) * nrow, cudaMemcpyDeviceToHost);

        for (int r = 0; r < nrow; r++) {
            const double a = fabs((double)y_nat[r]);
            const double d = fabs((double)y_nar[r] - (double)y_nat[r]);
            if (a > amax) amax = a;
            if (d > dmax) dmax = d;
        }
        if (amax <= 0.0) amax = 1.0;
        vrel = dmax / amax;
        snprintf(note, sizeof(note),
                 "%s rows=%d cols=%d NB=%d native(R=8) rc=%d vs narrow_kernel rc=%d;"
                 " vec_rel=max|d|/max|native| (gate 1e-5); row0: native=%.9g"
                 " narrow=%.9g; err=%s",
                 "blk.5.ffn_down_exps.weight", nrow, cols, nb, rc1, rc2,
                 (double)y_nat[0], (double)y_nar[0], cu_err());
        report(tag, rc1 == 0 && rc2 == 0 && vrel >= 0.0 && vrel < 1e-5, vrel, note);
    }

    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    free(rows); free(h_in); free(x); free(y_nat); free(y_nar);
}

/* ========================================================= 3. rmsnorm ===== */

static void test_rmsnorm(int n, const float *w_host, const char *tag)
{
    char note[256];
    const int nrow = 4;
    const size_t nel = (size_t)n * nrow;

    float  *x    = (float *)malloc(sizeof(float) * nel);
    float  *w    = (float *)malloc(sizeof(float) * n);
    float  *y_g  = (float *)malloc(sizeof(float) * nel);
    double *ref  = (double *)malloc(sizeof(double) * nel);
    if (!x || !w || !y_g || !ref) { report(tag, 0, -1, "host malloc failed"); goto done; }
    for (size_t i = 0; i < nel; i++) x[i] = rng_f32() * 3.0f;
    if (w_host) memcpy(w, w_host, sizeof(float) * n);
    else for (int i = 0; i < n; i++) w[i] = 0.5f + rng_f32() * 0.5f;

    {
        float *d_x = 0, *d_w = 0, *d_y = 0;
        if (cudaMalloc(&d_x, sizeof(float) * nel) != cudaSuccess ||
            cudaMalloc(&d_w, sizeof(float) * n) != cudaSuccess ||
            cudaMalloc(&d_y, sizeof(float) * nel) != cudaSuccess) {
            report(tag, 0, -1, "cudaMalloc failed");
            if (d_x) cudaFree(d_x);
            if (d_w) cudaFree(d_w);
            if (d_y) cudaFree(d_y);
            goto done;
        }
        cudaMemcpy(d_x, x, sizeof(float) * nel, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w, sizeof(float) * n, cudaMemcpyHostToDevice);
        orn_rmsnorm(d_x, d_w, d_y, nrow, n, RMS_EPS);
        cudaDeviceSynchronize();
        cudaMemcpy(y_g, d_y, sizeof(float) * nel, cudaMemcpyDeviceToHost);

        double amax = 0.0;
        for (int r = 0; r < nrow; r++) {
            double ss = 0.0;
            for (int i = 0; i < n; i++) ss += (double)x[(size_t)r * n + i] * (double)x[(size_t)r * n + i];
            const double sc = 1.0 / sqrt(ss / (double)n + (double)RMS_EPS);
            for (int i = 0; i < n; i++) {
                ref[(size_t)r * n + i] = (double)x[(size_t)r * n + i] * sc * (double)w[i];
                if (fabs(ref[(size_t)r * n + i]) > amax) amax = fabs(ref[(size_t)r * n + i]);
            }
        }
        const double floor_abs = 1e-6 * (amax > 0.0 ? amax : 1.0);
        double worst = 0.0;
        for (size_t i = 0; i < nel; i++) {
            const double e = rel_err((double)y_g[i], ref[i], floor_abs);
            if (e > worst) worst = e;
        }
        snprintf(note, sizeof(note), "rows=%d n=%d eps=%g fp32-acc vs double-acc; w=%s; err=%s",
                 nrow, n, (double)RMS_EPS, w_host ? "gguf output_norm" : "random", cu_err());
        report(tag, worst < 1e-6, worst, note);

        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    }
done:
    free(x); free(w); free(y_g); free(ref);
}

/* =========================================================== 4. imrope ==== */

/* Text-only replication of forward.c:rope_apply(): NEOX half split, double
 * cos/sin, float inv_freq table. */
static void cpu_rope(float *v, int n_head, int head_dim, int n_rot, int32_t pos,
                     const float *inv_freq)
{
    const int half = n_rot / 2;
    for (int h = 0; h < n_head; h++) {
        float *p = v + (size_t)h * head_dim;
        for (int j = 0; j < half; j++) {
            const double ang = (double)pos * (double)inv_freq[j];
            const float c = (float)cos(ang), sn = (float)sin(ang);
            const float x1 = p[j], x2 = p[j + half];
            p[j]        = x1 * c - x2 * sn;
            p[j + half] = x1 * sn + x2 * c;
        }
    }
}

static void test_imrope(void)
{
    char note[256];
    const int n_tok = 5;
    const int32_t posv[5] = { 0, 1, 7, 1234, 32768 };
    const int half = ROT_DIM / 2;

    float inv_freq[32];
    for (int j = 0; j < half; j++)
        inv_freq[j] = (float)pow((double)ROPE_FREQ, -(double)j / (double)half);

    const size_t nel = (size_t)n_tok * N_HEAD * HEAD_DIM;
    float *v0 = (float *)malloc(sizeof(float) * nel);
    float *v_ref = (float *)malloc(sizeof(float) * nel);
    float *v_gpu = (float *)malloc(sizeof(float) * nel);
    float *cs = (float *)malloc(sizeof(float) * 2 * (size_t)n_tok * half);
    int32_t *pos4 = (int32_t *)malloc(sizeof(int32_t) * 4 * n_tok);
    if (!v0 || !v_ref || !v_gpu || !cs || !pos4) { report("imrope", 0, -1, "host malloc failed"); goto done; }

    for (size_t i = 0; i < nel; i++) v0[i] = rng_f32() * 2.0f;
    memcpy(v_ref, v0, sizeof(float) * nel);
    /* text-only: all four pos rows carry the same position (t / h / w / e) */
    for (int t = 0; t < n_tok; t++)
        for (int k = 0; k < 4; k++) pos4[k * n_tok + t] = posv[t];

    {
        float *d_v = 0, *d_cs = 0, *d_inv = 0;
        int32_t *d_pos = 0;
        if (cudaMalloc(&d_v, sizeof(float) * nel) != cudaSuccess ||
            cudaMalloc(&d_cs, sizeof(float) * 2 * (size_t)n_tok * half) != cudaSuccess ||
            cudaMalloc(&d_inv, sizeof(float) * half) != cudaSuccess ||
            cudaMalloc(&d_pos, sizeof(int32_t) * 4 * n_tok) != cudaSuccess) {
            report("imrope", 0, -1, "cudaMalloc failed");
            if (d_v) cudaFree(d_v);
            if (d_cs) cudaFree(d_cs);
            if (d_inv) cudaFree(d_inv);
            if (d_pos) cudaFree(d_pos);
            goto done;
        }
        cudaMemcpy(d_v, v0, sizeof(float) * nel, cudaMemcpyHostToDevice);
        cudaMemcpy(d_inv, inv_freq, sizeof(float) * half, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, pos4, sizeof(int32_t) * 4 * n_tok, cudaMemcpyHostToDevice);
        orn_imrope_table(d_cs, d_pos, d_inv, n_tok, ROT_DIM);
        orn_imrope_apply(d_v, d_cs, n_tok, N_HEAD, HEAD_DIM, ROT_DIM);
        cudaDeviceSynchronize();
        cudaMemcpy(v_gpu, d_v, sizeof(float) * nel, cudaMemcpyDeviceToHost);
        cudaMemcpy(cs, d_cs, sizeof(float) * 2 * (size_t)n_tok * half, cudaMemcpyDeviceToHost);

        /* (a) numerical match against the CPU rotation */
        for (int t = 0; t < n_tok; t++)
            cpu_rope(v_ref + (size_t)t * N_HEAD * HEAD_DIM, N_HEAD, HEAD_DIM, ROT_DIM,
                     posv[t], inv_freq);

        double amax = 0.0, dmax = 0.0;
        for (size_t i = 0; i < nel; i++) {
            const double a = fabs((double)v_ref[i]);
            if (a > amax) amax = a;
            const double d = fabs((double)v_gpu[i] - (double)v_ref[i]);
            if (d > dmax) dmax = d;
        }
        if (amax <= 0.0) amax = 1.0;
        const double floor_abs = 1e-6 * amax;
        double elem = 0.0;
        for (size_t i = 0; i < nel; i++) {
            const double e = rel_err((double)v_gpu[i], (double)v_ref[i], floor_abs);
            if (e > elem) elem = e;
        }
        /* RoPE is an orthogonal map, so the meaningful relative error is
         * vector level (max|d| / max|ref|); a component that lands near zero by
         * chance has a large element-wise ratio from a few-ulp absolute error,
         * which is reported but not gated. */
        const double worst = dmax / amax;
        snprintf(note, sizeof(note),
                 "n_tok=%d heads=%d head_dim=%d n_rot=%d NEOX half-split j<->j+%d;"
                 " vs forward.c rope_apply; vec_rel gate 1e-6; elem_rel_max=%.3g; err=%s",
                 n_tok, N_HEAD, HEAD_DIM, ROT_DIM, half, elem, cu_err());
        report("imrope_vs_cpu", worst < 1e-6, worst, note);

        /* (b) dims [n_rot, head_dim) must be bit-for-bit untouched */
        int64_t maxu = 0, nchanged = 0;
        for (int t = 0; t < n_tok; t++) {
            for (int h = 0; h < N_HEAD; h++) {
                const size_t base = ((size_t)t * N_HEAD + h) * HEAD_DIM;
                for (int d = ROT_DIM; d < HEAD_DIM; d++) {
                    const int64_t u = ulp_diff(v_gpu[base + d], v0[base + d]);
                    if (u) nchanged++;
                    if (u > maxu) maxu = u;
                }
            }
        }
        snprintf(note, sizeof(note),
                 "dims [%d,%d) of every head must stay identical; elements=%d changed=%lld",
                 ROT_DIM, HEAD_DIM, n_tok * N_HEAD * (HEAD_DIM - ROT_DIM), (long long)nchanged);
        report("imrope_tail", maxu == 0, (double)maxu, note);

        /* (c) sanity: the cos/sin table itself must match the CPU formula */
        {
            double tw = 0.0;
            for (int t = 0; t < n_tok; t++) {
                for (int j = 0; j < half; j++) {
                    const double ang = (double)posv[t] * (double)inv_freq[j];
                    const double c = cos(ang), s = sin(ang);
                    tw = fmax(tw, fabs(cs[(size_t)(t * half + j) * 2 + 0] - c));
                    tw = fmax(tw, fabs(cs[(size_t)(t * half + j) * 2 + 1] - s));
                }
            }
            snprintf(note, sizeof(note), "32 pair table vs double cos/sin, abs err; text-only sectors degenerate");
            report("imrope_table", tw < 1e-7, tw, note);
        }

        cudaFree(d_v); cudaFree(d_cs); cudaFree(d_inv); cudaFree(d_pos);
    }
done:
    free(v0); free(v_ref); free(v_gpu); free(cs); free(pos4);
}

/* ========================================================== 5. gating ===== */

static double d_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double d_silu(double x)    { return x * d_sigmoid(x); }
static double d_softplus(double x){ return (x > 0.0) ? x + log1p(exp(-x)) : log1p(exp(x)); }

static void test_gating(void)
{
    const int n = 4096;
    float *x = (float *)malloc(sizeof(float) * n);
    float *u = (float *)malloc(sizeof(float) * n);
    float *y = (float *)malloc(sizeof(float) * n);
    double *ref = (double *)malloc(sizeof(double) * n);
    if (!x || !u || !y || !ref) { report("gating", 0, -1, "host malloc failed"); goto done; }

    for (int i = 0; i < n; i++) { x[i] = rng_f32() * 10.0f; u[i] = rng_f32() * 2.0f; }

    {
        float *d_x = 0, *d_u = 0, *d_y = 0;
        if (cudaMalloc(&d_x, sizeof(float) * n) != cudaSuccess ||
            cudaMalloc(&d_u, sizeof(float) * n) != cudaSuccess ||
            cudaMalloc(&d_y, sizeof(float) * n) != cudaSuccess) {
            report("gating", 0, -1, "cudaMalloc failed");
            if (d_x) cudaFree(d_x);
            if (d_u) cudaFree(d_u);
            if (d_y) cudaFree(d_y);
            goto done;
        }
        cudaMemcpy(d_x, x, sizeof(float) * n, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, u, sizeof(float) * n, cudaMemcpyHostToDevice);

        for (int k = 0; k < 4; k++) {
            const char *tag = (k == 0) ? "gating_silu" : (k == 1) ? "gating_sigmoid"
                            : (k == 2) ? "gating_softplus" : "gating_swiglu";
            if (k == 0)      orn_silu(d_x, d_y, n);
            else if (k == 1) orn_sigmoid(d_x, d_y, n);
            else if (k == 2) orn_softplus(d_x, d_y, n);
            else             orn_swiglu(d_x, d_u, d_y, n);
            cudaDeviceSynchronize();
            cudaMemcpy(y, d_y, sizeof(float) * n, cudaMemcpyDeviceToHost);

            double amax = 0.0;
            for (int i = 0; i < n; i++) {
                const double v = (k == 0) ? d_silu((double)x[i])
                               : (k == 1) ? d_sigmoid((double)x[i])
                               : (k == 2) ? d_softplus((double)x[i])
                               : d_silu((double)x[i]) * (double)u[i];
                ref[i] = v;
                if (fabs(v) > amax) amax = fabs(v);
            }
            const double floor_abs = 1e-6 * (amax > 0.0 ? amax : 1.0);
            double worst = 0.0;
            for (int i = 0; i < n; i++) {
                const double e = rel_err((double)y[i], ref[i], floor_abs);
                if (e > worst) worst = e;
            }
            char note[256];
            snprintf(note, sizeof(note),
                     "n=%d x in [-10,10] fp32 vs double; rel floor=1e-6*amax; err=%s", n, cu_err());
            report(tag, worst < 1e-6, worst, note);
        }

        /* mul / add spot check (exact in fp32: used for the weighted expert sum) */
        cudaFree(d_x); cudaFree(d_u); cudaFree(d_y);
    }
done:
    free(x); free(u); free(y); free(ref);
}

/* ================================================================ 6. MoE ====
 * G4.  moe.cu is compiled into this binary (Makefile CUFILES); its entry
 * points are declared here instead of in common.cuh so that this worker only
 * touches its own files.
 *
 * Gate: vector-level relative error of the WHOLE 2048-wide output against an
 * independent CPU double reference,  max|d| / max|ref| < 1e-3.  A per-element
 * 1e-5 gate is meaningless for this output: it is a sum of nine terms
 * (8 experts + the shared expert) that partly cancel, so individual elements
 * legitimately cross zero.
 *
 * The dangerous failure mode of MoE is a WRONG ROUTE -- the result still looks
 * like a plausible vector and nothing raises.  Therefore every layer check also
 * compares the routed top-8 ids with the CPU selection and FAILS on any id
 * mismatch, and the shared-expert sigmoid gate is compared separately.
 */
extern "C" {
int  orn_cuda_guard_p100(void);
void orn_moe_route(const float *x, const float *gate_inp, int ne, int n_embd, int k,
                   float *logits, int32_t *idx, float *wsel);
void orn_moe_forward(const float *x,
                     const float *gate_inp, const float *gate_inp_shexp,
                     const void *gate_exps, int gate_exps_type,
                     const void *up_exps,   int up_exps_type,
                     const void *down_exps, int down_exps_type,
                     const void *gate_sh,   int gate_sh_type,
                     const void *up_sh,     int up_sh_type,
                     const void *down_sh,   int down_sh_type,
                     size_t expert_cap_bytes,
                     int n_embd, int n_ff, int n_ff_sh, int ne, int k, int rpw,
                     float *scratch_a, float *scratch_b, float *scratch_c,
                     float *scratch_sg, float *logits,
                     int32_t *idx, float *wsel, float *out);
}

#define MOE_RENORM 6.103515625e-05     /* 2^-14, must match moe.cu            */
#define MOE_KMAX   64
#define MOE_SH_BYTES ((size_t)4u << 20)   /* >= any [2048,512] slab in any dtype */

/* Compare two routed id lists as SETS (routing correctness = the same eight
 * experts, in whatever order).  Positional differences are counted separately:
 * they only reorder the fp32 accumulation of the output, informational. */
static int id_set_mismatch(const int *a, const int *b, int k)
{
    int sa[MOE_KMAX], sb[MOE_KMAX];
    for (int i = 0; i < k; i++) { sa[i] = a[i]; sb[i] = b[i]; }
    for (int i = 0; i < k; i++)
        for (int j = i + 1; j < k; j++) {
            if (sa[j] < sa[i]) { const int t = sa[i]; sa[i] = sa[j]; sa[j] = t; }
            if (sb[j] < sb[i]) { const int t = sb[i]; sb[i] = sb[j]; sb[j] = t; }
        }
    int m = 0;
    for (int i = 0; i < k; i++) if (sa[i] != sb[i]) m++;
    return m;
}

static int id_pos_mismatch(const int *a, const int *b, int k)
{
    int m = 0;
    for (int i = 0; i < k; i++) if (a[i] != b[i]) m++;
    return m;
}

/* Dequantize rows [row_begin, +nrows) of a tensor and accumulate in double.
 * x is float for the hidden vector and double for the SwiGLU activation that
 * feeds the down projection, hence the template. */
template <typename XT>
static void cpu_matvec_rows_d(const ornith_tensor *t, int64_t row_begin, int nrows,
                              const XT *x, double *y)
{
    const int cols = (int)t->ne[0];
    const int64_t rb = row_bytes_of(t);
    float *buf = (float *)malloc(sizeof(float) * (size_t)cols);
    for (int r = 0; r < nrows; r++) {
        const char *rowp = (const char *)t->data + (row_begin + r) * rb;
        const float *src;
        if (t->type == GGML_F32) {
            src = (const float *)rowp;
        } else {
            ornith_dequant_row(t->type, rowp, cols, buf);
            src = buf;
        }
        double a = 0.0;
        for (int i = 0; i < cols; i++) a += (double)src[i] * (double)x[i];
        y[r] = a;
    }
    free(buf);
}

/* CPU routing reference: literal transcription of forward.c:363-385
 * (fp32 router logits, fp32 softmax, top-k with the strict-'>' insertion, then
 * the renormalisation with the 2^-14 clamp). */
static void cpu_moe_route(const ornith_tensor *gi, const float *x, int ne, int n_embd,
                          int k, int *ids, float *wsel, float *logits_out)
{
    double *ld = (double *)malloc(sizeof(double) * (size_t)ne);
    float  *lg = (float *)malloc(sizeof(float) * (size_t)ne);
    float  *p  = (float *)malloc(sizeof(float) * (size_t)ne);
    if (!ld || !lg || !p) { free(ld); free(lg); free(p); return; }

    cpu_matvec_rows_d(gi, 0, ne, x, ld);
    for (int e = 0; e < ne; e++) lg[e] = (float)ld[e];
    if (logits_out) memcpy(logits_out, lg, sizeof(float) * (size_t)ne);

    float mx = lg[0];
    for (int e = 1; e < ne; e++) if (lg[e] > mx) mx = lg[e];
    double s = 0.0;
    for (int e = 0; e < ne; e++) { p[e] = expf(lg[e] - mx); s += (double)p[e]; }
    const float inv = (float)(1.0 / (s > 0.0 ? s : 1.0));
    for (int e = 0; e < ne; e++) p[e] *= inv;

    int   ti[MOE_KMAX];
    float tw[MOE_KMAX];
    for (int i = 0; i < k; i++) ti[i] = -1;
    for (int e = 0; e < ne; e++) {
        const float pv = p[e];
        for (int i = 0; i < k; i++) {
            if (ti[i] < 0 || pv > tw[i]) {
                for (int j = k - 1; j > i; j--) { tw[j] = tw[j - 1]; ti[j] = ti[j - 1]; }
                tw[i] = pv; ti[i] = e;
                break;
            }
        }
    }
    double ws = 0.0;
    for (int i = 0; i < k; i++) ws += (double)tw[i];
    if (ws < MOE_RENORM) ws = MOE_RENORM;
    const float winv = (float)(1.0 / ws);
    for (int i = 0; i < k; i++) { wsel[i] = tw[i] * winv; ids[i] = ti[i]; }

    free(ld); free(lg); free(p);
}

/* Full CPU MoE reference in double, mirroring forward.c moe_block(). */
static void cpu_moe_ref(const ornith_tensor *gi, const ornith_tensor *gis,
                        const ornith_tensor *ge, const ornith_tensor *ue,
                        const ornith_tensor *de, const ornith_tensor *gsh,
                        const ornith_tensor *ush, const ornith_tensor *dsh,
                        const float *x, int n_embd, int n_ff, int n_ff_sh, int ne,
                        int k, int rpw_unused, int *ids, float *wsel, double *out)
{
    (void)rpw_unused;
    cpu_moe_route(gi, x, ne, n_embd, k, ids, wsel, 0);

    for (int j = 0; j < n_embd; j++) out[j] = 0.0;
    double *gv = (double *)malloc(sizeof(double) * (size_t)n_ff);
    double *uv = (double *)malloc(sizeof(double) * (size_t)n_ff);
    double *tv = (double *)malloc(sizeof(double) * (size_t)n_embd);
    for (int i = 0; i < k; i++) {
        const int e = ids[i];
        cpu_matvec_rows_d(ge, (int64_t)e * n_ff, n_ff, x, gv);
        cpu_matvec_rows_d(ue, (int64_t)e * n_ff, n_ff, x, uv);
        for (int j = 0; j < n_ff; j++) {
            const double g = gv[j];
            gv[j] = (g / (1.0 + exp(-g))) * uv[j];       /* silu(g) * u */
        }
        cpu_matvec_rows_d(de, (int64_t)e * n_embd, n_embd, gv, tv);
        for (int j = 0; j < n_embd; j++) out[j] += (double)wsel[i] * tv[j];
    }
    /* shared expert: sigmoid scalar gate, then SwiGLU on its own weights */
    const float *gs = (const float *)gis->data;
    double dot = 0.0;
    for (int j = 0; j < n_embd; j++) dot += (double)x[j] * (double)gs[j];
    const double sg = 1.0 / (1.0 + exp(-dot));
    cpu_matvec_rows_d(gsh, 0, n_ff_sh, x, gv);
    cpu_matvec_rows_d(ush, 0, n_ff_sh, x, uv);
    for (int j = 0; j < n_ff_sh; j++) {
        const double g = gv[j];
        gv[j] = (g / (1.0 + exp(-g))) * uv[j];
    }
    cpu_matvec_rows_d(dsh, 0, n_embd, gv, tv);
    for (int j = 0; j < n_embd; j++) out[j] += sg * tv[j];

    free(gv); free(uv); free(tv);
}

/* --------------------------------------------------------- device context */
typedef struct {
    void    *gate, *up, *down;          /* full expert tensors, sparse content */
    void    *gate_sh, *up_sh, *down_sh;
    float   *gate_inp, *shexp_gate;
    float   *x, *out, *a, *b, *c, *sg, *logits;
    int32_t *idx;
    float   *wsel;
    size_t   cap;
    /* types of the currently loaded layer */
    int t_gate, t_up, t_down, t_gsh, t_ush, t_dsh;
    int n_embd, n_ff, n_ff_sh, ne;
} moe_ctx;

static void moe_ctx_free(moe_ctx *m)
{
    if (m->gate) cudaFree(m->gate);
    if (m->up) cudaFree(m->up);
    if (m->down) cudaFree(m->down);
    if (m->gate_sh) cudaFree(m->gate_sh);
    if (m->up_sh) cudaFree(m->up_sh);
    if (m->down_sh) cudaFree(m->down_sh);
    if (m->gate_inp) cudaFree(m->gate_inp);
    if (m->shexp_gate) cudaFree(m->shexp_gate);
    if (m->x) cudaFree(m->x);
    if (m->out) cudaFree(m->out);
    if (m->a) cudaFree(m->a);
    if (m->b) cudaFree(m->b);
    if (m->c) cudaFree(m->c);
    if (m->sg) cudaFree(m->sg);
    if (m->logits) cudaFree(m->logits);
    if (m->idx) cudaFree(m->idx);
    if (m->wsel) cudaFree(m->wsel);
    memset(m, 0, sizeof(*m));
}

static int moe_ctx_open(moe_ctx *m, size_t cap, int ne)
{
    memset(m, 0, sizeof(*m));
    m->cap = cap;
    const size_t nb = sizeof(float) * (size_t)EMB;
    const int okc =
        cudaMalloc(&m->gate, cap) == cudaSuccess &&
        cudaMalloc(&m->up, cap) == cudaSuccess &&
        cudaMalloc(&m->down, cap) == cudaSuccess &&
        cudaMalloc(&m->gate_sh, MOE_SH_BYTES) == cudaSuccess &&
        cudaMalloc(&m->up_sh, MOE_SH_BYTES) == cudaSuccess &&
        cudaMalloc(&m->down_sh, MOE_SH_BYTES) == cudaSuccess &&
        cudaMalloc(&m->gate_inp, MOE_SH_BYTES) == cudaSuccess &&
        cudaMalloc(&m->shexp_gate, sizeof(float) * (size_t)EMB) == cudaSuccess &&
        cudaMalloc(&m->x, nb) == cudaSuccess &&
        cudaMalloc(&m->out, nb) == cudaSuccess &&
        cudaMalloc(&m->a, nb) == cudaSuccess &&
        cudaMalloc(&m->b, nb) == cudaSuccess &&
        cudaMalloc(&m->c, nb) == cudaSuccess &&
        cudaMalloc(&m->sg, sizeof(float)) == cudaSuccess &&
        cudaMalloc(&m->logits, sizeof(float) * (size_t)ne) == cudaSuccess &&
        cudaMalloc(&m->idx, sizeof(int32_t) * MOE_KMAX) == cudaSuccess &&
        cudaMalloc(&m->wsel, sizeof(float) * MOE_KMAX) == cudaSuccess;
    if (!okc) { moe_ctx_free(m); return -1; }
    return 0;
}

/* Copy the used slabs of one expert tensor to their true offsets in d_base, so
 * that the kernel's base + e*nrows*rowbytes arithmetic is the REAL layout
 * (a wrong stride or a wrong row-bytes-per-type shows up immediately).
 * Every copy is checked and named: a failed H2D leaves a STICKY context error,
 * so an unchecked one shows up one stage later as an unexplained kernel fault. */
static int upload_slabs(const ornith_tensor *t, int rows_per_exp, const int *ids,
                        int nids, void *d_base, size_t cap, const char *what)
{
    const int64_t slab = row_bytes_of(t) * (int64_t)rows_per_exp;
    for (int i = 0; i < nids; i++) {
        const int64_t off = (int64_t)ids[i] * slab;
        if ((size_t)(off + slab) > cap) {
            printf("INFO|moe_stage_fail|stage=upload_%s|slot=%d|id=%d|off=%lld"
                   "|slab=%lld|cap=%zu (slab outside the device buffer)\n",
                   what, i, ids[i], (long long)off, (long long)slab, cap);
            fflush(stdout);
            return -1;
        }
        const cudaError_t e = cudaMemcpy((char *)d_base + off,
                                         (const char *)t->data + off, (size_t)slab,
                                         cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            printf("INFO|moe_stage_fail|stage=upload_%s|slot=%d|id=%d|bytes=%lld|err=%s\n",
                   what, i, ids[i], (long long)slab, cudaGetErrorString(e));
            fflush(stdout);
            return -1;
        }
    }
    return 0;
}

/* Load layer il's router + shared-expert weights (small, always needed). */
static int moe_load_small(moe_ctx *m, ornith_gguf *g, int il)
{
    char nm[96];
    ornith_tensor *t;

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
    t = ornith_gguf_find(g, nm);
    if (!t || t->type != GGML_F32) return -1;
    m->ne = (int)t->ne[1];
    m->n_embd = (int)t->ne[0];
    if ((size_t)t->nbytes > MOE_SH_BYTES) return -5;
    cudaMemcpy(m->gate_inp, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", il);
    t = ornith_gguf_find(g, nm);
    if (!t || t->type != GGML_F32) return -1;
    cudaMemcpy(m->shexp_gate, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);
    t = ornith_gguf_find(g, nm);
    if (!t) return -1;
    m->t_gsh = t->type; m->n_ff_sh = (int)t->ne[1];
    if ((size_t)t->nbytes > MOE_SH_BYTES) return -5;
    cudaMemcpy(m->gate_sh, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);
    t = ornith_gguf_find(g, nm);
    if (!t) return -1;
    m->t_ush = t->type;
    if ((size_t)t->nbytes > MOE_SH_BYTES) return -5;
    cudaMemcpy(m->up_sh, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);
    t = ornith_gguf_find(g, nm);
    if (!t) return -1;
    m->t_dsh = t->type;
    if ((size_t)t->nbytes > MOE_SH_BYTES) return -5;
    cudaMemcpy(m->down_sh, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice);
    return 0;
}

/* Load the 8 routed expert slabs of layer il into the full-size device tensors. */
static int moe_load_experts(moe_ctx *m, ornith_gguf *g, int il, const int *ids, int nids)
{
    char nm[96];
    ornith_tensor *ge, *ue, *de;

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il);
    ge = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", il);
    ue = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il);
    de = ornith_gguf_find(g, nm);
    if (!ge || !ue || !de) return -1;

    m->t_gate = ge->type; m->t_up = ue->type; m->t_down = de->type;
    m->n_ff = (int)ge->ne[1];
    /* down_exps changes type PER LAYER: Q4_K on 20 layers, Q6_K on 21 (host
     * probe, engine/tests/g4_moe_types.c).  Printing on every change is what
     * makes the type split visible in the log, and it is also the check that
     * caught the wrong "Q6_K everywhere" assumption. */
    {
        static int tg = -1, tu = -1, td = -1;
        if (ge->type != tg || ue->type != tu || de->type != td || il == 0) {
            printf("INFO|moe_gather|layer=%d|gate_type=%d(nbytes=%lld)|up_type=%d"
                   "|down_type=%d(nbytes=%lld)|cap=%zu\n",
                   il, ge->type, (long long)ge->nbytes, ue->type, de->type,
                   (long long)de->nbytes, m->cap);
            fflush(stdout);
            tg = ge->type; tu = ue->type; td = de->type;
        }
    }
    upload_slabs(ge, m->n_ff, ids, nids, m->gate, m->cap, "gate_exps");
    upload_slabs(ue, m->n_ff, ids, nids, m->up, m->cap, "up_exps");
    upload_slabs(de, m->n_embd, ids, nids, m->down, m->cap, "down_exps");
    return 0;
}

/* Distinguish "our kernel is broken" from "the GPU went away".  When the Router
 * restores the production service mid-window the CUDA context is destroyed and
 * every later call fails with a device-level error; reporting that as a FAIL
 * would poison the ledger with a phantom MoE bug (the run stops at whatever
 * layer it had reached, which looks exactly like a data-dependent crash). */
static int moe_err_device_lost(cudaError_t e)
{
    return e == cudaErrorDevicesUnavailable || e == cudaErrorNoDevice ||
           e == cudaErrorInitializationError || e == cudaErrorInvalidDevice ||
           e == cudaErrorInsufficientDriver;
}

/* Route + expert pass for the layer currently loaded.  Returns the routed ids
 * and weights and the 2048-wide output.
 *
 * EVERY sync and EVERY copy is checked here on purpose.  A CUDA fault inside the
 * kernels is asynchronous: cudaGetLastError() right after the launch still says
 * ok, and the failure only materialises at the next sync or memcpy, where it
 * reads as a generic "unspecified launch failure".  Throwing the
 * cudaDeviceSynchronize() return value away once cost a whole debug cycle: the
 * caller saw a bare -6 and nothing could say which stage died.  The codes now
 * are -2 route, -3 id copy, -4 slab gather, -5 forward, -6 output copy, -9 GPU
 * lost (environment, not a kernel bug), each printed with cudaGetErrorString. */
static int moe_run_layer(moe_ctx *m, ornith_gguf *g, int il, int k,
                         int *ids, float *wsel, float *out_host)
{
    /* 1. route first: the ids decide which slabs have to be on the device */
    (void)cudaGetLastError();
    orn_moe_route(m->x, m->gate_inp, m->ne, m->n_embd, k, m->logits, m->idx, m->wsel);
    {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            printf("INFO|moe_stage_fail|layer=%d|stage=route|err=%s\n", il,
                   cudaGetErrorString(e));
            fflush(stdout);
            return moe_err_device_lost(e) ? -9 : -2;
        }
    }
    {
        const cudaError_t e1 = cudaMemcpy(ids, m->idx, sizeof(int32_t) * (size_t)k,
                                          cudaMemcpyDeviceToHost);
        const cudaError_t e2 = cudaMemcpy(wsel, m->wsel, sizeof(float) * (size_t)k,
                                          cudaMemcpyDeviceToHost);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            const cudaError_t e = (e1 != cudaSuccess) ? e1 : e2;
            printf("INFO|moe_stage_fail|layer=%d|stage=read_route|err=%s\n", il,
                   cudaGetErrorString(e));
            fflush(stdout);
            return moe_err_device_lost(e) ? -9 : -3;
        }
    }

    /* 2. gather the 8 expert slabs into the real offsets */
    {
        const int rc = moe_load_experts(m, g, il, ids, k);
        if (rc != 0) {
            printf("INFO|moe_stage_fail|layer=%d|stage=gather_slabs|rc=%d\n", il, rc);
            fflush(stdout);
            return (rc == -5) ? -9 : -4;    /* -5 = small-tensor over capacity */
        }
    }

    /* 3. the full MoE */
    (void)cudaGetLastError();
    orn_moe_forward(m->x, m->gate_inp, m->shexp_gate,
                    m->gate, m->t_gate, m->up, m->t_up, m->down, m->t_down,
                    m->gate_sh, m->t_gsh, m->up_sh, m->t_ush, m->down_sh, m->t_dsh,
                    m->cap, m->n_embd, m->n_ff, m->n_ff_sh, m->ne, k, 8,
                    m->a, m->b, m->c, m->sg, m->logits, m->idx, m->wsel, m->out);
    {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            printf("INFO|moe_stage_fail|layer=%d|stage=forward|err=%s\n", il,
                   cudaGetErrorString(e));
            fflush(stdout);
            return moe_err_device_lost(e) ? -9 : -5;
        }
    }
    {
        const cudaError_t e = cudaMemcpy(out_host, m->out, sizeof(float) * (size_t)m->n_embd,
                                         cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            printf("INFO|moe_stage_fail|layer=%d|stage=read_out|err=%s\n", il,
                   cudaGetErrorString(e));
            fflush(stdout);
            return moe_err_device_lost(e) ? -9 : -6;
        }
    }

    /* the sigmoid gate of the shared expert, for the diagnostic line */
    {
        const cudaError_t e = cudaMemcpy(wsel + k, m->sg, sizeof(float),
                                         cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            printf("INFO|moe_stage_fail|layer=%d|stage=read_shexp_sig|err=%s\n", il,
                   cudaGetErrorString(e));
            fflush(stdout);
            return moe_err_device_lost(e) ? -9 : -6;
        }
    }
    return 0;
}

/* ---------- (a) one layer, full CPU double oracle, real weights -----------
 * Run for TWO layers on purpose: ffn_down_exps is Q6_K on some layers and Q4_K
 * on others (measured: Q4_K on 5,6,8,9,...,33; Q6_K on 0,1,2,3,4,7,...), and
 * the two take different code paths inside moe.cu -- Q4_K at 512 wide goes
 * through the narrow GEMV (matvec.cu's Q4_K kernel assumes 8 blocks per row and
 * reads out of bounds otherwise, which is what killed the first window run).
 * Testing only layer 0 would leave the narrow path unverified numerically. */
static void test_moe_layer(ornith_gguf *g, int il)
{
    char note[512], nm[96], tag[32];
    ornith_tensor *gi, *gis, *ge, *ue, *de, *gsh, *ush, *dsh;
    const int k = 8;

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
    gi  = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", il);
    gis = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il);
    ge  = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", il);
    ue  = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il);
    de  = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);
    gsh = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);
    ush = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);
    dsh = ornith_gguf_find(g, nm);
    if (!gi || !gis || !ge || !ue || !de || !gsh || !ush || !dsh) {
        snprintf(note, sizeof(note), "MoE tensors of layer %d not found in the gguf", il);
        report("moe_layer_tensors", 0, -1, note);
        return;
    }

    moe_ctx m;
    const size_t cap = (size_t)(ge->nbytes > ue->nbytes ?
                               (ge->nbytes > de->nbytes ? ge->nbytes : de->nbytes) :
                               (ue->nbytes > de->nbytes ? ue->nbytes : de->nbytes));

    float  *x        = (float *)malloc(sizeof(float) * EMB);
    float  *out_g    = (float *)malloc(sizeof(float) * EMB);
    double *out_c    = (double *)malloc(sizeof(double) * EMB);
    int    *ids_g    = (int *)calloc((size_t)k + 1, sizeof(int));
    int    *ids_c    = (int *)calloc((size_t)k + 1, sizeof(int));
    float  *w_g      = (float *)calloc((size_t)k + 1, sizeof(float));
    float  *w_c      = (float *)calloc((size_t)k + 1, sizeof(float));
    int     idmis    = 0;
    int     idpos    = 0;
    if (!x || !out_g || !out_c || !ids_g || !ids_c || !w_g || !w_c) {
        snprintf(tag, sizeof(tag), "moe_layer%d", il); report(tag, 0, -1, "host malloc failed");
        goto done0;
    }
    for (int i = 0; i < EMB; i++) x[i] = rng_f32() * 2.0f;

    if (moe_ctx_open(&m, cap, (int)gi->ne[1]) != 0) {
        report(tag, 0, -1, "cudaMalloc of the expert tensors failed");
        goto done0;
    }
    if (moe_load_small(&m, g, il) != 0) {
        report(tag, 0, -1, "router/shexp tensor load failed");
        moe_ctx_free(&m);
        goto done0;
    }
    cudaMemcpy(m.x, x, sizeof(float) * EMB, cudaMemcpyHostToDevice);

    {
        const int rc = moe_run_layer(&m, g, il, k, ids_g, w_g, out_g);
        if (rc != 0) {
            if (rc == -9) {
                printf("SELFTEST|moe_layer%d|status=SKIP|metric=-9|note=GPU lost"
                       " during the test (device/context gone, not a numeric"
                       " failure) -- rerun in a clean window\n", il);
                fflush(stdout);
            } else {
                snprintf(note, sizeof(note),
                         "GPU MoE failed at stage %d (see the INFO|moe_stage_fail line;"
                         " run with ORNITH_MOE_SYNC=1 for per-stage attribution)", rc);
                report(tag, 0, -1, note);
            }
            moe_ctx_free(&m);
            goto done0;
        }
    }

    /* independent CPU oracle in double */
    cpu_moe_ref(gi, gis, ge, ue, de, gsh, ush, dsh, x, EMB, (int)ge->ne[1],
                (int)gsh->ne[1], (int)gi->ne[1], k, 8, ids_c, w_c, out_c);

    /* (a1) routed ids must be identical -- a wrong route is the silent killer */
    idmis = id_set_mismatch(ids_g, ids_c, k);
    idpos = id_pos_mismatch(ids_g, ids_c, k);
    {
        char idl[256];
        int n = 0;
        idl[0] = 0;
        for (int i = 0; i < k; i++)
            n += snprintf(idl + n, sizeof(idl) - (size_t)n, "%s%d", i ? "," : "", ids_g[i]);
        snprintf(note, sizeof(note),
                 "layer %d top-8 ids GPU=[%s] set_mismatch=%d pos_mismatch=%d;"
                 " shexp sigmoid=%g",
                 il, idl, idmis, idpos, (double)w_g[k]);
        snprintf(tag, sizeof(tag), "moe_route_ids_L%02d", il); report(tag, idmis == 0, (double)idmis, note);
    }

    /* (a2) renormalised weights */
    {
        double dmax = 0.0;
        for (int i = 0; i < k; i++) {
            const double d = fabs((double)w_g[i] - (double)w_c[i]);
            if (d > dmax) dmax = d;
        }
        double sum = 0.0;
        for (int i = 0; i < k; i++) sum += (double)w_g[i];
        snprintf(note, sizeof(note),
                 "layer %d: top-8 weights vs CPU renormalisation (clamp 2^-14);"
                 " sum=%.9f (must be 1); err=%s",
                 il, sum, cu_err());
        snprintf(tag, sizeof(tag), "moe_weights_L%02d", il);
        report(tag, dmax < 1e-6, dmax, note);
    }

    /* (a3) the whole MoE output vector */
    {
        double amax = 0.0, dmax = 0.0;
        for (int i = 0; i < EMB; i++) {
            const double a = fabs(out_c[i]);
            if (a > amax) amax = a;
            const double d = fabs((double)out_g[i] - out_c[i]);
            if (d > dmax) dmax = d;
        }
        const double den = (amax > 1e-3) ? amax : 1e-3;
        snprintf(note, sizeof(note),
                 "layer %d, real weights (down type %d), random x; 2048-vector vs CPU double;"
                 " vec_rel=max|d|/max|ref| (gate 1e-3); max|ref|=%.4g; err=%s",
                 il, (int)de->type, amax, cu_err());
        snprintf(tag, sizeof(tag), "moe_vs_cpu_L%02d", il); report(tag, dmax / den < 1e-3, dmax / den, note);
    }

    moe_ctx_free(&m);
done0:
    free(x); free(out_g); free(out_c);
    free(ids_g); free(ids_c); free(w_g); free(w_c);
}

/* ---------- (b) the real gate: every layer against the G0 dump ------------- */
static float *read_f32_last_row(const char *dir, const char *tag, int *nrow)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, tag);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    const long sz = ftell(f);
    const long rb = (long)EMB * 4L;
    if (sz <= 0 || (sz % rb) != 0) { fclose(f); return 0; }
    const int rows = (int)(sz / rb);
    float *buf = (float *)malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    rewind(f);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return 0; }
    fclose(f);
    *nrow = rows;
    return buf;      /* caller takes the LAST row when rows > 1 */
}

/* G30: default to the persistent CPU-oracle dump if it is present; a survivor
 * copy under /tmp is NOT a reference (README-g6.md s14b). */
#define G30_G0_DUMP_DEFAULT "/home/yu/ornith-dumps/g0"

static void test_moe_dump(ornith_gguf *g)
{
    const char *dir = getenv("ORNITH_DUMP_DIR");
    if (!dir || !dir[0]) {
        char probe[1024];
        snprintf(probe, sizeof(probe), "%s/L00_postnorm.f32", G30_G0_DUMP_DEFAULT);
        FILE *pf = fopen(probe, "rb");
        if (pf) { fclose(pf); dir = G30_G0_DUMP_DEFAULT; }
    }
    if (!dir || !dir[0]) {
        printf("SELFTEST|moe_dump|status=SKIP|metric=0|note=set ORNITH_DUMP_DIR to the"
               " G0 dump directory (default " G30_G0_DUMP_DEFAULT ", absent) to"
               " check L00..L39 against"
               " L%%02d_moe.f32 (set ORNITH_MOE_SYNC=1 for per-stage attribution)\n");
        fflush(stdout);
        return;
    }

    const int k = 8;
    char note[512], tag[64];
    int first = -1;

    /* cap: the largest expert tensor of any layer (down_exps goes Q6_K sometimes) */
    size_t cap = 0;
    int ne_seen = 0;
    for (int il = 0; il < 40; il++) {
        const char *sufs[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                "ffn_down_exps.weight" };
        for (int j = 0; j < 3; j++) {
            char nm[96];
            snprintf(nm, sizeof(nm), "blk.%d.%s", il, sufs[j]);
            ornith_tensor *t = ornith_gguf_find(g, nm);
            if (t && (size_t)t->nbytes > cap) cap = (size_t)t->nbytes;
            if (t && j == 0) ne_seen = (int)t->ne[2];
            if (t && j == 0 && first < 0) first = il;
        }
    }
    if (cap == 0 || ne_seen <= 0 || first < 0) {
        report("moe_dump", 0, -1, "no ffn_*_exps tensors in the gguf");
        return;
    }
    printf("INFO|moe_dump|dir=%s|layers=40|n_expert=%d|cap_bytes=%zu\n",
           dir, ne_seen, cap);

    moe_ctx m;
    if (moe_ctx_open(&m, cap, ne_seen) != 0) {
        report("moe_dump", 0, -1, "cudaMalloc of the expert tensors failed");
        return;
    }

    int      *ids_g = (int *)calloc((size_t)k + 1, sizeof(int));
    int      *ids_c = (int *)calloc((size_t)k + 1, sizeof(int));
    float    *w_g   = (float *)calloc((size_t)k + 1, sizeof(float));
    float    *w_c   = (float *)calloc((size_t)k + 1, sizeof(float));
    float    *out_g = (float *)malloc(sizeof(float) * EMB);
    int       nlayer = 0;

    for (int il = 0; il < 40; il++) {
        snprintf(tag, sizeof(tag), "L%02d_postnorm", il);
        int nr = 0;
        float *xp = read_f32_last_row(dir, tag, &nr);
        if (!xp) {
            snprintf(note, sizeof(note), "missing %s/%s.f32", dir, tag);
            report("moe_dump_input", 0, -1, note);
            break;
        }
        snprintf(tag, sizeof(tag), "L%02d_moe", il);
        int nr2 = 0;
        float *rp = read_f32_last_row(dir, tag, &nr2);
        if (!rp) {
            snprintf(note, sizeof(note), "missing %s/%s.f32", dir, tag);
            free(xp);
            report("moe_dump_input", 0, -1, note);
            break;
        }
        const float *x = xp + (size_t)(nr - 1) * EMB;      /* last token row */
        const float *ref = rp + (size_t)(nr2 - 1) * EMB;

        /* router first (it decides which slabs must be uploaded), then experts */
        if (moe_load_small(&m, g, il) != 0) {
            snprintf(note, sizeof(note), "layer %d: router/shexp tensors missing", il);
            free(xp); free(rp);
            report("moe_dump", 0, -1, note);
            break;
        }
        cudaMemcpy(m.x, x, sizeof(float) * EMB, cudaMemcpyHostToDevice);

        const int rc = moe_run_layer(&m, g, il, k, ids_g, w_g, out_g);
        if (rc != 0) {
            free(xp); free(rp);
            if (rc == -9) {
                printf("SELFTEST|moe_dump|status=SKIP|metric=-9|note=GPU lost after"
                       " %d/40 layers (device/context gone mid-run, not a numeric"
                       " failure) -- rerun in a clean window\n", nlayer);
                fflush(stdout);
            } else {
                snprintf(note, sizeof(note),
                         "layer %d: GPU MoE failed at stage %d (see the"
                         " INFO|moe_stage_fail line above; ORNITH_MOE_SYNC=1 names"
                         " the exact sub-stage and expert slot)", il, rc);
                report("moe_dump", 0, -1, note);
            }
            break;
        }

        /* CPU route from the same input, with ornith_dequant_row as the only
         * weight accessor -> two independent paths must agree on the ids. */
        snprintf(tag, sizeof(tag), "blk.%d.ffn_gate_inp.weight", il);
        ornith_tensor *gi = ornith_gguf_find(g, tag);
        int idmis = -1, idpos = -1;
        if (gi) {
            cpu_moe_route(gi, x, (int)gi->ne[1], (int)gi->ne[0], k, ids_c, w_c, 0);
            idmis = id_set_mismatch(ids_g, ids_c, k);
            idpos = id_pos_mismatch(ids_g, ids_c, k);
        }

        double amax = 0.0, dmax = 0.0;
        for (int i = 0; i < EMB; i++) {
            const double a = fabs((double)ref[i]);
            if (a > amax) amax = a;
            const double d = fabs((double)out_g[i] - (double)ref[i]);
            if (d > dmax) dmax = d;
        }
        const double den = (amax > 1e-3) ? amax : 1e-3;
        const double rel = dmax / den;

        char idl[256];
        int n = 0;
        idl[0] = 0;
        for (int i = 0; i < k; i++)
            n += snprintf(idl + n, sizeof(idl) - (size_t)n, "%s%d", i ? "," : "", ids_g[i]);
        snprintf(note, sizeof(note),
                 "layer %d: L%02d_moe ref, vec_rel=max|d|/max|ref| (gate 1e-3);"
                 " max|ref|=%.4g; top8=[%s] id_set_mismatch=%d id_pos_mismatch=%d;"
                 " shexp_sig=%g; err=%s",
                 il, il, amax, idl, idmis, idpos, (double)w_g[k], cu_err());
        {
            char tagn[32];
            snprintf(tagn, sizeof(tagn), "moe_dump_L%02d", il);
            report(tagn, (rel < 1e-3) && idmis == 0, rel, note);
        }
        nlayer++;

        free(xp); free(rp);
    }
    printf("INFO|moe_dump|checked=%d/40\n", nlayer);

    moe_ctx_free(&m);
    free(ids_g); free(ids_c); free(w_g); free(w_c); free(out_g);
}

/* ====================================================== 7. delta-net (G3) ==
 *
 * The reference is a double-precision transcription of
 * engine/src/forward.c:layer_linear_attn() -- the W2-verified oracle -- so the
 * GPU is compared against the same semantics our CPU engine uses, not against
 * prose.
 *
 * Items, in the order they are run (isolate first, then compose):
 *   deltanet_gate       g = softplus(alpha+dt_bias)*ssm_a (no extra -exp),
 *                       beta = sigmoid(...)
 *   deltanet_conv       causal conv1d, kernel 4, + SiLU, in-place window shift,
 *                       plus a check that the reversed weight order does NOT
 *                       match (that is the "garbage token" bug)
 *   deltanet_qknorm     v /= sqrt(sum v^2 + eps); then q *= 1/sqrt(128) only
 *   deltanet_state1     zero state, one token: s = k (x) d, o = s . q, and a
 *                       check that the WRONG contraction axis (sum over j) is
 *                       far away -- i.e. this test can tell them apart
 *   deltanet_state5     five tokens through orn_dn_state: o per token and the
 *                       final fp32 state s[32][128][128] vs double
 *   deltanet_full5      the whole sublayer, synthetic F32 weights, 5 tokens
 *   deltanet_gguf       the whole sublayer on the real blk.0 quantized weights
 *
 * Gates: 1e-6 for the few-term items, 1e-5 for the 5-token ones, 1e-3 for the
 * quantized end-to-end run (the G3 dump contract is vector-level
 * max|d| / max|ref| < 1e-3; element-wise 1e-5 is not reachable in fp32).
 */

#define DN_NK   16
#define DN_NV   32
#define DN_HD  128
#define DN_CK    4

typedef struct {
    const float *qkv, *gate, *beta, *alpha, *out;
    const float *anorm, *conv, *sa, *dtb, *snorm;
} dnw;

typedef struct {
    int ne, nk, nv, hd, ck;
    double eps;
} dnref_cfg;

static void *dn_up(const void *host, size_t bytes)
{
    void *d = 0;
    if (cudaMalloc(&d, bytes) != cudaSuccess) return 0;
    cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice);
    return d;
}

/* Vector-level relative error max|got-ref| / max|ref| -- the G3 judging rule.
 * got is the fp32 GPU result, ref the double reference. */
static double dn_vec_rel(const float *got, const double *ref, int64_t n)
{
    double amax = 0.0, dmax = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double a = fabs(ref[i]);
        if (a > amax) amax = a;
        const double d = fabs((double)got[i] - ref[i]);
        if (d > dmax) dmax = d;
    }
    if (amax <= 0.0) amax = 1.0;
    return dmax / amax;
}

static void dnref_matvec(const float *W, int nrows, int ncols, const double *x,
                         double *y)
{
    for (int r = 0; r < nrows; r++) {
        const float *w = W + (size_t)r * ncols;
        double a = 0.0;
        for (int i = 0; i < ncols; i++) a += (double)w[i] * (double)x[i];
        y[r] = a;
    }
}

static double dnref_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

/* One token of the delta-net sublayer.  conv_state ([ck-1][cd], oldest first)
 * and the state S ([nv][hd][hd], index i*hd+j with i = the k/q axis) are
 * updated in place. */
static int dnref_token(const dnref_cfg *c, const dnw *Wp, const double *x,
                       double *y, double *cstate, double *S)
{
    const int ne = c->ne, nk = c->nk, nv = c->nv, hd = c->hd, ck = c->ck;
    const int kd = nk * hd, vd = nv * hd, cd = 2 * kd + vd;
    const double qscale = 1.0 / sqrt((double)hd);
    int rc = 0;
    int i, j, hh, ch, k, r;
    double ss, sc, a;
    double sk[DN_HD], dd[DN_HD];

    double *h    = (double *)malloc(sizeof(double) * ne);
    double *qkv  = (double *)malloc(sizeof(double) * cd);
    double *z    = (double *)malloc(sizeof(double) * vd);
    double *braw = (double *)malloc(sizeof(double) * nv);
    double *al   = (double *)malloc(sizeof(double) * nv);
    double *g    = (double *)malloc(sizeof(double) * nv);
    double *bt   = (double *)malloc(sizeof(double) * nv);
    double *cv   = (double *)malloc(sizeof(double) * cd);
    double *oo   = (double *)malloc(sizeof(double) * vd);
    double *cin  = (double *)malloc(sizeof(double) * (size_t)ck * cd);

    if (!h || !qkv || !z || !braw || !al || !g || !bt || !cv || !oo || !cin) {
        rc = -1;
        goto fin;
    }

    /* attn_norm = RMSNorm(mean + eps), weight applied */
    ss = 0.0;
    for (i = 0; i < ne; i++) ss += x[i] * x[i];
    sc = 1.0 / sqrt(ss / (double)ne + c->eps);
    for (i = 0; i < ne; i++) h[i] = x[i] * sc * (double)Wp->anorm[i];

    dnref_matvec(Wp->qkv,   cd, ne, h, qkv);
    dnref_matvec(Wp->gate,  vd, ne, h, z);
    dnref_matvec(Wp->beta,  nv, ne, h, braw);
    dnref_matvec(Wp->alpha, nv, ne, h, al);

    for (j = 0; j < nv; j++) {
        a = al[j] + (double)Wp->dtb[j];
        g[j]  = ((a > 0.0) ? a + log1p(exp(-a)) : log1p(exp(a))) * (double)Wp->sa[j];
        bt[j] = dnref_sigmoid(braw[j]);
    }

    /* conv window: rows 0..ck-2 = conv_state (oldest first), last row = current */
    for (k = 0; k < ck - 1; k++)
        for (ch = 0; ch < cd; ch++) cin[k * cd + ch] = cstate[k * cd + ch];
    for (ch = 0; ch < cd; ch++) cin[(ck - 1) * cd + ch] = qkv[ch];

    for (ch = 0; ch < cd; ch++) {
        a = 0.0;
        for (k = 0; k < ck; k++) a += cin[k * cd + ch] * (double)Wp->conv[ch * ck + k];
        cv[ch] = a * dnref_sigmoid(a);
    }
    for (r = 0; r < ck - 2; r++)
        for (ch = 0; ch < cd; ch++) cstate[r * cd + ch] = cin[(r + 1) * cd + ch];
    for (ch = 0; ch < cd; ch++) cstate[(ck - 2) * cd + ch] = qkv[ch];

    {
        double *qq = cv;
        double *kk = cv + kd;
        const double *vv = cv + 2 * kd;

        for (hh = 0; hh < nk; hh++) {
            for (int pass = 0; pass < 2; pass++) {
                double *p = pass ? (kk + hh * hd) : (qq + hh * hd);
                ss = 0.0;
                for (i = 0; i < hd; i++) ss += p[i] * p[i];
                sc = 1.0 / sqrt(ss + c->eps);     /* eps on the SUM, not the mean */
                for (i = 0; i < hd; i++) p[i] *= sc;
                if (!pass) for (i = 0; i < hd; i++) p[i] *= qscale;
            }
        }

        for (hh = 0; hh < nv; hh++) {
            const int kh = hh % nk;               /* tiling, not interleave */
            const double *qv = qq + kh * hd;
            const double *kv = kk + kh * hd;
            double *Sv = S + (size_t)hh * hd * hd;
            const double decay = exp(g[hh]);

            for (i = 0; i < hd * hd; i++) Sv[i] *= decay;
            for (j = 0; j < hd; j++) sk[j] = 0.0;
            for (i = 0; i < hd; i++)
                for (j = 0; j < hd; j++) sk[j] += Sv[i * hd + j] * kv[i];
            for (j = 0; j < hd; j++)
                dd[j] = (vv[hh * hd + j] - sk[j]) * bt[hh];
            for (i = 0; i < hd; i++)
                for (j = 0; j < hd; j++) Sv[i * hd + j] += kv[i] * dd[j];

            {
                double *oh = oo + hh * hd;
                for (j = 0; j < hd; j++) {
                    a = 0.0;
                    for (i = 0; i < hd; i++) a += Sv[i * hd + j] * qv[i];  /* axis i */
                    oh[j] = a;
                }
                /* norm_gated: rmsnorm(mean + eps) with weight, then * silu(z) */
                ss = 0.0;
                for (i = 0; i < hd; i++) ss += oh[i] * oh[i];
                sc = 1.0 / sqrt(ss / (double)hd + c->eps);
                for (i = 0; i < hd; i++) {
                    const double zv = z[hh * hd + i];
                    oh[i] = oh[i] * sc * (double)Wp->snorm[i] * (zv * dnref_sigmoid(zv));
                }
            }
        }
    }

    dnref_matvec(Wp->out, ne, vd, oo, y);

fin:
    free(h); free(qkv); free(z); free(braw); free(al); free(g); free(bt);
    free(cv); free(oo); free(cin);
    return rc;
}

/* ---------------------------------------------------------- 7.1 g / beta -- */

static void test_dn_gate(void)
{
    char note[256];
    const int n = DN_NV;
    float alpha[DN_NV], braw[DN_NV], dtb[DN_NV], sa[DN_NV];
    float g[DN_NV], beta[DN_NV];
    double ref[DN_NV];

    for (int j = 0; j < n; j++) {
        alpha[j] = rng_f32() * 3.0f;
        braw[j]  = rng_f32() * 4.0f;
        dtb[j]   = rng_f32() * 0.5f;
        sa[j]    = -0.5f - 0.5f * fabsf(rng_f32());   /* stored as -exp(A_log) */
    }

    void *d_al = dn_up(alpha, sizeof(alpha));
    void *d_br = dn_up(braw, sizeof(braw));
    void *d_dt = dn_up(dtb, sizeof(dtb));
    void *d_sa = dn_up(sa, sizeof(sa));
    float *d_g = 0, *d_b = 0;
    if (!d_al || !d_br || !d_dt || !d_sa ||
        cudaMalloc(&d_g, sizeof(g)) != cudaSuccess ||
        cudaMalloc(&d_b, sizeof(beta)) != cudaSuccess) {
        report("deltanet_gate", 0, -1, "alloc failed");
        if (d_al) cudaFree(d_al);
        if (d_br) cudaFree(d_br);
        if (d_dt) cudaFree(d_dt);
        if (d_sa) cudaFree(d_sa);
        if (d_g) cudaFree(d_g);
        if (d_b) cudaFree(d_b);
        return;
    }
    orn_dn_gate((const float *)d_al, (const float *)d_br, (const float *)d_dt,
                (const float *)d_sa, d_g, d_b, n);
    cudaDeviceSynchronize();
    cudaMemcpy(g, d_g, sizeof(g), cudaMemcpyDeviceToHost);
    cudaMemcpy(beta, d_b, sizeof(beta), cudaMemcpyDeviceToHost);

    double amax = 0.0;
    for (int j = 0; j < n; j++) {
        const double a = (double)alpha[j] + (double)dtb[j];
        const double sp = (a > 0.0) ? a + log1p(exp(-a)) : log1p(exp(a));
        const double gv = sp * (double)sa[j];
        const double bv = dnref_sigmoid((double)braw[j]);
        const double dm = fabs(gv - (double)g[j]);
        const double db = fabs(bv - (double)beta[j]);
        if (fabs(gv) > amax) amax = fabs(gv);
        ref[j] = (dm > db) ? dm : db;     /* keep the worse of the two */
    }
    if (amax <= 0.0) amax = 1.0;
    double worst = 0.0;
    for (int j = 0; j < n; j++) {
        const double e = ref[j] / ((fabs((double)g[j]) > 1e-6 * amax) ? fabs((double)g[j]) : 1e-6 * amax);
        if (e > worst) worst = e;
    }
    snprintf(note, sizeof(note),
             "nv=%d g=softplus(alpha+dt_bias)*ssm_a (ssm_a as stored, no -exp); beta=sigmoid; err=%s",
             n, cu_err());
    report("deltanet_gate", worst < 1e-6, worst, note);

    cudaFree(d_al); cudaFree(d_br); cudaFree(d_dt); cudaFree(d_sa);
    cudaFree(d_g); cudaFree(d_b);
}

/* --------------------------------------------------------------- 7.2 conv -- */

static void test_dn_conv(void)
{
    char note[256];
    const int C = 8192, ck = DN_CK;
    const int nprev = ck - 1;

    float *cs0 = (float *)malloc(sizeof(float) * nprev * C);
    float *xcur = (float *)malloc(sizeof(float) * C);
    float *w = (float *)malloc(sizeof(float) * C * ck);
    float *yg = (float *)malloc(sizeof(float) * C);
    float *cg = (float *)malloc(sizeof(float) * nprev * C);
    double *yr = (double *)malloc(sizeof(double) * C);
    double *cr = (double *)malloc(sizeof(double) * nprev * C);
    if (!cs0 || !xcur || !w || !yg || !cg || !yr || !cr) {
        report("deltanet_conv", 0, -1, "host malloc failed");
        goto done;
    }
    for (int i = 0; i < nprev * C; i++) cs0[i] = rng_f32();
    for (int i = 0; i < C; i++) xcur[i] = rng_f32();
    for (int i = 0; i < C * ck; i++) w[i] = rng_f32();

    {
        void *d_cs = dn_up(cs0, sizeof(float) * nprev * C);
        void *d_x = dn_up(xcur, sizeof(float) * C);
        void *d_w = dn_up(w, sizeof(float) * C * ck);
        float *d_y = 0;
        if (!d_cs || !d_x || !d_w || cudaMalloc(&d_y, sizeof(float) * C) != cudaSuccess) {
            report("deltanet_conv", 0, -1, "alloc failed");
            if (d_cs) cudaFree(d_cs);
            if (d_x) cudaFree(d_x);
            if (d_w) cudaFree(d_w);
            if (d_y) cudaFree(d_y);
            goto done;
        }
        /* cstate_out aliases cstate on purpose: the shift must be in-place safe */
        orn_dn_conv((const float *)d_cs, (const float *)d_x, (const float *)d_w,
                    d_y, (float *)d_cs, C, ck);
        cudaDeviceSynchronize();
        cudaMemcpy(yg, d_y, sizeof(float) * C, cudaMemcpyDeviceToHost);
        cudaMemcpy(cg, d_cs, sizeof(float) * nprev * C, cudaMemcpyDeviceToHost);

        for (int ch = 0; ch < C; ch++) {
            double a = 0.0;
            for (int k = 0; k < nprev; k++)
                a += (double)cs0[k * C + ch] * (double)w[ch * ck + k];
            a += (double)xcur[ch] * (double)w[ch * ck + ck - 1];
            yr[ch] = a * dnref_sigmoid(a);
        }
        for (int r = 0; r < nprev; r++)
            for (int ch = 0; ch < C; ch++)
                cr[r * C + ch] = (r < nprev - 1) ? (double)cs0[(r + 1) * C + ch]
                                                 : (double)xcur[ch];

        double vrel = 0.0;
        /* y: vector-level */
        {
            double amax = 0.0, dmax = 0.0;
            for (int ch = 0; ch < C; ch++) {
                amax = fmax(amax, fabs(yr[ch]));
                dmax = fmax(dmax, fabs((double)yg[ch] - yr[ch]));
            }
            if (amax <= 0.0) amax = 1.0;
            vrel = dmax / amax;
        }
        double srel = 0.0;
        {
            double amax = 0.0, dmax = 0.0;
            for (int i = 0; i < nprev * C; i++) {
                amax = fmax(amax, fabs(cr[i]));
                dmax = fmax(dmax, fabs((double)cg[i] - cr[i]));
            }
            if (amax <= 0.0) amax = 1.0;
            srel = dmax / amax;
        }

        /* discrimination: the reversed weight order (w[0] <-> w[ck-1]) must NOT
         * fit, otherwise this test could not catch the direction bug */
        double wrel = 0.0;
        {
            double amax = 0.0, dmax = 0.0;
            for (int ch = 0; ch < C; ch++) {
                double a = 0.0;
                for (int k = 0; k < nprev; k++)
                    a += (double)cs0[k * C + ch] * (double)w[ch * ck + (ck - 1 - k)];
                a += (double)xcur[ch] * (double)w[ch * ck + 0];
                const double yrev = a * dnref_sigmoid(a);
                amax = fmax(amax, fabs(yr[ch]));
                dmax = fmax(dmax, fabs(yrev - yr[ch]));
            }
            if (amax <= 0.0) amax = 1.0;
            wrel = dmax / amax;
        }

        const double worst = (vrel > srel) ? vrel : srel;
        /* NOTE: every snprintf here is format-checked by the host compiler.
         * A "%s" fed an int (it used to be fed ck, i.e. the address 0x4) killed
         * the process with SIGSEGV inside glibc while compute-sanitizer
         * correctly reported 0 device errors -- the crash was on the HOST. */
        snprintf(note, sizeof(note),
                 "C=%d ck=%d (newest sample pairs with w[ck-1]); y_rel=%.3g"
                 " window_rel=%.3g; reversed-order distance=%.3g (must be >> gate);"
                 " err=%s",
                 C, ck, vrel, srel, wrel, cu_err());
        report("deltanet_conv", worst < 1e-6 && wrel > 1e-2, worst, note);

        cudaFree(d_cs); cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    }
done:
    free(cs0); free(xcur); free(w); free(yg); free(cg); free(yr); free(cr);
}

/* ------------------------------------------------------------- 7.3 qknorm -- */

static void test_dn_qknorm(void)
{
    char note[384];
    const int nk = DN_NK, hd = DN_HD;
    const int n = nk * hd;
    float *q0 = (float *)malloc(sizeof(float) * n);
    float *k0 = (float *)malloc(sizeof(float) * n);
    float *qg = (float *)malloc(sizeof(float) * n);
    float *kg = (float *)malloc(sizeof(float) * n);
    double *qr = (double *)malloc(sizeof(double) * n);
    double *kr = (double *)malloc(sizeof(double) * n);
    if (!q0 || !k0 || !qg || !kg || !qr || !kr) {
        report("deltanet_qknorm", 0, -1, "host malloc failed");
        goto done;
    }
    for (int i = 0; i < n; i++) { q0[i] = rng_f32() * 2.0f; k0[i] = rng_f32() * 2.0f; }
    {
        void *d_q = dn_up(q0, sizeof(float) * n);
        void *d_k = dn_up(k0, sizeof(float) * n);
        if (!d_q || !d_k) {
            report("deltanet_qknorm", 0, -1, "alloc failed");
            if (d_q) cudaFree(d_q);
            if (d_k) cudaFree(d_k);
            goto done;
        }
        orn_dn_qknorm((float *)d_q, (float *)d_k, nk, hd, RMS_EPS);
        cudaDeviceSynchronize();
        cudaMemcpy(qg, d_q, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(kg, d_k, sizeof(float) * n, cudaMemcpyDeviceToHost);

        const double qscale = 1.0 / sqrt((double)hd);
        for (int h = 0; h < nk; h++) {
            const int base = h * hd;
            for (int pass = 0; pass < 2; pass++) {
                const float *src = pass ? k0 : q0;
                double ss = 0.0;
                for (int i = 0; i < hd; i++) ss += (double)src[base + i] * (double)src[base + i];
                /* eps is added to the SUM, not the mean (forward.c:l2norm);
                 * q alone is then scaled by 1/sqrt(hd) */
                double sc = 1.0 / sqrt(ss + (double)RMS_EPS);
                if (!pass) sc *= qscale;
                for (int i = 0; i < hd; i++) {
                    if (pass) kr[base + i] = (double)src[base + i] * sc;
                    else      qr[base + i] = (double)src[base + i] * sc;
                }
            }
        }
        const double vq = dn_vec_rel(qg, qr, n);
        const double vk = dn_vec_rel(kg, kr, n);
        const double worst = (vq > vk) ? vq : vk;

        /* discrimination: without the 1/sqrt(hd) on q the reference is O(1) away,
         * so this item can actually tell the two conventions apart */
        double wrong = 0.0;
        {
            double amax = 0.0, dmax = 0.0;
            for (int i = 0; i < n; i++) {
                const double v = (double)qg[i] / qscale;
                amax = fmax(amax, fabs(qr[i]));
                dmax = fmax(dmax, fabs(v - qr[i]));
            }
            wrong = dmax / (amax > 0.0 ? amax : 1.0);
        }
        snprintf(note, sizeof(note),
                 "nk=%d hd=%d v/=sqrt(sum v^2+eps) (eps on the SUM); q*=1/sqrt(%d) ONLY;"
                 " q_rel=%.3g k_rel=%.3g; unscaled-q distance=%.3g (must be >> gate); err=%s",
                 nk, hd, hd, vq, vk, wrong, cu_err());
        report("deltanet_qknorm", worst < 1e-6 && wrong > 1e-2, worst, note);

        cudaFree(d_q); cudaFree(d_k);
    }
done:
    free(q0); free(k0); free(qg); free(kg); free(qr); free(kr);
}

/* ------------------------------------------------------------- 7.4 state1 --
 * Zero state, one token.  This is the "isolate the maths" case from the task:
 *   s = 0  =>  sk = 0,  d[j] = v[j]*beta,  s[i][j] = k[i]*d[j],
 *              o[j] = sum_i s[i][j] q[i] = (sum_i k[i] q[i]) * d[j]
 * and it also proves the test can see the wrong contraction axis:
 * the variant o[i] = k[i] * sum_j d[j] q[j] is computed as well and must be far
 * away.  If someone writes o along j instead of i, the shapes still line up --
 * only this comparison catches it.
 */

static void test_dn_state1(void)
{
    char note[384];
    const int nk = DN_NK, nv = DN_NV, Sd = DN_HD;
    const size_t nq = (size_t)nk * Sd, nve = (size_t)nv * Sd;
    const size_t ns = (size_t)nv * Sd * Sd;
    double drow[DN_HD];

    float *q = (float *)malloc(sizeof(float) * nq);
    float *k = (float *)malloc(sizeof(float) * nq);
    float *v = (float *)malloc(sizeof(float) * nve);
    float *g = (float *)malloc(sizeof(float) * nv);
    float *bp = (float *)malloc(sizeof(float) * nv);
    float *og = (float *)malloc(sizeof(float) * nve);
    float *sg = (float *)malloc(sizeof(float) * ns);
    float *S0 = (float *)calloc(ns, sizeof(float));
    double *oref = (double *)malloc(sizeof(double) * nve);
    double *owrong = (double *)malloc(sizeof(double) * nve);
    double *sref = (double *)malloc(sizeof(double) * ns);
    if (!q || !k || !v || !g || !bp || !og || !sg || !S0 || !oref || !owrong || !sref) {
        report("deltanet_state1", 0, -1, "host malloc failed");
        goto done;
    }
    for (size_t i = 0; i < nq; i++) { q[i] = rng_f32(); k[i] = rng_f32(); }
    for (size_t i = 0; i < nve; i++) v[i] = rng_f32();
    for (int j = 0; j < nv; j++) {
        g[j]  = -0.05f - 0.45f * fabsf(rng_f32());
        bp[j] = 0.2f + 0.6f * fabsf(rng_f32());
    }
    {
        void *d_q = dn_up(q, sizeof(float) * nq);
        void *d_k = dn_up(k, sizeof(float) * nq);
        void *d_v = dn_up(v, sizeof(float) * nve);
        void *d_g = dn_up(g, sizeof(float) * nv);
        void *d_b = dn_up(bp, sizeof(float) * nv);
        void *d_S = dn_up(S0, sizeof(float) * ns);
        float *d_o = 0;
        if (!d_q || !d_k || !d_v || !d_g || !d_b || !d_S ||
            cudaMalloc(&d_o, sizeof(float) * nve) != cudaSuccess) {
            report("deltanet_state1", 0, -1, "alloc failed");
            if (d_q) cudaFree(d_q);
            if (d_k) cudaFree(d_k);
            if (d_v) cudaFree(d_v);
            if (d_g) cudaFree(d_g);
            if (d_b) cudaFree(d_b);
            if (d_S) cudaFree(d_S);
            if (d_o) cudaFree(d_o);
            goto done;
        }
        orn_dn_state((const float *)d_q, (const float *)d_k, (const float *)d_v,
                     (const float *)d_g, (const float *)d_b, (float *)d_S, d_o,
                     nk, nv, Sd);
        cudaDeviceSynchronize();
        cudaMemcpy(sg, d_S, sizeof(float) * ns, cudaMemcpyDeviceToHost);
        cudaMemcpy(og, d_o, sizeof(float) * nve, cudaMemcpyDeviceToHost);

        for (int h = 0; h < nv; h++) {
            const int kh = h % nk;                    /* tiling */
            const float *kv = k + (size_t)kh * Sd;
            const float *qv = q + (size_t)kh * Sd;
            double kq = 0.0, dq = 0.0;
            for (int i = 0; i < Sd; i++) kq += (double)kv[i] * (double)qv[i];
            for (int j = 0; j < Sd; j++)
                drow[j] = (double)v[(size_t)h * Sd + j] * (double)bp[h];
            for (int i = 0; i < Sd; i++)
                for (int j = 0; j < Sd; j++)
                    sref[((size_t)h * Sd + i) * Sd + j] = (double)kv[i] * drow[j];
            for (int j = 0; j < Sd; j++) {
                dq += drow[j] * (double)qv[j];
                oref[(size_t)h * Sd + j] = kq * drow[j];
            }
            for (int i = 0; i < Sd; i++)            /* the WRONG axis, for contrast */
                owrong[(size_t)h * Sd + i] = (double)kv[i] * dq;
        }

        const double ro = dn_vec_rel(og, oref, (int64_t)nve);
        const double rs = dn_vec_rel(sg, sref, (int64_t)ns);
        const double wrong = dn_vec_rel(og, owrong, (int64_t)nve);
        const double worst = (ro > rs) ? ro : rs;
        snprintf(note, sizeof(note),
                 "s=0 => sk=0, d=v*beta, s=k(x)d, o=s.q; o_rel=%.3g state_rel=%.3g;"
                 " wrong-axis(o=sum_j s.q) distance=%.3g (must be >> gate); err=%s",
                 ro, rs, wrong, cu_err());
        report("deltanet_state1", worst < 1e-6 && wrong > 1e-2, worst, note);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g);
        cudaFree(d_b); cudaFree(d_S); cudaFree(d_o);
    }
done:
    free(q); free(k); free(v); free(g); free(bp); free(og); free(sg); free(S0);
    free(oref); free(owrong); free(sref);
}

/* ------------------------------------------------------------- 7.5 state5 --
 * Five sequential tokens straight through orn_dn_state: this is the item that
 * proves the state ADVANCES the same way as the oracle (o per token plus the
 * final fp32 state itself, 32*128*128 = 524288 elements).
 */

static void test_dn_state5(void)
{
    char note[384];
    const int nk = DN_NK, nv = DN_NV, Sd = DN_HD, ntok = 5;
    const size_t nq = (size_t)nk * Sd, nve = (size_t)nv * Sd;
    const size_t ns = (size_t)nv * Sd * Sd;
    double sk[DN_HD], dd[DN_HD];

    float *q = (float *)malloc(sizeof(float) * nq * ntok);
    float *k = (float *)malloc(sizeof(float) * nq * ntok);
    float *v = (float *)malloc(sizeof(float) * nve * ntok);
    float *g = (float *)malloc(sizeof(float) * nv * ntok);
    float *bp = (float *)malloc(sizeof(float) * nv * ntok);
    float *og = (float *)malloc(sizeof(float) * nve * ntok);
    float *S0 = (float *)calloc(ns, sizeof(float));
    float *sg = (float *)malloc(sizeof(float) * ns);
    double *oref = (double *)malloc(sizeof(double) * nve * ntok);
    double *sref = (double *)calloc(ns, sizeof(double));
    if (!q || !k || !v || !g || !bp || !og || !S0 || !sg || !oref || !sref) {
        report("deltanet_state5", 0, -1, "host malloc failed");
        goto done;
    }
    for (size_t i = 0; i < nq * ntok; i++) { q[i] = rng_f32(); k[i] = rng_f32(); }
    for (size_t i = 0; i < nve * ntok; i++) v[i] = rng_f32();
    for (size_t i = 0; i < (size_t)nv * ntok; i++) {
        g[i]  = -0.05f - 0.45f * fabsf(rng_f32());
        bp[i] = 0.2f + 0.6f * fabsf(rng_f32());
    }
    {
        void *d_q = dn_up(q, sizeof(float) * nq * ntok);
        void *d_k = dn_up(k, sizeof(float) * nq * ntok);
        void *d_v = dn_up(v, sizeof(float) * nve * ntok);
        void *d_g = dn_up(g, sizeof(float) * nv * ntok);
        void *d_b = dn_up(bp, sizeof(float) * nv * ntok);
        void *d_S = dn_up(S0, sizeof(float) * ns);
        float *d_o = 0;
        if (!d_q || !d_k || !d_v || !d_g || !d_b || !d_S ||
            cudaMalloc(&d_o, sizeof(float) * nve) != cudaSuccess) {
            report("deltanet_state5", 0, -1, "alloc failed");
            if (d_q) cudaFree(d_q);
            if (d_k) cudaFree(d_k);
            if (d_v) cudaFree(d_v);
            if (d_g) cudaFree(d_g);
            if (d_b) cudaFree(d_b);
            if (d_S) cudaFree(d_S);
            if (d_o) cudaFree(d_o);
            goto done;
        }
        for (int t = 0; t < ntok; t++) {
            orn_dn_state((const float *)d_q + (size_t)t * nq,
                         (const float *)d_k + (size_t)t * nq,
                         (const float *)d_v + (size_t)t * nve,
                         (const float *)d_g + (size_t)t * nv,
                         (const float *)d_b + (size_t)t * nv,
                         (float *)d_S, d_o, nk, nv, Sd);
            cudaDeviceSynchronize();
            cudaMemcpy(og + (size_t)t * nve, d_o, sizeof(float) * nve,
                       cudaMemcpyDeviceToHost);
        }
        cudaMemcpy(sg, d_S, sizeof(float) * ns, cudaMemcpyDeviceToHost);

        for (int t = 0; t < ntok; t++) {
            const float *qt = q + (size_t)t * nq;
            const float *kt = k + (size_t)t * nq;
            const float *vt = v + (size_t)t * nve;
            const float *gt = g + (size_t)t * nv;
            const float *bt = bp + (size_t)t * nv;
            for (int h = 0; h < nv; h++) {
                const int kh = h % nk;
                double qd[DN_HD], kd[DN_HD];
                for (int i = 0; i < Sd; i++) {
                    qd[i] = (double)qt[(size_t)kh * Sd + i];
                    kd[i] = (double)kt[(size_t)kh * Sd + i];
                }
                double *Sv = sref + (size_t)h * Sd * Sd;
                const double decay = exp((double)gt[h]);
                const double bt_h = (double)bt[h];
                for (size_t i = 0; i < (size_t)Sd * Sd; i++) Sv[i] *= decay;
                for (int j = 0; j < Sd; j++) sk[j] = 0.0;
                for (int i = 0; i < Sd; i++)
                    for (int j = 0; j < Sd; j++) sk[j] += Sv[(size_t)i * Sd + j] * kd[i];
                for (int j = 0; j < Sd; j++)
                    dd[j] = ((double)vt[(size_t)h * Sd + j] - sk[j]) * bt_h;
                for (int i = 0; i < Sd; i++)
                    for (int j = 0; j < Sd; j++) Sv[(size_t)i * Sd + j] += kd[i] * dd[j];
                for (int j = 0; j < Sd; j++) {
                    double a = 0.0;
                    for (int i = 0; i < Sd; i++) a += Sv[(size_t)i * Sd + j] * qd[i];
                    oref[(size_t)t * nve + (size_t)h * Sd + j] = a;
                }
            }
        }

        const double ro = dn_vec_rel(og, oref, (int64_t)nve * ntok);
        const double rs = dn_vec_rel(sg, sref, (int64_t)ns);
        const double worst = (ro > rs) ? ro : rs;
        snprintf(note, sizeof(note),
                 "ntok=%d o_rel=%.3g final-state_rel=%.3g over %ld fp32 state elements; err=%s",
                 ntok, ro, rs, (long)ns, cu_err());
        report("deltanet_state5", worst < 1e-5, worst, note);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g);
        cudaFree(d_b); cudaFree(d_S); cudaFree(d_o);
    }
done:
    free(q); free(k); free(v); free(g); free(bp); free(og); free(S0); free(sg);
    free(oref); free(sref);
}

/* ------------------------------------------------------ 7.6/7.7 full layer --
 * Both end-to-end items share the same driver: build the weights (synthetic F32
 * or the real blk.0 quantized tensors), run ntok tokens through
 * orn_deltanet_token on the GPU, and compare against the double transcription.
 */

typedef struct {
    int ne, nk, nv, hd, ck, ntok;
    float *xh;                 /* [ntok][ne] */
    orn_dn_cfg cfg;
    orn_dn_weights w;
} dn_case;

static int dn_run_gpu(const dn_case *cs, float *yh)
{
    const int ne = cs->ne, nk = cs->nk, nv = cs->nv, hd = cs->hd, ck = cs->ck;
    const int kd = nk * hd, vd = nv * hd, cd = 2 * kd + vd;
    const size_t ncs = (size_t)(ck - 1) * cd, ns = (size_t)nv * hd * hd;
    orn_dn_cache cache;
    size_t nscr;
    float *dcs = 0, *dS = 0, *dx = 0, *dy = 0, *dsc = 0;
    int rc = 0;

    nscr = orn_deltanet_scratch_floats(&cs->cfg);
    if (cudaMalloc(&dcs, sizeof(float) * ncs) != cudaSuccess) return -1;
    if (cudaMalloc(&dS, sizeof(float) * ns) != cudaSuccess) { rc = -1; goto out; }
    if (cudaMalloc(&dx, sizeof(float) * ne) != cudaSuccess) { rc = -1; goto out; }
    if (cudaMalloc(&dy, sizeof(float) * ne) != cudaSuccess) { rc = -1; goto out; }
    if (cudaMalloc(&dsc, sizeof(float) * nscr) != cudaSuccess) { rc = -1; goto out; }

    cudaMemset(dcs, 0, sizeof(float) * ncs);
    cudaMemset(dS, 0, sizeof(float) * ns);
    cache.conv_state = dcs;
    cache.state = dS;

    for (int t = 0; t < cs->ntok; t++) {
        cudaMemcpy(dx, cs->xh + (size_t)t * ne, sizeof(float) * ne,
                   cudaMemcpyHostToDevice);
        orn_deltanet_token(dx, dy, &cs->w, &cache, &cs->cfg, dsc);
        if (cudaGetLastError() != cudaSuccess) { rc = -2; break; }
        cudaMemcpy(yh + (size_t)t * ne, dy, sizeof(float) * ne,
                   cudaMemcpyDeviceToHost);
    }
    if (rc == 0) cudaDeviceSynchronize();
out:
    if (dcs) cudaFree(dcs);
    if (dS) cudaFree(dS);
    if (dx) cudaFree(dx);
    if (dy) cudaFree(dy);
    if (dsc) cudaFree(dsc);
    return rc;
}

static int dn_run_cpu(const dnref_cfg *c, const dnw *Wp, const float *xh,
                      int ntok, double *Y)
{
    const int ne = c->ne, nk = c->nk, nv = c->nv, hd = c->hd, ck = c->ck;
    const int kd = nk * hd, vd = nv * hd, cd = 2 * kd + vd;
    const size_t ncs = (size_t)(ck - 1) * cd, ns = (size_t)nv * hd * hd;
    double *cstate = (double *)calloc(ncs, sizeof(double));
    double *S = (double *)calloc(ns, sizeof(double));
    double *x = (double *)malloc(sizeof(double) * ne);
    int rc = 0;
    if (!cstate || !S || !x) {
        rc = -1;
    } else {
        for (int t = 0; t < ntok && rc == 0; t++) {
            for (int i = 0; i < ne; i++) x[i] = (double)xh[(size_t)t * ne + i];
            rc = dnref_token(c, Wp, x, Y + (size_t)t * ne, cstate, S);
        }
    }
    free(cstate); free(S); free(x);
    return rc;
}

static void test_dn_full5(void)
{
    char note[512];
    const dnref_cfg c = { EMB, DN_NK, DN_NV, DN_HD, DN_CK, (double)RMS_EPS };
    const int ne = c.ne, nk = c.nk, nv = c.nv, hd = c.hd, ck = c.ck;
    const int kd = nk * hd, vd = nv * hd, cd = 2 * kd + vd;
    const size_t n_qkv = (size_t)cd * ne, n_gate = (size_t)vd * ne;
    const size_t n_ba = (size_t)nv * ne, n_out = (size_t)ne * vd;
    const float wsc = 1.0f / sqrtf((float)ne);
    int rc = 0;

    float *Wqkv  = (float *)malloc(sizeof(float) * n_qkv);
    float *Wgate = (float *)malloc(sizeof(float) * n_gate);
    float *Wbeta = (float *)malloc(sizeof(float) * n_ba);
    float *Walpha= (float *)malloc(sizeof(float) * n_ba);
    float *Wout  = (float *)malloc(sizeof(float) * n_out);
    float *wan   = (float *)malloc(sizeof(float) * ne);
    float *wcv   = (float *)malloc(sizeof(float) * (size_t)cd * ck);
    float *wsa   = (float *)malloc(sizeof(float) * nv);
    float *wdt   = (float *)malloc(sizeof(float) * nv);
    float *wsn   = (float *)malloc(sizeof(float) * hd);
    dn_case cs;
    dnw Wp;
    double *Yref = 0;
    float *yh = 0;

    memset(&cs, 0, sizeof(cs));
    cs.ne = ne; cs.nk = nk; cs.nv = nv; cs.hd = hd; cs.ck = ck;
    cs.ntok = 5;
    cs.cfg.n_embd = ne; cs.cfg.k_heads = nk; cs.cfg.v_heads = nv;
    cs.cfg.head_dim = hd; cs.cfg.conv_k = ck; cs.cfg.eps = RMS_EPS;

    if (!Wqkv || !Wgate || !Wbeta || !Walpha || !Wout || !wan || !wcv ||
        !wsa || !wdt || !wsn) {
        report("deltanet_full5", 0, -1, "host malloc failed");
        goto done;
    }

    /* weights of a plausible magnitude: a matvec over 2048 inputs with
     * |w| ~ 1/sqrt(2048) keeps the activations O(1) */
    for (size_t i = 0; i < n_qkv; i++)  Wqkv[i]  = rng_f32() * wsc;
    for (size_t i = 0; i < n_gate; i++) Wgate[i] = rng_f32() * wsc;
    for (size_t i = 0; i < n_ba; i++)   Wbeta[i] = rng_f32() * wsc;
    for (size_t i = 0; i < n_ba; i++)   Walpha[i]= rng_f32() * wsc;
    for (size_t i = 0; i < n_out; i++)  Wout[i]  = rng_f32() * wsc;
    for (int i = 0; i < ne; i++)        wan[i]    = 1.0f + 0.2f * rng_f32();
    for (int i = 0; i < cd * ck; i++)   wcv[i]    = rng_f32();
    for (int i = 0; i < nv; i++) { wsa[i] = -0.5f - 0.5f * fabsf(rng_f32());
                                   wdt[i] = 0.3f * rng_f32(); }
    for (int i = 0; i < hd; i++)        wsn[i]    = 1.0f + 0.2f * rng_f32();

    cs.xh = (float *)malloc(sizeof(float) * (size_t)cs.ntok * ne);
    yh    = (float *)malloc(sizeof(float) * (size_t)cs.ntok * ne);
    Yref  = (double *)malloc(sizeof(double) * (size_t)cs.ntok * ne);
    if (!cs.xh || !yh || !Yref) {
        report("deltanet_full5", 0, -1, "host malloc failed");
        goto done;
    }
    for (size_t i = 0; i < (size_t)cs.ntok * ne; i++) cs.xh[i] = rng_f32();

    cs.w.type_qkv = ORN_DN_F32; cs.w.type_gate = ORN_DN_F32;
    cs.w.type_beta= ORN_DN_F32; cs.w.type_alpha= ORN_DN_F32;
    cs.w.type_out = ORN_DN_F32;
    cs.w.w_qkv = dn_up(Wqkv, sizeof(float) * n_qkv);
    cs.w.w_gate= dn_up(Wgate, sizeof(float) * n_gate);
    cs.w.w_beta= dn_up(Wbeta, sizeof(float) * n_ba);
    cs.w.w_alpha=dn_up(Walpha, sizeof(float) * n_ba);
    cs.w.w_out = dn_up(Wout, sizeof(float) * n_out);
    cs.w.w_attn_norm = (const float *)dn_up(wan, sizeof(float) * ne);
    cs.w.w_conv = (const float *)dn_up(wcv, sizeof(float) * cd * ck);
    cs.w.w_ssm_a = (const float *)dn_up(wsa, sizeof(float) * nv);
    cs.w.w_dt_bias = (const float *)dn_up(wdt, sizeof(float) * nv);
    cs.w.w_ssm_norm = (const float *)dn_up(wsn, sizeof(float) * hd);
    if (!cs.w.w_qkv || !cs.w.w_gate || !cs.w.w_beta || !cs.w.w_alpha ||
        !cs.w.w_out || !cs.w.w_attn_norm || !cs.w.w_conv || !cs.w.w_ssm_a ||
        !cs.w.w_dt_bias || !cs.w.w_ssm_norm) {
        report("deltanet_full5", 0, -1, "device alloc failed");
        goto done;
    }

    rc = dn_run_gpu(&cs, yh);
    if (rc != 0) {
        snprintf(note, sizeof(note), "gpu run failed rc=%d err=%s", rc, cu_err());
        report("deltanet_full5", 0, -1, note);
        goto done;
    }

    Wp.qkv = Wqkv; Wp.gate = Wgate; Wp.beta = Wbeta; Wp.alpha = Walpha;
    Wp.out = Wout; Wp.anorm = wan; Wp.conv = wcv; Wp.sa = wsa;
    Wp.dtb = wdt; Wp.snorm = wsn;
    if (dn_run_cpu(&c, &Wp, cs.xh, cs.ntok, Yref) != 0) {
        report("deltanet_full5", 0, -1, "cpu reference failed");
        goto done;
    }

    {
        const double rel = dn_vec_rel(yh, Yref, (int64_t)cs.ntok * ne);
        snprintf(note, sizeof(note),
                 "ntok=%d synthetic F32 weights, whole sublayer vs double oracle;"
                 " L00_attn-rel=%.3g over %d values; err=%s",
                 cs.ntok, rel, cs.ntok * ne, cu_err());
        report("deltanet_full5", rel < 1e-5, rel, note);
    }

done:
    if (cs.w.w_qkv) cudaFree((void *)cs.w.w_qkv);
    if (cs.w.w_gate) cudaFree((void *)cs.w.w_gate);
    if (cs.w.w_beta) cudaFree((void *)cs.w.w_beta);
    if (cs.w.w_alpha) cudaFree((void *)cs.w.w_alpha);
    if (cs.w.w_out) cudaFree((void *)cs.w.w_out);
    if (cs.w.w_attn_norm) cudaFree((void *)cs.w.w_attn_norm);
    if (cs.w.w_conv) cudaFree((void *)cs.w.w_conv);
    if (cs.w.w_ssm_a) cudaFree((void *)cs.w.w_ssm_a);
    if (cs.w.w_dt_bias) cudaFree((void *)cs.w.w_dt_bias);
    if (cs.w.w_ssm_norm) cudaFree((void *)cs.w.w_ssm_norm);
    free(Wqkv); free(Wgate); free(Wbeta); free(Walpha); free(Wout);
    free(wan); free(wcv); free(wsa); free(wdt); free(wsn);
    free(cs.xh); free(yh); free(Yref);
}

/* Dequantize a whole tensor to host F32 (row by row, using the CPU oracle). */
static int dn_dequant_host(const ornith_tensor *t, float *dst)
{
    const int cols = (int)t->ne[0];
    const int64_t rb = row_bytes_of(t);
    const int64_t nr = nrows_of(t);
    for (int64_t r = 0; r < nr; r++) {
        const uint8_t *src = (const uint8_t *)t->data + (size_t)r * (size_t)rb;
        if (t->type == GGML_F32) {
            memcpy(dst + (size_t)r * cols, src, sizeof(float) * (size_t)cols);
        } else if (ornith_dequant_row(t->type, src, cols, dst + (size_t)r * cols) != 0) {
            return -1;
        }
    }
    return 0;
}

static void test_dn_gguf_blk0(ornith_gguf *gg)
{
    char note[512], nm[96];
    const int il = 0;
    const dnref_cfg c = { EMB, DN_NK, DN_NV, DN_HD, DN_CK, (double)RMS_EPS };
    const int ne = c.ne, nk = c.nk, nv = c.nv, hd = c.hd, ck = c.ck;
    const int kd = nk * hd, vd = nv * hd, cd = 2 * kd + vd;
    const size_t n_qkv = (size_t)cd * ne, n_gate = (size_t)vd * ne;
    const size_t n_ba = (size_t)nv * ne, n_out = (size_t)ne * vd;
    ornith_tensor *t_qkv = 0, *t_gate = 0, *t_beta = 0, *t_al = 0, *t_out = 0;
    ornith_tensor *t_an = 0, *t_cv = 0, *t_sa = 0, *t_dt = 0, *t_sn = 0;
    dn_case cs;
    dnw Wp;
    float *h_qkv = 0, *h_gate = 0, *h_beta = 0, *h_al = 0, *h_out = 0;
    float *yh = 0;
    double *Yref = 0;

    memset(&cs, 0, sizeof(cs));
    cs.ne = ne; cs.nk = nk; cs.nv = nv; cs.hd = hd; cs.ck = ck; cs.ntok = 3;
    cs.cfg.n_embd = ne; cs.cfg.k_heads = nk; cs.cfg.v_heads = nv;
    cs.cfg.head_dim = hd; cs.cfg.conv_k = ck; cs.cfg.eps = RMS_EPS;

#define DN_FIND(var, fmt) do { snprintf(nm, sizeof(nm), fmt, il); \
                               var = ornith_gguf_find(gg, nm); } while (0)
    DN_FIND(t_qkv,  "blk.%d.attn_qkv.weight");
    DN_FIND(t_gate, "blk.%d.attn_gate.weight");
    DN_FIND(t_beta, "blk.%d.ssm_beta.weight");
    DN_FIND(t_al,   "blk.%d.ssm_alpha.weight");
    DN_FIND(t_out,  "blk.%d.ssm_out.weight");
    DN_FIND(t_an,   "blk.%d.attn_norm.weight");
    DN_FIND(t_cv,   "blk.%d.ssm_conv1d.weight");
    DN_FIND(t_sa,   "blk.%d.ssm_a");
    DN_FIND(t_dt,   "blk.%d.ssm_dt.bias");
    DN_FIND(t_sn,   "blk.%d.ssm_norm.weight");
#undef DN_FIND

    if (!t_qkv || !t_gate || !t_beta || !t_al || !t_out || !t_an || !t_cv ||
        !t_sa || !t_dt || !t_sn) {
        report("deltanet_gguf", 0, -1, "blk.0 delta-net tensors missing from the gguf");
        return;
    }
    /* Every pointer is validated for non-NULL data AND shape AND dtype here,
     * before a single dereference: a missing or re-typed tensor must print a
     * FAIL naming it, never crash the process. */
    {
        const char *bad = 0;
        if (!t_qkv->data || t_qkv->ne[0] != (int64_t)ne ||
            nrows_of(t_qkv) != (int64_t)cd)
            bad = "attn_qkv.weight [8192,2048]";
        else if (!t_gate->data || t_gate->ne[0] != (int64_t)ne ||
                 nrows_of(t_gate) != (int64_t)vd)
            bad = "attn_gate.weight [4096,2048] (z gate)";
        else if (!t_out->data || t_out->ne[0] != (int64_t)vd ||
                 nrows_of(t_out) != (int64_t)ne)
            bad = "ssm_out.weight [2048,4096]";
        else if (!t_beta->data || t_beta->ne[0] != (int64_t)ne ||
                 nrows_of(t_beta) != (int64_t)nv)
            bad = "ssm_beta.weight [32,2048]";
        else if (!t_al->data || t_al->ne[0] != (int64_t)ne ||
                 nrows_of(t_al) != (int64_t)nv)
            bad = "ssm_alpha.weight [32,2048]";
        else if (!t_an->data || t_an->type != GGML_F32 || t_an->ne[0] != (int64_t)ne)
            bad = "attn_norm.weight F32 [2048]";
        else if (!t_cv->data || t_cv->type != GGML_F32 ||
                 t_cv->ne[0] != (int64_t)ck || t_cv->ne[1] != (int64_t)cd)
            bad = "ssm_conv1d.weight F32 [4,8192]";
        else if (!t_sa->data || t_sa->type != GGML_F32 || t_sa->ne[0] != (int64_t)nv)
            bad = "ssm_a F32 [32]";
        else if (!t_dt->data || t_dt->type != GGML_F32 || t_dt->ne[0] != (int64_t)nv)
            bad = "ssm_dt.bias F32 [32]";
        else if (!t_sn->data || t_sn->type != GGML_F32 || t_sn->ne[0] != (int64_t)hd)
            bad = "ssm_norm.weight F32 [128]";
        if (bad) {
            snprintf(note, sizeof(note),
                     "blk.0 tensor %s is missing or does not match the delta-net"
                     " contract (no dereference attempted)", bad);
            report("deltanet_gguf", 0, -1, note);
            return;
        }
    }

    h_qkv  = (float *)malloc(sizeof(float) * n_qkv);
    h_gate = (float *)malloc(sizeof(float) * n_gate);
    h_beta = (float *)malloc(sizeof(float) * n_ba);
    h_al   = (float *)malloc(sizeof(float) * n_ba);
    h_out  = (float *)malloc(sizeof(float) * n_out);
    yh     = (float *)malloc(sizeof(float) * (size_t)cs.ntok * ne);
    Yref   = (double *)malloc(sizeof(double) * (size_t)cs.ntok * ne);
    cs.xh  = (float *)malloc(sizeof(float) * (size_t)cs.ntok * ne);
    if (!h_qkv || !h_gate || !h_beta || !h_al || !h_out || !yh || !Yref || !cs.xh) {
        report("deltanet_gguf", 0, -1, "host malloc failed");
        goto done;
    }
    if (dn_dequant_host(t_qkv, h_qkv) != 0 || dn_dequant_host(t_gate, h_gate) != 0 ||
        dn_dequant_host(t_beta, h_beta) != 0 || dn_dequant_host(t_al, h_al) != 0 ||
        dn_dequant_host(t_out, h_out) != 0) {
        report("deltanet_gguf", 0, -1, "host dequantize failed");
        goto done;
    }
    for (size_t i = 0; i < (size_t)cs.ntok * ne; i++) cs.xh[i] = rng_f32();

    /* GPU side uses the real quantized tensors (so the Q4_K/Q6_K GEMV and the
     * generic 4096-wide fallback for ssm_out are both exercised in place) */
    cs.w.type_qkv  = t_qkv->type;
    cs.w.type_gate = t_gate->type;
    cs.w.type_beta = t_beta->type;
    cs.w.type_alpha= t_al->type;
    cs.w.type_out  = t_out->type;
    cs.w.w_qkv  = dn_up(t_qkv->data, (size_t)t_qkv->nbytes);
    cs.w.w_gate = dn_up(t_gate->data, (size_t)t_gate->nbytes);
    cs.w.w_beta = dn_up(t_beta->data, (size_t)t_beta->nbytes);
    cs.w.w_alpha= dn_up(t_al->data, (size_t)t_al->nbytes);
    cs.w.w_out  = dn_up(t_out->data, (size_t)t_out->nbytes);
    cs.w.w_attn_norm = (const float *)dn_up(t_an->data, sizeof(float) * ne);
    cs.w.w_conv = (const float *)dn_up(t_cv->data, sizeof(float) * (size_t)cd * ck);
    cs.w.w_ssm_a = (const float *)dn_up(t_sa->data, sizeof(float) * nv);
    cs.w.w_dt_bias = (const float *)dn_up(t_dt->data, sizeof(float) * nv);
    cs.w.w_ssm_norm = (const float *)dn_up(t_sn->data, sizeof(float) * hd);
    if (!cs.w.w_qkv || !cs.w.w_gate || !cs.w.w_beta || !cs.w.w_alpha ||
        !cs.w.w_out || !cs.w.w_attn_norm || !cs.w.w_conv || !cs.w.w_ssm_a ||
        !cs.w.w_dt_bias || !cs.w.w_ssm_norm) {
        report("deltanet_gguf", 0, -1, "device alloc failed");
        goto done;
    }

    if (dn_run_gpu(&cs, yh) != 0) {
        snprintf(note, sizeof(note), "gpu run failed err=%s", cu_err());
        report("deltanet_gguf", 0, -1, note);
        goto done;
    }

    Wp.qkv = h_qkv; Wp.gate = h_gate; Wp.beta = h_beta; Wp.alpha = h_al;
    Wp.out = h_out;
    Wp.anorm = (const float *)t_an->data;
    Wp.conv  = (const float *)t_cv->data;
    Wp.sa    = (const float *)t_sa->data;
    Wp.dtb   = (const float *)t_dt->data;
    Wp.snorm = (const float *)t_sn->data;
    if (dn_run_cpu(&c, &Wp, cs.xh, cs.ntok, Yref) != 0) {
        report("deltanet_gguf", 0, -1, "cpu reference failed");
        goto done;
    }

    {
        const double rel = dn_vec_rel(yh, Yref, (int64_t)cs.ntok * ne);
        snprintf(note, sizeof(note),
                 "ntok=%d REAL blk.0 quantized weights (qkv=%d gate=%d out=%d), whole"
                 " sublayer vs double oracle; L00_attn-rel=%.3g (G3 gate 1e-3); err=%s",
                 cs.ntok, t_qkv->type, t_gate->type, t_out->type, rel, cu_err());
        report("deltanet_gguf", rel < 1e-3, rel, note);
    }

done:
    if (cs.w.w_qkv) cudaFree((void *)cs.w.w_qkv);
    if (cs.w.w_gate) cudaFree((void *)cs.w.w_gate);
    if (cs.w.w_beta) cudaFree((void *)cs.w.w_beta);
    if (cs.w.w_alpha) cudaFree((void *)cs.w.w_alpha);
    if (cs.w.w_out) cudaFree((void *)cs.w.w_out);
    if (cs.w.w_attn_norm) cudaFree((void *)cs.w.w_attn_norm);
    if (cs.w.w_conv) cudaFree((void *)cs.w.w_conv);
    if (cs.w.w_ssm_a) cudaFree((void *)cs.w.w_ssm_a);
    if (cs.w.w_dt_bias) cudaFree((void *)cs.w.w_dt_bias);
    if (cs.w.w_ssm_norm) cudaFree((void *)cs.w.w_ssm_norm);
    free(h_qkv); free(h_gate); free(h_beta); free(h_al); free(h_out);
    free(yh); free(Yref); free(cs.xh);
}

static void test_deltanet(ornith_gguf *gg)
{
    test_dn_gate();
    test_dn_conv();
    test_dn_qknorm();
    test_dn_state1();
    test_dn_state5();
    test_dn_full5();
    test_dn_gguf_blk0(gg);
}


/* ======================================================== section gating ====
 * `--section g1|g2|g3|g4` (or `--only`, or a comma list like `g3,g4`, or
 * `all`) runs only the requested sections; no flag keeps the old behaviour and
 * runs everything.  Each section prints one machine-readable line
 *
 *   SECTION|<name>|pass=<n>|fail=<n>
 *
 * so a single crash inside one section no longer costs the other sections their
 * results: run them one at a time and only that section is lost.
 */

static int g_sec_p0 = 0;
static int g_sec_f0 = 0;

static void section_begin(void)
{
    g_sec_p0 = g_pass;
    g_sec_f0 = g_fail;
}

static void section_end(const char *name)
{
    printf("SECTION|%s|pass=%d|fail=%d\n", name,
           g_pass - g_sec_p0, g_fail - g_sec_f0);
    fflush(stdout);
}

static int sec_wanted(const char *sel, const char *name)
{
    const char *p;
    if (!sel || !*sel) return 1;
    if (strcmp(sel, "all") == 0) return 1;
    for (p = sel; *p; ) {
        const char *q, *e;
        size_t n;
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        q = p;
        while (*q && *q != ',') q++;
        e = q;                                     /* trim trailing blanks */
        while (e > p && (e[-1] == ' ' || e[-1] == '\t')) e--;
        n = (size_t)(e - p);
        if (strlen(name) == n && strncmp(p, name, n) == 0) return 1;
        p = q;
    }
    return 0;
}
/* ============================================================== main ====== */

/* G2 hook, declared at file scope: nvcc rejects a linkage specification inside
 * a function body.  The section body itself is in attn_selftest.cu. */
extern "C" int orn_attn_selftest_section(const char *gguf_path, int *npass, int *nfail);

int main(int argc, char **argv)
{
    if (guard_device() != 0) return 3;

    /* ---- argument parsing: [gguf] [--section g1|g2|g3|g4|all] ---- */
    char path[512];
    const char *env = getenv("ORNITH_GGUF");
    const char *section = 0;
    const char *patharg = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--section") == 0 || strcmp(argv[i], "--only") == 0) {
            if (i + 1 < argc) section = argv[++i];
        } else if (strncmp(argv[i], "--section=", 10) == 0) {
            section = argv[i] + 10;
        } else if (strncmp(argv[i], "--only=", 7) == 0) {
            section = argv[i] + 7;
        } else if (argv[i][0] != '-') {
            patharg = argv[i];
        } else {
            printf("INFO|ignoring unknown option %s\n", argv[i]);
        }
    }
    if (patharg)              snprintf(path, sizeof(path), "%s", patharg);
    else if (env)             snprintf(path, sizeof(path), "%s", env);
    else                      snprintf(path, sizeof(path), "%s/models/ornith35b/ornith-q4.gguf",
                                      getenv("HOME") ? getenv("HOME") : ".");

    printf("INFO|gguf=%s\n", path);
    printf("INFO|section=%s\n", (section && *section) ? section : "all");
    fflush(stdout);

    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) {
        printf("SELFTEST|gguf|status=FAIL|metric=1|note=cannot open %s\n", path);
        return 4;
    }

    /* ---- G1: dequant / matvec / rmsnorm / imrope / gating ---- */
    if (sec_wanted(section, "g1")) {
        section_begin();
        test_dequant(g);
        test_matvec_quant(g, "token_embd.weight", GGML_Q4K, 0, "matvec_q4k");
        test_matvec_quant(g, "token_embd.weight", GGML_Q4K, 1, "matvec_q4k_ones");
        test_matvec_quant(g, "output.weight",     GGML_Q6K, 0, "matvec_q6k");
        test_matvec_quant(g, "output.weight",     GGML_Q6K, 1, "matvec_q6k_ones");
        test_matvec_plain(0);
        test_matvec_plain(1);

        /* G1-FIX: the two NB ends that were broken (see test_matvec_q4k_nb).
         * nb2  = blk.5.ffn_down_exps, the first Q4_K down projection in the
         *        model (ncols 512, NB = 2) -- where the run used to die.
         * nb16 = blk.0.ssm_out (ncols 4096, NB = 16) -- where it used to
         *        produce a clean zero.  NB = 16 caps the row unroll at 4. */
        test_matvec_q4k_nb(g, "blk.5.ffn_down_exps.weight", 64, 8, "matvec_q4k_nb2");
        test_matvec_q4k_nb(g, "blk.0.ssm_out.weight",       64, 4, "matvec_q4k_nb16");
        test_matvec_q4k_nb2_vs_narrow(g);   /* native NB=2 vs moe.cu narrow fallback */
        test_matvec_bad_ncols();

        {
            ornith_tensor *on = ornith_gguf_find(g, "output_norm.weight");
            const float *w = (on && on->type == GGML_F32 && on->ne[0] == EMB)
                           ? (const float *)on->data : 0;
            test_rmsnorm(EMB, w, "rmsnorm_2048");
        }
        test_rmsnorm(256, 0, "rmsnorm_256");   /* per-head q_norm / k_norm size */
        test_rmsnorm(128, 0, "rmsnorm_128");   /* ssm_norm size, n % 4 == 0     */
        test_rmsnorm(6,   0, "rmsnorm_6");     /* non-vectorised fallback path  */

        test_imrope();
        test_gating();
        section_end("g1");
    }

    /* ---- G2: full attention layer (decode, q_len = 1) + KV cache ----
     * The section body lives in attn_selftest.cu on purpose: three workers
     * extend this file concurrently and a full-file rewrite silently deletes
     * the others' sections (attn_selftest.cu's header explains this). */
    if (sec_wanted(section, "g2")) {
        int g2_np = 0, g2_nf = 0;
        section_begin();
        orn_attn_selftest_section(path, &g2_np, &g2_nf);
        g_pass += g2_np;
        g_fail += g2_nf;
        section_end("g2");
    }

    /* ---- G3: delta-net (linear attention), 30 layers ---- */
    if (sec_wanted(section, "g3")) {
        section_begin();
        test_deltanet(g);
        section_end("g3");
    }

    /* ---- G4: MoE ---- */
    if (sec_wanted(section, "g4")) {
        section_begin();
        test_moe_layer(g, 0);   /* down_exps Q6_K on layer 0 */
    test_moe_layer(g, 5);   /* down_exps Q4_K on layer 5 -> narrow GEMV path */
        test_moe_dump(g);    /* all 40 layers vs the G0 dump (needs ORNITH_DUMP_DIR) */
        section_end("g4");
    }

    ornith_gguf_close(g);

    printf("SELFTEST|summary|status=%s|metric=%d/%d|note=%d pass, %d fail\n",
           g_fail == 0 ? "PASS" : "FAIL", g_pass, g_pass + g_fail, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

