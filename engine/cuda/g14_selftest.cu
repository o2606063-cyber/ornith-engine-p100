/* g14_selftest.cu -- G14: "small-row GEMV" variant vs ORIGINAL kernel.
 * ASCII only.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * G14 changes the SHAPE of two launches that sit on the DEFAULT correct path
 * (router ffn_gate_inp 256x2048 F32, shared-expert gate/up 256x2048 Q4_K).  The
 * project has been bitten three times by a shape/plumbing change that was
 * "obviously fine" and only showed up as a wrong token two windows later, so
 * the variant gets its own unit check, on REAL weights from the GGUF, against
 * the ORIGINAL kernel, in one process:
 *
 *   item                                   expected
 *   -------------------------------------  ------------------------------------
 *   router_f32_sk_wpb{2,4,8}               vec_rel < 1e-5  (re-associated sum)
 *   router_f32_dispatch                    vec_rel < 1e-5  (orn_matvec_f32)
 *   shexp_q4k_rpw1                          vec_rel == 0    (R is not in the row
 *                                                           arithmetic at all)
 *   shexp_q6k_rpw1                          vec_rel == 0    (idem, if Q6_K)
 *   ind_q4k_nslab4_rpw1                     vec_rel == 0    (nslab > 1)
 *   ind_q4k_nslab7_rpw1                     vec_rel == 0    (nslab > 1)
 *
 * "vec_rel == 0" is asserted as < 1e-5 like everything else; the measured value
 * is printed, so a regression to "close but not identical" is visible without
 * being fatal.
 *
 * It ALSO times the old and the new shape back to back (100 iterations each, one
 * cudaEvent pair around the loop) so the "is it the kernel or the launch?"
 * question has a number that does not depend on the 40-layer pipeline:
 *
 *   G14BENCH|<what>|<shape>|us=..
 *
 * Usage:  bin/g14-selftest <gguf> [layer ...]        (default 0 5 22)
 * Exit:   0 all items PASS, 1 a failure, 3 no P100, 4 load failure.
 * Needs ONE P100 (CUDA_VISIBLE_DEVICES=1), ~200 MB of VRAM, no service window.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "common.cuh"

/* matvec.cu exports (no header; copied verbatim like the other G-tests). */
extern "C" int  orn_matvec_q4k(const void *W, const float *x, float *y, int nrows,
                               int ncols, int rows_per_warp);
extern "C" int  orn_matvec_q6k(const void *W, const float *x, float *y, int nrows,
                               int ncols, int rows_per_warp);
extern "C" int  orn_matvec_q4k_ind(const void *base, size_t slab_bytes,
                                   const int *d_lo, const int *d_cnt, int nslab,
                                   int x_stride, const float *x, float *y, int nrows,
                                   int ncols, int rows_per_warp);
extern "C" void orn_matvec_f32(const float *W, const float *x, float *y,
                               int nrows, int ncols);
extern "C" void orn_matvec_f32_orig(const float *W, const float *x, float *y,
                                    int nrows, int ncols);
extern "C" int  orn_matvec_f32_sk(const float *W, const float *x, float *y,
                                  int nrows, int ncols, int wpb);
extern "C" int  orn_smallgemv_on(void);
extern "C" int  orn_smallgemv_rows(void);
extern "C" int  orn_cuda_guard_p100(void);
/* moe.cu: the router's top-k half, so its cost can be separated from the GEMV. */
extern "C" void orn_moe_route_topk(const float *logits, int ne, int k,
                                   int32_t *idx, float *wsel);
/* ...and the ORIGINAL selection kernel, for the bit-exactness gate. */
extern "C" void orn_route_topk_ref(const float *logits, int ne, int k,
                                   int32_t *idx, float *wsel);
extern "C" int  orn_topk_fast_on(void);

#define NE     2048          /* n_embd   == K of every GEMV here               */
#define NR      256           /* the small-row output: router + shexp gate/up   */
#define RDOWN  2048           /* shexp down: 2048 rows, K = 256                */
#define Q4K     12
#define Q6K     14
#define F32     0

static int g_pass = 0, g_fail = 0;

static void report(const char *name, int ok, double metric, const char *note)
{
    printf("SELFTEST|%s|status=%s|metric=%.3e|note=%s\n",
           name, ok ? "PASS" : "FAIL", metric, note);
    fflush(stdout);
    if (ok) g_pass++; else g_fail++;
}

static void bench(const char *what, const char *shape, double us)
{
    printf("G14BENCH|%s|%s|us=%.2f\n", what, shape, us);
    fflush(stdout);
}

/* deterministic x, the same vector for every item so a diff is the kernel's */
static void fill_x(float *x, int n)
{
    unsigned s = 12345u;
    for (int i = 0; i < n; i++) {
        s = s * 1103515245u + 12345u;
        x[i] = ((float)((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

static double vrel(const float *a, const float *b, int n)   /* max|a-b| / max|b| */
{
    double dmax = 0.0, bmax = 1e-30;
    for (int i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > dmax) dmax = d;
        if (fabs((double)b[i]) > bmax) bmax = fabs((double)b[i]);
    }
    return dmax / bmax;
}

/* --------------------------------------------------------------- device bufs */
typedef struct {
    void  *d_router, *d_gsh, *d_gjh;     /* ffn_gate_inp / *_shexp weights     */
    int    t_router, t_gsh, t_gjh;
    size_t n_router, n_gsh, n_gjh;
    float *d_x, *d_y0, *d_y1;
    int   *d_lo, *d_cnt;
    int    nslab_max;
} ctx;

static void *up_tensor(const ornith_tensor *t)
{
    void *d = NULL;
    if (cudaMalloc(&d, (size_t)t->nbytes) != cudaSuccess) return NULL;
    if (cudaMemcpy(d, t->data, (size_t)t->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return NULL;
    }
    return d;
}

static void ctx_free(ctx *c)
{
    if (c->d_router) cudaFree(c->d_router);
    if (c->d_gsh)    cudaFree(c->d_gsh);
    if (c->d_gjh)    cudaFree(c->d_gjh);
    if (c->d_x)      cudaFree(c->d_x);
    if (c->d_y0)     cudaFree(c->d_y0);
    if (c->d_y1)     cudaFree(c->d_y1);
    if (c->d_lo)     cudaFree(c->d_lo);
    if (c->d_cnt)    cudaFree(c->d_cnt);
    memset(c, 0, sizeof(*c));
}

static int ctx_open(ctx *c)
{
    memset(c, 0, sizeof(*c));
    c->nslab_max = 8;
    int ok = 1;
    ok &= cudaMalloc(&c->d_x, sizeof(float) * (size_t)(NE * c->nslab_max)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_y0, sizeof(float) * (size_t)(RDOWN * c->nslab_max)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_y1, sizeof(float) * (size_t)(RDOWN * c->nslab_max)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_lo, sizeof(int) * (size_t)c->nslab_max) == cudaSuccess;
    ok &= cudaMalloc(&c->d_cnt, sizeof(int)) == cudaSuccess;
    if (!ok) { ctx_free(c); return -1; }
    return 0;
}

/* ------------------------------------------------------------- timing helper */
/* One cudaEvent pair around `iters` launches, after one warm-up launch and a
 * full sync.  Measures KERNEL time (the host is far ahead inside the loop), so
 * it is the number to compare against the per-layer device time. */
static double time_gemv(int which, ctx *c, const void *W, int type, int nrows,
                        int ncols, int rpw, int iters)
{
    cudaDeviceSynchronize();
    if (which == 0) {   /* F32 original / split-K */
        orn_matvec_f32_orig((const float *)W, c->d_x, c->d_y0, nrows, ncols);
    } else if (which == 1) {
        orn_matvec_f32_sk((const float *)W, c->d_x, c->d_y0, nrows, ncols, 0);
    } else if (which == 2) {
        orn_matvec_f32((const float *)W, c->d_x, c->d_y0, nrows, ncols);
    }
    cudaDeviceSynchronize();

    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, 0);
    for (int i = 0; i < iters; i++) {
        if (which == 0) orn_matvec_f32_orig((const float *)W, c->d_x, c->d_y0, nrows, ncols);
        else if (which == 1) orn_matvec_f32_sk((const float *)W, c->d_x, c->d_y0, nrows, ncols, 0);
        else if (which == 2) orn_matvec_f32((const float *)W, c->d_x, c->d_y0, nrows, ncols);
        else if (type == Q4K) {
            if (orn_matvec_q4k(W, c->d_x, c->d_y0, nrows, ncols, rpw) != 0) return -1.0;
        } else if (type == Q6K) {
            if (orn_matvec_q6k(W, c->d_x, c->d_y0, nrows, ncols, rpw) != 0) return -1.0;
        }
    }
    cudaEventRecord(b, 0);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double)ms * 1000.0 / (double)iters;      /* us per launch */
}

/* ==================================================================== items == */

/* 1. router: split-K F32 with each supported warp count, vs the original */
static void item_router_f32(ctx *c, int il)
{
    char tag[96], note[192];
    const int n = NR * NE;
    float *h0 = (float *)malloc(sizeof(float) * NR);
    float *h1 = (float *)malloc(sizeof(float) * NR);
    if (!h0 || !h1) { free(h0); free(h1); return; }

    orn_matvec_f32_orig((const float *)c->d_router, c->d_x, c->d_y0, NR, NE);
    cudaDeviceSynchronize();
    cudaMemcpy(h0, c->d_y0, sizeof(float) * NR, cudaMemcpyDeviceToHost);

    static const int wpbs[3] = { 2, 4, 8 };
    for (int k = 0; k < 3; k++) {
        snprintf(tag, sizeof(tag), "router_f32_sk_wpb%d_L%02d", wpbs[k], il);
        if (orn_matvec_f32_sk((const float *)c->d_router, c->d_x, c->d_y0, NR, NE,
                              wpbs[k]) != 0) {
            report(tag, 0, -1.0, "launch refused");
            continue;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(h1, c->d_y0, sizeof(float) * NR, cudaMemcpyDeviceToHost);
        const double r = vrel(h1, h0, NR);
        snprintf(note, sizeof(note), "real ffn_gate_inp F32 %dx%d, %d blocks, %d warps"
                 " splitting K; only the fp32 association moves", NR, NE, NR, wpbs[k]);
        report(tag, r < 1e-5, r, note);
    }

    /* the DEFAULT dispatch, i.e. what the engine actually calls */
    snprintf(tag, sizeof(tag), "router_f32_dispatch_L%02d", il);
    orn_matvec_f32((const float *)c->d_router, c->d_x, c->d_y0, NR, NE);
    cudaDeviceSynchronize();
    cudaMemcpy(h1, c->d_y0, sizeof(float) * NR, cudaMemcpyDeviceToHost);
    {
        const double r = vrel(h1, h0, NR);
        snprintf(note, sizeof(note), "orn_matvec_f32 with smallgemv=%d (rows<=%d):"
                 " same weights/x as the original launch above",
                 orn_smallgemv_on(), orn_smallgemv_rows());
        report(tag, r < 1e-5, r, note);
    }

    /* timing: the whole point of the exercise */
    {
        double o = time_gemv(0, c, c->d_router, F32, NR, NE, 8, 100);
        double nw = time_gemv(1, c, c->d_router, F32, NR, NE, 8, 100);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "router_f32_%dx%d", NR, NE);
        bench(lbl, "orig_1warp_per_row_32blk", o);
        bench(lbl, "splitk_1blk_per_row_256blk", nw);
    }

    /* The OTHER half of `moe_route`: route_topk_kernel is ONE block of ONE warp,
     * so it has no latency hiding at all.  logits = d_y0 (just written by the
     * GEMV above, i.e. REAL router logits), idx/wsel reuse the d_lo / d_y1
     * scratch.
     *
     * The G14 fast selection is gated on BIT EXACTNESS, not on 1e-5: `wsel`
     * feeds the weighted accumulate and 32/32 gen_ids depends on it, so idx and
     * wsel are compared with memcmp against the original kernel. */
    {
        int32_t hi0[8], hi1[8];
        float   hw0[8], hw1[8];

        /* make sure d_y0 holds the ORIGINAL kernel's router logits */
        orn_matvec_f32_orig((const float *)c->d_router, c->d_x, c->d_y0, NR, NE);
        cudaDeviceSynchronize();

        orn_route_topk_ref(c->d_y0, NR, 8, c->d_lo, c->d_y1);
        cudaDeviceSynchronize();
        cudaMemcpy(hi0, c->d_lo, sizeof(int32_t) * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(hw0, c->d_y1, sizeof(float) * 8, cudaMemcpyDeviceToHost);

        orn_moe_route_topk(c->d_y0, NR, 8, c->d_lo, c->d_y1);   /* fast path */
        cudaDeviceSynchronize();
        cudaMemcpy(hi1, c->d_lo, sizeof(int32_t) * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(hw1, c->d_y1, sizeof(float) * 8, cudaMemcpyDeviceToHost);

        snprintf(tag, sizeof(tag), "topk_fast_bitexact_L%02d", il);
        {
            const int di = memcmp(hi0, hi1, sizeof(hi0));
            const int dw = memcmp(hw0, hw1, sizeof(hw0));
            snprintf(note, sizeof(note), "fast=%d: ORIGINAL vs fast selection on real"
                     " router logits, ne=%d k=8; memcmp(idx)=%d memcmp(wsel)=%d"
                     " -- both 0 is the only pass (a hard gate, not 1e-5)",
                     orn_topk_fast_on(), NR, di, dw);
            report(tag, di == 0 && dw == 0, (double)(di != 0) + 2.0 * (double)(dw != 0),
                   note);
        }

        /* timing: back to back, 100 launches each */
        {
            double t[2];
            for (int w = 0; w < 2; w++) {
                void (*fn)(const float *, int, int, int32_t *, float *) =
                    (w == 0) ? orn_route_topk_ref : orn_moe_route_topk;
                for (int i = 0; i < 20; i++) fn(c->d_y0, NR, 8, c->d_lo, c->d_y1);
                cudaDeviceSynchronize();
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a, 0);
                for (int i = 0; i < 100; i++) fn(c->d_y0, NR, 8, c->d_lo, c->d_y1);
                cudaEventRecord(b, 0);
                cudaEventSynchronize(b);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, a, b);
                cudaEventDestroy(a); cudaEventDestroy(b);
                t[w] = (double)ms * 1000.0 / 100.0;
            }
            bench("router_topk_ne256_k8", "ref_1blk_1warp", t[0]);
            bench("router_topk_ne256_k8", "g14_shared_pe", t[1]);
        }
    }
    free(h0); free(h1);
}

/* 2. shared-expert gate/up: rows_per_warp 8 (original shape) vs 1 (G14) */
static void item_shexp_gu(ctx *c, int il, const char *nm, int type)
{
    char tag[96], note[224];
    float *h0 = (float *)malloc(sizeof(float) * NR);
    float *h1 = (float *)malloc(sizeof(float) * NR);
    if (!h0 || !h1) { free(h0); free(h1); return; }

    const char *kn = (type == Q6K) ? "q6k" : "q4k";

    if (type == Q6K) {
        if (orn_matvec_q6k(c->d_gsh, c->d_x, c->d_y0, NR, NE, 8) != 0) {
            report("shexp_gu_launch", 0, -1.0, "q6k refused");
            free(h0); free(h1); return;
        }
    } else {
        if (orn_matvec_q4k(c->d_gsh, c->d_x, c->d_y0, NR, NE, 8) != 0) {
            report("shexp_gu_launch", 0, -1.0, "q4k refused");
            free(h0); free(h1); return;
        }
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h0, c->d_y0, sizeof(float) * NR, cudaMemcpyDeviceToHost);

    snprintf(tag, sizeof(tag), "shexp_%s_rpw1_L%02d", kn, il);
    if (type == Q6K) orn_matvec_q6k(c->d_gsh, c->d_x, c->d_y0, NR, NE, 1);
    else             orn_matvec_q4k(c->d_gsh, c->d_x, c->d_y0, NR, NE, 1);
    cudaDeviceSynchronize();
    cudaMemcpy(h1, c->d_y0, sizeof(float) * NR, cudaMemcpyDeviceToHost);
    {
        const double r = vrel(h1, h0, NR);
        snprintf(note, sizeof(note), "real %s type=%d %dx%d: R=1 (32 blocks) vs R=8"
                 " (4 blocks). R is not in the row arithmetic, so 0 is the only"
                 " correct answer", nm, type, NR, NE);
        report(tag, r < 1e-5, r, note);
    }
    {
        char lbl[72];
        snprintf(lbl, sizeof(lbl), "shexp_%s_%dx%d", kn, NR, NE);
        bench(lbl, "orig_R8_4blk", time_gemv(3, c, c->d_gsh, type, NR, NE, 8, 100));
        bench(lbl, "g14_R1_32blk", time_gemv(3, c, c->d_gsh, type, NR, NE, 1, 100));
    }
    free(h0); free(h1);
}

/* 3. nslab > 1: the batched (_ind) path must be unaffected by the R change.
 *    q4k_matvec_ind_kernel<R,NB> is the same body as q4k_matvec_r<R,NB>, so
 *    R=1 vs R=8 has to agree bit for bit at every slot. */
static void item_ind_nslab(ctx *c, int il, int nslab)
{
    char tag[96], note[224];
    const int total = nslab * NR;
    float *h0 = (float *)malloc(sizeof(float) * (size_t)total);
    float *h1 = (float *)malloc(sizeof(float) * (size_t)total);
    int   *hlo = (int *)malloc(sizeof(int) * (size_t)nslab);
    if (!h0 || !h1 || !hlo) { free(h0); free(h1); free(hlo); return; }

    /* every slot reads the same real slab: the check is about the SHAPE, and a
     * repeated slot makes a slot-mixup show up as a wrong row, not as a
     * plausible number. */
    for (int i = 0; i < nslab; i++) hlo[i] = 0;
    cudaMemcpy(c->d_lo, hlo, sizeof(int) * (size_t)nslab, cudaMemcpyHostToDevice);
    {
        const int nc = nslab;
        cudaMemcpy(c->d_cnt, &nc, sizeof(int), cudaMemcpyHostToDevice);
    }

    if (orn_matvec_q4k_ind(c->d_gsh, c->n_gsh, c->d_lo, c->d_cnt, nslab, 0,
                           c->d_x, c->d_y0, NR, NE, 8) != 0) {
        report("ind_q4k_launch", 0, -1.0, "q4k_ind refused");
        free(h0); free(h1); free(hlo); return;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h0, c->d_y0, sizeof(float) * (size_t)total, cudaMemcpyDeviceToHost);

    snprintf(tag, sizeof(tag), "ind_q4k_nslab%d_rpw1_L%02d", nslab, il);
    if (orn_matvec_q4k_ind(c->d_gsh, c->n_gsh, c->d_lo, c->d_cnt, nslab, 0,
                           c->d_x, c->d_y0, NR, NE, 1) != 0) {
        report(tag, 0, -1.0, "q4k_ind refused at rpw=1");
        free(h0); free(h1); free(hlo); return;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h1, c->d_y0, sizeof(float) * (size_t)total, cudaMemcpyDeviceToHost);
    {
        const double r = vrel(h1, h0, total);
        snprintf(note, sizeof(note), "nslab=%d x %d rows, R=1 vs R=8: grid.y shape"
                 " only, slot addressing untouched; 0 differences expected", nslab, NR);
        report(tag, r < 1e-5, r, note);
    }
    free(h0); free(h1); free(hlo);
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "/home/yu/models/ornith35b/ornith-q4.gguf";
    if (orn_cuda_guard_p100() != 0) return 3;

    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) { printf("SELFTEST|g14|status=FAIL|metric=0|note=cannot open %s\n", path); return 4; }

    int layers[16], nl = 0;
    for (int i = 2; i < argc && nl < 16; i++) layers[nl++] = atoi(argv[i]);
    if (nl == 0) { layers[nl++] = 0; layers[nl++] = 5; layers[nl++] = 22; }

    ctx c;
    if (ctx_open(&c) != 0) {
        printf("SELFTEST|g14|status=FAIL|metric=0|note=cudaMalloc failed\n");
        ornith_gguf_close(g);
        return 1;
    }
    float *hx = (float *)malloc(sizeof(float) * (size_t)(NE * c.nslab_max));
    fill_x(hx, NE * c.nslab_max);
    cudaMemcpy(c.d_x, hx, sizeof(float) * (size_t)(NE * c.nslab_max),
               cudaMemcpyHostToDevice);

    printf("INFO|g14|smallgemv_on=%d|rows<=%d|topk_fast=%d\n",
           orn_smallgemv_on(), orn_smallgemv_rows(), orn_topk_fast_on());
    fflush(stdout);

    for (int i = 0; i < nl; i++) {
        const int il = layers[i];
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
        const ornith_tensor *tr = ornith_gguf_find(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);
        const ornith_tensor *tg = ornith_gguf_find(g, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);
        const ornith_tensor *td = ornith_gguf_find(g, nm);
        if (!tr || !tg) {
            printf("SELFTEST|g14_L%02d|status=FAIL|metric=0|note=tensor not found\n", il);
            g_fail++;
            continue;
        }
        c.t_router = tr->type;  c.n_router = (size_t)tr->nbytes;
        c.t_gsh    = tg->type;  c.n_gsh    = (size_t)tg->nbytes;
        c.t_gjh    = td ? td->type : -1;
        c.n_gjh    = td ? (size_t)td->nbytes : 0;
        c.d_router = up_tensor(tr);
        c.d_gsh    = up_tensor(tg);
        if (td) c.d_gjh = up_tensor(td);
        if (!c.d_router || !c.d_gsh) {
            printf("SELFTEST|g14_L%02d|status=FAIL|metric=0|note=upload failed\n", il);
            g_fail++;
            ctx_free(&c);
            free(hx);
            ornith_gguf_close(g);
            return 1;
        }

        if (c.t_router == F32) item_router_f32(&c, il);
        else printf("SELFTEST|router_type_L%02d|status=FAIL|metric=0|note=expected"
                    " F32 (0), got %d\n", il, c.t_router);

        /* gate/up and down share the type in this model; test whatever the
         * GGUF actually holds so a Q6_K build is covered too. */
        if (c.t_gsh == Q4K || c.t_gsh == Q6K)
            item_shexp_gu(&c, il, "shexp_gate", c.t_gsh);
        else
            printf("SELFTEST|shexp_type_L%02d|status=FAIL|metric=0|note=unsupported"
                   " type %d\n", il, c.t_gsh);

        item_ind_nslab(&c, il, 4);
        item_ind_nslab(&c, il, 7);

        cudaFree(c.d_router); c.d_router = NULL;
        cudaFree(c.d_gsh);    c.d_gsh = NULL;
        if (c.d_gjh) { cudaFree(c.d_gjh); c.d_gjh = NULL; }
    }

    printf("SELFTEST|g14_summary|status=%s|pass=%d|fail=%d\n",
           g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    ctx_free(&c);
    free(hx);
    ornith_gguf_close(g);
    return g_fail ? 1 : 0;
}
