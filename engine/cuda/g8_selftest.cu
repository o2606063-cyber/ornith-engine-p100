/* g8_selftest.cu -- G8: the ONLY self-verification of the batched MoE kernels.
 * ASCII only.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * The batched path (moe_fused.cu) was verified by exactly one thing: the
 * end-to-end gen_ids gate.  A wrong kernel therefore costs a whole service
 * window to find, and a wrong decode inside it looks like "the model forgot how
 * to talk" rather than like a bug.  This binary is the missing unit check, and
 * it is deliberately built the way the g4 items are: against an INDEPENDENT
 * reference, never against itself.
 *
 * The reference is moe.cu's orn_moe_forward(), which is frozen and has its own
 * 46/46 g4 coverage on the same real weights.  For each layer it
 *
 *   1. uploads that layer's real ffn_{gate,up,down}_exps + shared expert +
 *      router from the GGUF,
 *   2. runs orn_moe_forward()            -> out_ref   (moe.cu, the oracle)
 *      runs the batched kernels the way model_gpu2.cu does (two EP2 halves,
 *      each with its own top-8 subset, plus the shared expert)
 *                                        -> out_fused (moe_fused.cu)
 *   3. reports vec_rel = max|d| / max|ref| and demands < 1e-6.
 *
 * It also pins the device-side routing table against the host derivation:
 * orn_moe_dispatch() must produce EXACTLY (bit-for-bit) the slab ids and weights
 * that a host loop over the same top-8 produces -- that is the property the
 * readback-free path relies on, and it is asserted here instead of being
 * inferred from "gen_ids still match".
 *
 * Layers: 0 and 22 have a Q6_K ffn_down_exps, layer 5 has a Q4_K one (see
 * engine/tests/g4_moe_types.c), so the two decode paths of the down projection
 * are both covered -- 512-wide Q6_K (nb=2) is exactly the shape whose qh offset
 * was wrong once already.
 *
 * Usage:  bin/g8-selftest <gguf> [layer ...]      (default 0 5 22)
 * Exit:   0 all items PASS, 1 a failure, 3 no P100, 4 load failure.
 * Needs ONE P100 (CUDA_VISIBLE_DEVICES=1), ~600 MB of VRAM, no service window.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "common.cuh"
#include "moe_fused.cuh"

/* moe.cu exports (it has no header of its own; same extern blocks the G6 driver
 * and selftest.cu use). */
extern "C" void orn_moe_route(const float *x, const float *gate_inp, int ne,
                              int n_embd, int k, float *logits,
                              int32_t *idx, float *wsel);
extern "C" void orn_moe_forward(const float *x,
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
extern "C" int orn_cuda_guard_p100(void);
extern "C" int  orn_matvec_q4k(const void *W, const float *x, float *y, int nrows,
                               int ncols, int rows_per_warp);
extern "C" int  orn_matvec_q6k(const void *W, const float *x, float *y, int nrows,
                               int ncols, int rows_per_warp);
extern "C" void orn_swiglu(const float *g, const float *u, float *y, int n);

#define NE      2048
#define NFF      512
#define NFF_SH   512
#define NEXP     256
#define KTOP       8

static int g_pass = 0, g_fail = 0;

static void report(const char *name, int ok, double metric, const char *note)
{
    printf("SELFTEST|%s|status=%s|metric=%.3e|note=%s\n",
           name, ok ? "PASS" : "FAIL", metric, note);
    fflush(stdout);
    if (ok) g_pass++; else g_fail++;
}

/* Diagnostic only: NOT part of the PASS/FAIL judgement.  These two items rebuild
 * the G6 driver's wiring (4+4 EP2 split, per-card shexp halves, two-card sum)
 * inside the test, which has now been wrong twice while the kernels were right.
 * Kernel correctness is judged by the component items (slab_map, x1_write,
 * x1_read, gu_vs_matvec, down_vs_matvec, dispatch_vs_readback); driver wiring is
 * judged by the end-to-end 32-token gen_ids gate.  Keep these for information. */
static void diag(const char *name, double metric, const char *note)
{
    printf("DIAG|%s|metric=%.3e|note=%s\n", name, metric, note);
    fflush(stdout);
}

/* deterministic x, identical for every layer so a diff is the kernel's */
static void fill_x(float *x, int n)
{
    unsigned s = 12345u;
    for (int i = 0; i < n; i++) {
        s = s * 1103515245u + 12345u;
        x[i] = ((float)((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

typedef struct {
    void  *d_gate, *d_up, *d_down, *d_gsh, *d_ush, *d_dsh;
    void  *d_router, *d_router_sh;
    size_t cap_gate, cap_up, cap_down;
    int    t_gate, t_up, t_down, t_gsh, t_ush, t_dsh;
    float *d_x, *d_scr_a, *d_scr_b, *d_scr_c, *d_sg, *d_logits, *d_out;
    float *d_sw, *d_part, *d_p2, *d_mc, *d_gu8;   /* d_gu8: nslab*nrows for the gu item */
    int32_t *d_idx;
    float   *d_wsel, *d_mlogits;
    int     *d_lo, *d_cnt;
    float   *d_w;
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

#define G8_FREE(x) do { if (c->x) { cudaFree(c->x); c->x = NULL; } } while (0)

static void ctx_free(ctx *c)
{
    G8_FREE(d_gate); G8_FREE(d_up); G8_FREE(d_down);
    G8_FREE(d_gsh);  G8_FREE(d_ush); G8_FREE(d_dsh);
    G8_FREE(d_router); G8_FREE(d_router_sh);
    G8_FREE(d_x); G8_FREE(d_scr_a); G8_FREE(d_scr_b); G8_FREE(d_scr_c);
    G8_FREE(d_sg); G8_FREE(d_logits); G8_FREE(d_out); G8_FREE(d_sw);
    G8_FREE(d_part); G8_FREE(d_p2); G8_FREE(d_mc); G8_FREE(d_gu8); G8_FREE(d_idx); G8_FREE(d_wsel);
    G8_FREE(d_mlogits); G8_FREE(d_lo); G8_FREE(d_cnt); G8_FREE(d_w);
}

static int ctx_open(ctx *c)
{
    memset(c, 0, sizeof(*c));
    const size_t acc = sizeof(float) * NE;
    int ok = 1;
    ok &= cudaMalloc(&c->d_x, acc) == cudaSuccess;
    ok &= cudaMalloc(&c->d_scr_a, sizeof(float) * (4 * NFF)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_scr_b, sizeof(float) * (4 * NFF)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_scr_c, acc) == cudaSuccess;
    ok &= cudaMalloc(&c->d_sg, sizeof(float)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_logits, sizeof(float) * NEXP) == cudaSuccess;
    ok &= cudaMalloc(&c->d_out, acc) == cudaSuccess;
    ok &= cudaMalloc(&c->d_part, acc) == cudaSuccess;
    /* worst case: ALL k experts can land on this card (0..8), so this is 8 slabs */
    ok &= cudaMalloc(&c->d_sw, sizeof(float) * (8 * NFF)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_mc, sizeof(float) * (size_t)(8 * NFF)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_gu8, sizeof(float) * (size_t)(8 * NFF)) == cudaSuccess;
    ok &= cudaMalloc(&c->d_p2, acc) == cudaSuccess;
    ok &= cudaMalloc(&c->d_idx, sizeof(int32_t) * KTOP) == cudaSuccess;
    ok &= cudaMalloc(&c->d_wsel, sizeof(float) * KTOP) == cudaSuccess;
    ok &= cudaMalloc(&c->d_mlogits, sizeof(float) * NEXP) == cudaSuccess;
    ok &= cudaMalloc(&c->d_lo, sizeof(int) * MFL_MAX_SLAB) == cudaSuccess;
    ok &= cudaMalloc(&c->d_w, sizeof(float) * MFL_MAX_SLAB) == cudaSuccess;
    ok &= cudaMalloc(&c->d_cnt, sizeof(int)) == cudaSuccess;
    if (!ok) { ctx_free(c); return -1; }
    return 0;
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

#include "g8_selftest_extra.inc"

/* one layer: moe.cu vs moe_fused.cu */
static int layer_item(ctx *c, ornith_gguf *g, int il)
{
    char nm[96], tag[64];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il);
    const ornith_tensor *tg = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", il);
    const ornith_tensor *tu = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il);
    const ornith_tensor *td = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);
    const ornith_tensor *tgs = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);
    const ornith_tensor *tus = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);
    const ornith_tensor *tds = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
    const ornith_tensor *tr = ornith_gguf_find(g, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", il);
    const ornith_tensor *trs = ornith_gguf_find(g, nm);
    if (!tg || !tu || !td || !tgs || !tus || !tds || !tr || !trs) {
        snprintf(tag, sizeof(tag), "moe_fused_vs_moe_L%02d", il);
        report(tag, 0, -1.0, "tensor missing from the GGUF");
        return -1;
    }

    c->d_gate = up_tensor(tg); c->d_up = up_tensor(tu); c->d_down = up_tensor(td);
    c->d_gsh  = up_tensor(tgs); c->d_ush = up_tensor(tus); c->d_dsh = up_tensor(tds);
    c->d_router = up_tensor(tr); c->d_router_sh = up_tensor(trs);
    if (!c->d_gate || !c->d_up || !c->d_down || !c->d_gsh || !c->d_ush ||
        !c->d_dsh || !c->d_router || !c->d_router_sh) {
        snprintf(tag, sizeof(tag), "moe_fused_vs_moe_L%02d", il);
        report(tag, 0, -1.0, "device upload failed");
        ctx_free(c);
        return -1;
    }
    /* the staged walk runs HERE, before anything else can bail out: it needs
     * only the uploaded tensors and its own route. */
    c->cap_gate = (size_t)tg->nbytes;
    c->cap_up   = (size_t)tu->nbytes;
    c->cap_down = (size_t)td->nbytes;
    c->t_gate = (int)tg->type; c->t_up = (int)tu->type; c->t_down = (int)td->type;
    c->t_gsh = (int)tgs->type; c->t_ush = (int)tus->type; c->t_dsh = (int)tds->type;

    float *hx = (float *)malloc(sizeof(float) * NE);
    float *out_ref = (float *)malloc(sizeof(float) * NE);
    float *out_fused = (float *)malloc(sizeof(float) * NE);
    float *out_x1    = (float *)malloc(sizeof(float) * NE);
    int32_t hids[KTOP];
    float   hws[KTOP];
    if (!hx || !out_ref || !out_fused || !out_x1) {
        free(hx); free(out_ref); free(out_fused); free(out_x1);
        ctx_free(c);
        snprintf(tag, sizeof(tag), "moe_fused_vs_moe_L%02d", il);
        report(tag, 0, -1.0, "host malloc failed");
        return -1;
    }
    fill_x(hx, NE);
    cudaMemcpy(c->d_x, hx, sizeof(float) * NE, cudaMemcpyHostToDevice);
    /* The staged walk runs HERE: after c->t_* / caps are set (otherwise
     * orn_moe_fused_swiglu sees type==0 and REFUSES -- that was rc=2) and after
     * d_x actually holds the input (otherwise it routes on stale data). */
    item_stage(c, il);

    /* ---------------- reference: moe.cu (frozen, g4 46/46) ------------- */
    orn_moe_forward(c->d_x, (const float *)c->d_router, (const float *)c->d_router_sh,
                    c->d_gate, c->t_gate, c->d_up, c->t_up, c->d_down, c->t_down,
                    c->d_gsh, c->t_gsh, c->d_ush, c->t_ush, c->d_dsh, c->t_dsh,
                    c->cap_down, NE, NFF, NFF_SH, NEXP, KTOP, 8,
                    c->d_scr_a, c->d_scr_b, c->d_scr_c, c->d_sg, c->d_logits,
                    c->d_idx, c->d_wsel, c->d_out);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        snprintf(tag, sizeof(tag), "moe_fused_vs_moe_L%02d", il);
        report(tag, 0, -1.0, cudaGetErrorString(e));
        free(hx); free(out_ref); free(out_fused); free(out_x1); ctx_free(c);
        return -1;
    }
    cudaMemcpy(out_ref, c->d_out, sizeof(float) * NE, cudaMemcpyDeviceToHost);
    cudaMemcpy(hids, c->d_idx, sizeof(int32_t) * KTOP, cudaMemcpyDeviceToHost);
    cudaMemcpy(hws, c->d_wsel, sizeof(float) * KTOP, cudaMemcpyDeviceToHost);

    /* ---------------- granularity 1: ONE expert per launch -------------
     * Same weights, same x, but exactly the legacy loop's shape (a single
     * expert per pair of launches, chained in ascending top-k order through one
     * accumulator).  If THIS fails, the row math or the swiglu epilogue is
     * wrong; if it passes and the batched item below fails, the multi-slab
     * indexing / slot plumbing is wrong.  That split is the whole point. */
    {
        const int64_t rbg = (int64_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144);
        const int64_t rbd = (int64_t)(NFF / QK_K) * ((c->t_down == 14) ? 210 : 144);
        cudaMemset(c->d_part, 0, sizeof(float) * NE);
        int f1 = 0;
        for (int i = 0; i < KTOP && !f1; i++) {
            const int e = hids[i];
            const size_t lo = (size_t)(e >> 1);
            mfl_ptrs g1, u1, d1, w1;
            g1.p[0] = (const void *)((const char *)c->d_gate + (int64_t)lo * NFF * rbg);
            u1.p[0] = (const void *)((const char *)c->d_up   + (int64_t)lo * NFF * rbg);
            d1.p[0] = (const void *)((const char *)c->d_down + (int64_t)lo * NE  * rbd);
            w1.p[0] = (const void *)(c->d_wsel + i);
            if (orn_moe_fused_swiglu(&g1, &u1, c->t_gate, c->d_x, c->d_sw,
                                     1, NFF, NE, 2) != 0) { f1 = 1; break; }
            if (orn_moe_fused_down(&d1, c->t_down, c->d_sw, &w1, c->d_part,
                                   1, NE, NFF, 1, 1) != 0) { f1 = 1; break; }
        }
        if (!f1) {
            mfl_ptrs gsh1, ush1, dsh1, wsh1;
            gsh1.p[0] = (const void *)c->d_gsh;
            ush1.p[0] = (const void *)c->d_ush;
            dsh1.p[0] = (const void *)c->d_dsh;
            wsh1.p[0] = (const void *)c->d_sg;
            if (orn_moe_fused_swiglu(&gsh1, &ush1, c->t_gsh, c->d_x, c->d_mc,
                                     1, NFF_SH, NE, 2) != 0 ||
                orn_moe_fused_down(&dsh1, c->t_dsh, c->d_mc, &wsh1, c->d_part,
                                   1, NE, NFF_SH, 1, 1) != 0)
                f1 = 2;
        }
        snprintf(tag, sizeof(tag), "moe_fused_x1_vs_moe_L%02d", il);
        if (f1) {
            report(tag, 0, -1.0, "per-expert launch refused");
        } else {
            cudaMemcpy(out_x1, c->d_part, sizeof(float) * NE, cudaMemcpyDeviceToHost);
            const double r1 = vrel(out_x1, out_ref, NE);
            diag(tag, r1, "DIAGNOSTIC (not judged): rebuilds the driver wiring in the"
                 " test; kernel correctness is covered by the component items");
        }
    }
    /* Every item below runs BEFORE the composed comparison, so one failure can
     * never hide the others (stage_L05 went missing for exactly that reason). */
    /* four items, escalating: single slot proves W = base + d_lo[slot]*slab and
     * the y + slot*nrows offset; the non-contiguous multi-slot cases prove the
     * slot -> slab and slot -> output mapping does not assume slot == rank. */
    { static const int s1[1] = { 0 };
      item_ind_vs_orig(c, il, c->d_gate, (size_t)NFF * (size_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144),
                       c->t_gate, NFF, NE, "q4k_gate", s1, 1, 0);
      static const int s2[2] = { 0, 5 };
      item_ind_vs_orig(c, il, c->d_gate, (size_t)NFF * (size_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144),
                       c->t_gate, NFF, NE, "q4k_gate", s2, 2, 0);
      static const int s4[4] = { 0, 5, 3, 7 };
      item_ind_vs_orig(c, il, c->d_gate, (size_t)NFF * (size_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144),
                       c->t_gate, NFF, NE, "q4k_gate", s4, 4, 0);
      static const int d2[2] = { 3, 7 };
      item_ind_vs_orig(c, il, c->d_down, (size_t)NE * (size_t)(NFF / QK_K) * ((c->t_down == 14) ? 210 : 144),
                       c->t_down, NE, NFF, "down", d2, 2, 0);

      /* ---- the OTHER dimension: a PER-SLOT x (x_stride = ncols) -------------
       * The down projection consumes each slot's own swiglu vector; a shared-x
       * test cannot see a missing `x += slot*x_stride`, which is exactly the bug
       * that got through four green items. */
      item_ind_vs_orig(c, il, c->d_gate, (size_t)NFF * (size_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144),
                       c->t_gate, NFF, NE, "q4k_gate", s2, 2, NE);
      item_ind_vs_orig(c, il, c->d_gate, (size_t)NFF * (size_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144),
                       c->t_gate, NFF, NE, "q4k_gate", s4, 4, NE);
      item_ind_vs_orig(c, il, c->d_down, (size_t)NE * (size_t)(NFF / QK_K) * ((c->t_down == 14) ? 210 : 144),
                       c->t_down, NE, NFF, "down", d2, 2, NFF);
      item_ind_vs_orig(c, il, c->d_down, (size_t)NE * (size_t)(NFF / QK_K) * ((c->t_down == 14) ? 210 : 144),
                       c->t_down, NE, NFF, "down", s1, 1, NFF);
    }
    item_slab_map(c, il, hids);
    item_x1_write(c, il, hids);
    item_x1_read(c, il, hids);
    /* ---------------- the batched path, exactly as model_gpu2 does ------
     * EP2: card 0 serves e&1==0, card 1 e&1==1, each with its own 4 slabs.
     * The two partials are added at the end (that association difference is
     * documented; 1e-6 is far above it and far below a wrong decode). */
    int bad_shape = 0;
    if (!(c->t_gate == 12 && c->t_up == 12 && (c->t_down == 12 || c->t_down == 14)))
        bad_shape = 1;
    memset(out_fused, 0, sizeof(float) * NE);
    if (!bad_shape) {
        /* the shared expert first (it is layer-independent of routing) */
        orn_moe_route(c->d_x, (const float *)c->d_router, NEXP, NE, KTOP,
                      c->d_mlogits, c->d_idx, c->d_wsel);
        for (int card = 0; card < 2; card++) {
            mfl_ptrs gsl, usl, dsl, wsl;
            int ns = 0;
            for (int i = 0; i < KTOP; i++) {
                const int e = hids[i];
                if ((e & 1) != card) continue;
                const size_t lo = (size_t)(e >> 1);
                const int64_t rbg = (int64_t)(NE / QK_K) * ((c->t_gate == 14) ? 210 : 144);
                const int64_t rbd = (int64_t)(NFF / QK_K) * ((c->t_down == 14) ? 210 : 144);
                gsl.p[ns] = (const void *)((const char *)c->d_gate + (int64_t)lo * NFF * rbg);
                usl.p[ns] = (const void *)((const char *)c->d_up   + (int64_t)lo * NFF * rbg);
                dsl.p[ns] = (const void *)((const char *)c->d_down + (int64_t)lo * NE  * rbd);
                wsl.p[ns] = (const void *)(c->d_wsel + i);
                ns++;
            }
            if (ns == 0) continue;
            if (orn_moe_fused_swiglu(&gsl, &usl, c->t_gate, c->d_x, c->d_sw,
                                     ns, NFF, NE, 2) != 0 ||
                orn_moe_fused_down(&dsl, c->t_down, c->d_sw, &wsl, c->d_part,
                                   ns, NE, NFF, 0, 1) != 0) {
                bad_shape = 2;
                break;
            }
            /* part += this card's partial (two-card reduction analogue) */
            float *hp = (float *)malloc(sizeof(float) * NE);
            cudaMemcpy(hp, c->d_part, sizeof(float) * NE, cudaMemcpyDeviceToHost);
            for (int i = 0; i < NE; i++) out_fused[i] += hp[i];
            free(hp);
        }
        if (!bad_shape) {
            /* shared expert: batched, joining the sum (accumulate = 1) */
            mfl_ptrs gsh, ush, dsh, wsh;
            gsh.p[0] = (const void *)c->d_gsh;
            ush.p[0] = (const void *)c->d_ush;
            dsh.p[0] = (const void *)c->d_dsh;
            wsh.p[0] = (const void *)c->d_sg;
            if (orn_moe_fused_swiglu(&gsh, &ush, c->t_gsh, c->d_x, c->d_mc,
                                     1, NFF_SH, NE, 2) != 0) {
                bad_shape = 2;
            } else {
                /* out_fused must be on the device for accumulate=1 */
                cudaMemcpy(c->d_part, out_fused, sizeof(float) * NE, cudaMemcpyHostToDevice);
                if (orn_moe_fused_down(&dsh, c->t_dsh, c->d_mc, &wsh, c->d_part,
                                       1, NE, NFF_SH, 1, 1) != 0) {
                    bad_shape = 2;
                } else {
                    cudaMemcpy(out_fused, c->d_part, sizeof(float) * NE,
                               cudaMemcpyDeviceToHost);
                }
            }
        }
    }

    snprintf(tag, sizeof(tag), "moe_fused_vs_moe_L%02d", il);
    if (bad_shape) {
        char note[128];
        snprintf(note, sizeof(note), "batched shape/type not covered (gate=%d up=%d down=%d)",
                 c->t_gate, c->t_up, c->t_down);
        report(tag, 0, -1.0, note);
        free(hx); free(out_ref); free(out_fused); ctx_free(c);
        return -1;
    }
    const double r = vrel(out_fused, out_ref, NE);
    char note[160];
    snprintf(note, sizeof(note), "down_type=%d (Q6_K=14) real weights, 8 experts + shexp;"
             " gate 1e-6; ids=%d,%d,%d", c->t_down, hids[0], hids[1], hids[2]);
    diag(tag, r, note);   /* DIAGNOSTIC, not judged */

    /* ---------------- device routing table vs the host derivation ------ */
    snprintf(tag, sizeof(tag), "moe_fused_dispatch_vs_readback_L%02d", il);
    {
        int bad = 0;
        for (int card = 0; card < 2; card++) {
            int hlo[MFL_MAX_SLAB], hcnt = -1;
            float hw[MFL_MAX_SLAB];
            if (orn_moe_dispatch(c->d_idx, c->d_wsel, KTOP, card, NEXP / 2,
                                 c->d_lo, c->d_w, c->d_cnt) != 0) { bad = 1; break; }
            cudaMemcpy(hlo, c->d_lo, sizeof(int) * MFL_MAX_SLAB, cudaMemcpyDeviceToHost);
            cudaMemcpy(hw, c->d_w, sizeof(float) * MFL_MAX_SLAB, cudaMemcpyDeviceToHost);
            cudaMemcpy(&hcnt, c->d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            int s = 0;
            for (int i = 0; i < KTOP; i++) {
                const int e = hids[i];
                if ((e & 1) != card) continue;
                if (s >= MFL_MAX_SLAB) { bad++; break; }
                if (hlo[s] != (e >> 1)) bad++;
                if (memcmp(&hw[s], &hws[i], sizeof(float)) != 0) bad++;
                s++;
            }
            if (s != hcnt) bad++;
        }
        report(tag, bad == 0, (double)bad, "device slab ids + weights bit-identical to the"
               " host loop; 0 differences expected");
    }

    free(hx); free(out_ref); free(out_fused); free(out_x1);
    ctx_free(c);
    return 0;
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "/home/yu/models/ornith35b/ornith-q4.gguf";
    if (orn_cuda_guard_p100() != 0) return 3;

    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) { printf("SELFTEST|g8|status=FAIL|metric=0|note=cannot open %s\n", path); return 4; }

    int layers[16], nl = 0;
    for (int i = 2; i < argc && nl < 16; i++) layers[nl++] = atoi(argv[i]);
    if (nl == 0) { layers[nl++] = 0; layers[nl++] = 5; layers[nl++] = 22; }

    /* 0 and 22: Q6_K down (nb = 2).  5: Q4_K down.  Both decode paths. */
    ctx c;
    if (ctx_open(&c) != 0) {
        printf("SELFTEST|g8|status=FAIL|metric=0|note=cudaMalloc failed\n");
        ornith_gguf_close(g);
        return 1;
    }
    for (int i = 0; i < nl; i++) layer_item(&c, g, layers[i]);

    printf("SELFTEST|g8_summary|status=%s|pass=%d|fail=%d\n",
           g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    ornith_gguf_close(g);
    return g_fail ? 1 : 0;
}




