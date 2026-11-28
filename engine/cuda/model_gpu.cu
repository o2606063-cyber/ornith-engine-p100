/* model_gpu.cu -- G5: whole-model decode driver for P100 / sm_60.  ASCII only.
 *
 * See model_gpu.cuh for the contract (residual structure, layer-type set,
 * weight residency, return codes).  This file only schedules:
 *
 *   embd gather -> 40 x { attn_norm, sublayer, residual, post_norm, MoE,
 *                          residual } -> output_norm -> LM head
 *
 * Every call into the four sub-layer TUs is checked:
 *   - orn_attn_layer_decode  returns a negative step code  -> propagated as -4
 *   - orn_deltanet_token     returns void                  -> cudaGetLastError()
 *   - orn_moe_forward        returns void                  -> cudaGetLastError()
 *   - orn_matvec_q4k/q6k     return int (0 launched / -1 not launched) -> -7/-8
 * A void sub-layer that silently refused to launch (no instantiation, no P100)
 * is exactly how a stale/unwritten activation buffer used to reach the LM head,
 * so the last-error probe is not decoration.
 *
 * Hard constraints honoured here:
 *   - no weight tensor is ever fully resident (21.7 GB model, 16 GB card);
 *     one reused per-layer arena of ~0.5 GB is filled with cudaMemcpy from the
 *     mmap'ed GGUF.  Only the LM head and the F32 norm vectors stay resident.
 *   - fp32 activations end to end, two residuals per layer, no half2.
 *   - the device guard (Tesla P100, compute 6.0) is the CLI's first act.
 */

#include <stdarg.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "common.cuh"          /* G1 API + block layouts                      */
#include "attn.cuh"            /* G2 API                                      */
#include "deltanet.cuh"        /* G3 API                                      */
#include "model_gpu.cuh"       /* G5 API                                      */

/* ---------------------------------------------------------------- externals
 * moe.cu has no header of its own (G4 landed after common.cuh was frozen), so
 * the signatures are repeated here VERBATIM from moe.cu.  expert_cap_bytes is
 * the argument that changed last; if moe.cu changes again this block must
 * change with it or the call silently miscompiles on the argument list. */
extern "C" void orn_moe_forward(const float *x,
                                const float *gate_inp, const float *gate_inp_shexp,
                                const void *gate_exps, int gate_exps_type,
                                const void *up_exps,   int up_exps_type,
                                const void *down_exps, int down_exps_type,
                                const void *gate_sh,   int gate_sh_type,
                                const void *up_sh,     int up_sh_type,
                                const void *down_sh,   int down_sh_type,
                                size_t expert_cap_bytes,
                                int n_embd, int n_ff, int n_ff_sh, int ne, int k,
                                int rpw,
                                float *scratch_a, float *scratch_b, float *scratch_c,
                                float *scratch_sg, float *logits,
                                int32_t *idx, float *wsel, float *out);
extern "C" void orn_moe_route(const float *x, const float *gate_inp, int ne,
                              int n_embd, int k, float *logits, int32_t *idx,
                              float *wsel);
/* moe.cu also owns the P100 guard (selftest.cu has a private copy). */
extern "C" int orn_cuda_guard_p100(void);

/* --------------------------------------------------------------- utilities */

static double g5_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static size_t g5_align16(size_t n) { return (n + 15u) & ~(size_t)15u; }

/* Device bytes of one row of a quantized matrix that is `ncols` weights wide.
 * Agrees with common.cuh's block sizes (Q4_K 144 B / 256 w, Q6_K 210 B / 256 w).
 * Only ever used for token_embd (ncols = 2048) and for the expert slab
 * geometry of ffn_*_exps (2048 and 512 -> 8 and 2 blocks).  ssm_alpha /
 * ssm_beta are [2048, 32] Q4_K, i.e. ONE 256-wide block per 32-value row; the
 * driver never recomputes their size from the shape, it takes t->nbytes. */
static size_t g5_row_bytes(int type, int ncols)
{
    const int nb = (ncols + QK_K - 1) / QK_K;
    switch (type) {
        case 12: return (size_t)nb * 144u;   /* Q4_K */
        case 14: return (size_t)nb * 210u;   /* Q6_K */
        case 1:  return (size_t)ncols * 2u;  /* F16  */
        case 0:  return (size_t)ncols * 4u;  /* F32  */
        default: return 0;
    }
}

/* Byte stride of one expert-slab row.  DELIBERATELY identical to moe.cu's
 * row_bytes_typed() (it divides by QK_K without rounding) instead of the
 * ceiling form above: the sparse copy in this file must land every byte exactly
 * where the MoE's gather expects it, so the two formulas have to agree.
 * For the widths that occur here (2048 -> 8 blocks, 512 -> 2 blocks) both forms
 * give the same answer; keeping a single shared definition removes the risk. */
static size_t g5_expert_row_bytes(int type, int ncols)
{
    switch (type) {
        case 12: return (size_t)(ncols / QK_K) * 144u;   /* Q4_K */
        case 14: return (size_t)(ncols / QK_K) * 210u;   /* Q6_K */
        case 1:  return (size_t)ncols * 2u;              /* F16  */
        case 0:  return (size_t)ncols * 4u;              /* F32  */
        default: return 0;
    }
}

/* --------------------------------------------------------- layer type table
 * 01-compute-graph.md s1: full attention on 3,7,11,...,39 (10 layers), delta-net
 * on the other 30.  The set is spelled out rather than derived, then
 * cross-checked against (L+1)%4==0 at open time, so a wrong edge shows up as a
 * loud line instead of a mis-typed layer. */
static int g5_is_full_attn(int il)
{
    switch (il) {
        case  3: case  7: case 11: case 15: case 19:
        case 23: case 27: case 31: case 35: case 39:
            return 1;
        default:
            return 0;
    }
}

static int g5_type_table_mismatches(int n_layer)
{
    int bad = 0;
    for (int il = 0; il < n_layer; il++) {
        const int by_interval = ((il + 1) % 4 == 0) ? 1 : 0;
        if (by_interval != g5_is_full_attn(il)) {
            fprintf(stderr, "g5: layer-type mismatch at L%02d: table=%d interval=%d\n",
                    il, g5_is_full_attn(il), by_interval);
            bad++;
        }
    }
    return bad;
}

/* ------------------------------------------------------------ staging plan
 * One arena, reused for every layer.  Each tensor a layer needs gets a fixed
 * 16-byte aligned slot; the plan is built once at open (per layer, so dtype
 * variants are sized right) and the arena is the maximum over all layers.
 *
 * The three expert tensors reserve their FULL size even in sparse mode: the MoE
 * gathers expert e at base + e*rows_per_expert*row_bytes, so the slot must have
 * the tensor's real extent.  Sparse mode only changes what is copied into it. */
enum {
    SL_QKV, SL_GATE, SL_BETA, SL_ALPHA, SL_OUT,        /* delta-net projections */
    SL_CONV, SL_SSM_A, SL_DT_BIAS, SL_SSM_NORM,        /* delta-net F32 vectors */
    SL_WQ, SL_WK, SL_WV, SL_WO, SL_QNORM, SL_KNORM,    /* full attention        */
    SL_ANORM, SL_PNORM,                                /* both templates        */
    SL_GINP, SL_GINP_SH, SL_GE, SL_UE, SL_DE,          /* MoE router + experts  */
    SL_GSH, SL_USH, SL_DSH,                            /* MoE shared expert     */
    SL_N
};

static const char *const g5_slot_name[SL_N] = {
    "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out",
    "ssm_conv1d", "ssm_a", "ssm_dt_bias", "ssm_norm",
    "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
    "attn_norm", "post_attention_norm",
    "ffn_gate_inp", "ffn_gate_inp_shexp", "ffn_gate_exps", "ffn_up_exps",
    "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"
};

typedef struct {
    size_t off[SL_N];   /* byte offset inside the arena (0 when absent) */
    int    has[SL_N];
    size_t bytes;       /* arena bytes this layer needs                */
    size_t expert_cap;  /* capacity of EACH of the three expert slots  */
} g5_plan;

typedef struct {
    const ornith_tensor *t[SL_N];   /* NULL when the layer has no such slot */
    int                  type[SL_N];
} g5_tset;

/* size_override > 0 reserves that many bytes instead of t->nbytes (used to give
 * the three expert slots one common capacity, see g5_build_plan). */
static void g5_plan_put_sized(g5_plan *p, g5_tset *s, int slot,
                              const ornith_tensor *t, size_t size_override)
{
    s->t[slot] = t;
    s->type[slot] = t ? (int)t->type : -1;
    if (!t || !t->data || t->nbytes <= 0) {
        p->has[slot] = 0;
        p->off[slot] = 0;
        return;
    }
    const size_t want = size_override > (size_t)t->nbytes ? size_override
                                                         : (size_t)t->nbytes;
    p->off[slot] = g5_align16(p->bytes);
    p->bytes     = p->off[slot] + want;
    p->has[slot] = 1;
}

static void g5_plan_put(g5_plan *p, g5_tset *s, int slot, const ornith_tensor *t)
{
    g5_plan_put_sized(p, s, slot, t, 0);
}

/* Builds the tset + plan for layer `il`.  Returns 0, or -1 when a required
 * tensor is missing from the GGUF index. */
static int g5_build_plan(const ornith_model *m, int il, g5_plan *p, g5_tset *s)
{
    const ornith_layer *L = &m->layers[il];
    memset(p, 0, sizeof(*p));
    memset(s, 0, sizeof(*s));

    g5_plan_put(p, s, SL_ANORM, L->attn_norm);
    g5_plan_put(p, s, SL_PNORM, L->post_attention_norm);

    if (L->is_full_attention) {
        g5_plan_put(p, s, SL_WQ,    L->attn_q);
        g5_plan_put(p, s, SL_WK,    L->attn_k);
        g5_plan_put(p, s, SL_WV,    L->attn_v);
        g5_plan_put(p, s, SL_WO,    L->attn_output);
        g5_plan_put(p, s, SL_QNORM, L->attn_q_norm);
        g5_plan_put(p, s, SL_KNORM, L->attn_k_norm);
    } else {
        g5_plan_put(p, s, SL_QKV,      L->attn_qkv);
        g5_plan_put(p, s, SL_GATE,     L->attn_gate);
        g5_plan_put(p, s, SL_BETA,     L->ssm_beta);
        g5_plan_put(p, s, SL_ALPHA,    L->ssm_alpha);
        g5_plan_put(p, s, SL_OUT,      L->ssm_out);
        g5_plan_put(p, s, SL_CONV,     L->ssm_conv1d);
        g5_plan_put(p, s, SL_SSM_A,    L->ssm_a);
        g5_plan_put(p, s, SL_DT_BIAS,  L->ssm_dt_bias);
        g5_plan_put(p, s, SL_SSM_NORM, L->ssm_norm);
    }

    g5_plan_put(p, s, SL_GINP,    L->ffn_gate_inp);
    g5_plan_put(p, s, SL_GINP_SH, L->ffn_gate_inp_shexp);

    /* ---- the three expert slabs ------------------------------------------
     * They are NOT the same size, and the type is per layer:
     *   ffn_gate_exps / ffn_up_exps  [2048,512,256]  Q4_K here  -> 150,994,944 B
     *   ffn_down_exps                [512,2048,256]  Q4_K on 20 layers
     *                                                Q6_K on 21 layers
     *                                              -> 150,994,944 / 220,200,960 B
     * (row stride: gate/up 1152 B x 512 x 256; down 288 B or 420 B x 2048 x 256.)
     *
     * orn_moe_forward takes ONE expert_cap_bytes for all three buffers, so the
     * three slots must share one capacity: the maximum of their real sizes.
     * Passing gate's size for a Q6_K-down layer made moe.cu's slab_bounds check
     * reject every expert id >= 176 and skip it (found on the first GPU run:
     * INFO|moe_stage_fail|stage=slab_bounds|expert_slot=4|id=193|cap=150994944).
     * Over-reserving costs 66 MiB per slot on the Q6_K-down layers and removes
     * the whole class of bug. */
    {
        size_t ecap = 0;
        const ornith_tensor *ex[3] = { L->ffn_gate_exps, L->ffn_up_exps, L->ffn_down_exps };
        for (int i = 0; i < 3; i++)
            if (ex[i] && ex[i]->nbytes > (int64_t)ecap) ecap = (size_t)ex[i]->nbytes;
        p->expert_cap = ecap;
        g5_plan_put_sized(p, s, SL_GE, L->ffn_gate_exps, ecap);
        g5_plan_put_sized(p, s, SL_UE, L->ffn_up_exps,   ecap);
        g5_plan_put_sized(p, s, SL_DE, L->ffn_down_exps, ecap);
    }

    g5_plan_put(p, s, SL_GSH,     L->ffn_gate_shexp);
    g5_plan_put(p, s, SL_USH,     L->ffn_up_shexp);
    g5_plan_put(p, s, SL_DSH,     L->ffn_down_shexp);

    /* required slots for this template */
    static const int common_slots[] = {
        SL_ANORM, SL_PNORM, SL_GINP, SL_GINP_SH, SL_GE, SL_UE, SL_DE,
        SL_GSH, SL_USH, SL_DSH
    };
    static const int linear_slots[] = {
        SL_QKV, SL_GATE, SL_BETA, SL_ALPHA, SL_OUT, SL_CONV, SL_SSM_A,
        SL_DT_BIAS, SL_SSM_NORM
    };
    static const int full_slots[] = {
        SL_WQ, SL_WK, SL_WV, SL_WO, SL_QNORM, SL_KNORM
    };
    for (unsigned k = 0; k < sizeof(common_slots) / sizeof(common_slots[0]); k++) {
        const int sl = common_slots[k];
        if (!p->has[sl]) {
            fprintf(stderr, "g5: L%02d missing tensor %s\n", il, g5_slot_name[sl]);
            return -1;
        }
    }
    if (L->is_full_attention) {
        for (unsigned k = 0; k < sizeof(full_slots) / sizeof(full_slots[0]); k++) {
            const int sl = full_slots[k];
            if (!p->has[sl]) {
                fprintf(stderr, "g5: L%02d missing tensor %s\n", il, g5_slot_name[sl]);
                return -1;
            }
        }
    } else {
        for (unsigned k = 0; k < sizeof(linear_slots) / sizeof(linear_slots[0]); k++) {
            const int sl = linear_slots[k];
            if (!p->has[sl]) {
                fprintf(stderr, "g5: L%02d missing tensor %s\n", il, g5_slot_name[sl]);
                return -1;
            }
        }
    }

    /* ---- expert-capacity audit ------------------------------------------
     * The largest slab the MoE can gather is expert (n_expert-1) of each tensor,
     * and its must fit inside the (common) capacity, computed with that
     * tensor's OWN type and width.  This is the check that the first GPU run
     * needed: a Q6_K ffn_down_exps slab is 220,200,960 B, and a capacity copied
     * from the Q4_K gate tensor silently rejected it.  Refusing to open is much
     * kinder than an INFO line in the middle of a token. */
    {
        const int nex = m->hp.n_expert;
        const ornith_tensor *ex[3] = { L->ffn_gate_exps, L->ffn_up_exps, L->ffn_down_exps };
        const int rows[3] = { m->hp.n_ff_exp, m->hp.n_ff_exp, m->hp.n_embd };
        const int cols[3] = { m->hp.n_embd,   m->hp.n_embd,   m->hp.n_ff_exp };
        for (int i = 0; i < 3; i++) {
            const size_t rb = g5_expert_row_bytes((int)ex[i]->type, cols[i]);
            const size_t need = (size_t)nex * (size_t)rows[i] * rb;
            if (rb == 0 || need > p->expert_cap) {
                fprintf(stderr, "g5: L%02d expert slot %s: needs %zu B "
                                "(type=%d rows=%d cols=%d) but expert_cap=%zu\n",
                        il, g5_slot_name[i == 0 ? SL_GE : (i == 1 ? SL_UE : SL_DE)],
                        need, (int)ex[i]->type, rows[i], cols[i], p->expert_cap);
                return -1;
            }
        }
    }
    return 0;
}

/* --------------------------------------------------------------- the model */

struct orn_gpu_model {
    const ornith_model *m;
    ornith_hparams     hp;
    orn_gpu_opt        opt;

    /* per-layer staging arena (reused) */
    void      *d_stage;
    size_t     stage_bytes;
    g5_plan    plan[ORNITH_MAX_LAYERS];
    g5_tset    tset[ORNITH_MAX_LAYERS];

    /* resident weights */
    void      *d_output;       /* output.weight (Q6_K), read every token      */
    float     *d_output_norm;  /* [n_embd] F32                                */
    void      *d_embd_row;     /* one quantized token_embd row                */

    /* activations */
    float     *d_x;            /* residual stream                             */
    float     *d_hn;           /* attn_norm output                            */
    float     *d_att;          /* sublayer output, before residual 1          */
    float     *d_pn;           /* post_attention_norm output (MoE input)      */
    float     *d_moe;          /* MoE output, before residual 2               */
    float     *d_fn;           /* output_norm output                          */
    float     *d_logits;

    /* MoE scratch (see orn_moe_forward's contract) */
    float     *d_moe_a, *d_moe_b, *d_moe_c, *d_moe_sg, *d_moe_logits;
    int32_t   *d_moe_idx;
    float     *d_moe_wsel;

    /* delta-net per-layer cache + scratch */
    float     *d_dn_state;     /* [n_dn][v_heads][hd][hd] fp32 */
    float     *d_dn_conv;      /* [n_dn][conv_k-1][conv_dim]  */
    float     *d_dn_scratch;
    int        dn_slot[ORNITH_MAX_LAYERS];
    orn_dn_cfg dn_cfg;

    /* full attention */
    void               *kv;
    struct orn_attn_ws *ws;
    float               inv_freq[64];

    /* host side dump */
    char       dump_dir[480];
    int        dump_on;
    float     *h_prev, *h_att, *h_moe, *h_tmp;
    int64_t    dump_rows;
    double     dump_max_err;

    int32_t    n_used;
    char       last_err[512];
    size_t     vram;

    /* PCIe accounting: how many bytes and how many cudaMemcpy calls did the
     * last token / the whole run cost?  The effective bandwidth
     * (bytes / upload seconds) is the number that decides whether the upload
     * path is worth optimising at all before G6. */
    unsigned long long up_bytes_tok, up_calls_tok;   /* last token   */
    unsigned long long up_bytes_all, up_calls_all;   /* whole run    */
    double     sum_wall, sum_upload, sum_attn, sum_moe, sum_tail;
    int        n_steps;
};

void orn_gpu_opt_init(orn_gpu_opt *o)
{
    if (!o) return;
    memset(o, 0, sizeof(*o));
    o->n_ctx = 0;
    o->sparse_moe = 0;
    o->rpw = 8;
    o->kv_f16 = 0;
    o->verbose = 0;
    o->dump_dir = NULL;
}

int orn_gpu_device_guard(void)
{
    return orn_cuda_guard_p100();
}

static void g5_err(orn_gpu_model *g, int code, const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    snprintf(g->last_err, sizeof(g->last_err), "[%d] %s", code, buf);
    fprintf(stderr, "G5_ERR|code=%d|%s\n", code, buf);
    fflush(stderr);
}

/* --------------------------------------------------------------- dump (G0)
 * Same contract as engine/src/forward.c: <dir>/<tag>.f32 raw fp32 LE row-major
 * plus manifest.jsonl, one row per tag = the newest token (each file is
 * rewritten per token, so the last write wins; no --dump-all-tokens here).
 * Only files named <tag>.f32 may appear in the directory, otherwise
 * engine/tests/check_dump.py flags a stray file. */

static int g5_dump_raw(orn_gpu_model *g, const char *tag, const float *host,
                       int64_t rows, int64_t cols)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.f32", g->dump_dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) { g5_err(g, -9, "cannot open %s", path); return -1; }
    const size_t n = (size_t)(rows * cols);
    if (fwrite(host, sizeof(float), n, f) != n) {
        g5_err(g, -9, "short write on %s", path);
        fclose(f);
        return -1;
    }
    if (fclose(f) != 0) { g5_err(g, -9, "close failed on %s", path); return -1; }
    return 0;
}

/* device -> host only (no file), used to mirror an activation for the identity
 * self-check */
static int g5_fetch(orn_gpu_model *g, float *host, const float *dev, size_t n,
                    const char *what)
{
    const cudaError_t e = cudaMemcpy(host, dev, n * sizeof(float),
                                     cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        g5_err(g, -9, "fetch %s: %s", what, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

/* device -> host -> <dir>/<tag>.f32 */
static int g5_dump_dev(orn_gpu_model *g, const char *tag, const float *dev,
                       float *host, int64_t rows, int64_t cols)
{
    if (!g->dump_on) return 0;
    const size_t n = (size_t)(rows * cols);
    if (g5_fetch(g, host, dev, n, tag) != 0) return -1;
    return g5_dump_raw(g, tag, host, rows, cols);
}

/* Rewritten after every dumped token, byte-comparable with the CPU manifest. */
static void g5_dump_manifest(orn_gpu_model *g)
{
    if (!g->dump_on) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/manifest.jsonl", g->dump_dir);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "g5: dump: cannot open %s\n", path); return; }
    const int32_t nl = g->hp.n_layer;
    const int nv = g->hp.n_vocab, ne = g->hp.n_embd;
    fprintf(f, "{\"tag\":\"embd\",\"shape\":[1,%d],\"dtype\":\"f32\","
               "\"note\":\"token embedding, rows=token positions\"}\n", ne);
    for (int32_t il = 0; il < nl; il++) {
        fprintf(f, "{\"tag\":\"L%02d_norm\",\"shape\":[1,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn_norm output\"}\n", il, ne);
        fprintf(f, "{\"tag\":\"L%02d_attn\",\"shape\":[1,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn/delta-net sublayer output, BEFORE residual add\"}\n",
                il, ne);
        fprintf(f, "{\"tag\":\"L%02d_postnorm\",\"shape\":[1,%d],\"dtype\":\"f32\","
                   "\"note\":\"post_attention_norm output (MoE input)\"}\n", il, ne);
        fprintf(f, "{\"tag\":\"L%02d_moe\",\"shape\":[1,%d],\"dtype\":\"f32\","
                   "\"note\":\"MoE output, BEFORE residual add\"}\n", il, ne);
        fprintf(f, "{\"tag\":\"L%02d_h\",\"shape\":[1,%d],\"dtype\":\"f32\","
                   "\"note\":\"layer hidden state, AFTER residual add\"}\n", il, ne);
    }
    fprintf(f, "{\"tag\":\"final_norm\",\"shape\":[1,%d],\"dtype\":\"f32\","
               "\"note\":\"output_norm output\"}\n", ne);
    fprintf(f, "{\"tag\":\"logits\",\"shape\":[1,%d],\"dtype\":\"f32\","
               "\"note\":\"lm_head output, last token row only\"}\n", nv);
    fclose(f);
}

/* The CPU oracle's G0 self-check, recomputed from the host copies:
 *   L%02d_h == (L%(02d-1)_h + L%02d_attn) + L%02d_moe     fp32, same order
 * C side reports exactly 0.000e+00; anything above 1e-5 means this driver's
 * dump point (or the residual order) is misplaced. */
static int g5_dump_identity(orn_gpu_model *g, int il)
{
    if (!g->dump_on) return 0;
    const int n = g->hp.n_embd;
    double maxerr = 0.0;
    int worst = -1;
    for (int i = 0; i < n; i++) {
        const float chk = (g->h_prev[i] + g->h_att[i]) + g->h_moe[i];
        const double e = fabs((double)chk - (double)g->h_tmp[i]);
        if (e > maxerr) { maxerr = e; worst = i; }
    }
    if (maxerr > g->dump_max_err) g->dump_max_err = maxerr;
    if (maxerr >= 1e-5) {
        fprintf(stderr, "g5: dump SELF-CHECK FAIL L%02d: "
                        "max|L%02d_h-(h_prev+attn+moe)|=%.6e at i=%d\n",
                il, il, maxerr, worst);
        snprintf(g->last_err, sizeof(g->last_err),
                 "[-10] residual identity L%02d err=%.3e", il, maxerr);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------- staging I/O */

static int g5_upload(orn_gpu_model *g, const ornith_tensor *t, void *dst,
                     const char *what, int il)
{
    if (!t || !t->data || t->nbytes <= 0 || !dst) {
        g5_err(g, -3, "upload %s L%02d: bad tensor", what, il);
        return -1;
    }
    const cudaError_t e = cudaMemcpy(dst, t->data, (size_t)t->nbytes,
                                     cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        g5_err(g, -3, "upload %s L%02d (%lld B): %s", what, il,
               (long long)t->nbytes, cudaGetErrorString(e));
        return -1;
    }
    g->up_bytes_tok += (unsigned long long)t->nbytes;
    g->up_calls_tok += 1;
    return 0;
}

/* Expert slab geometry, identical to moe.cu's expert_slab(): the MoE gathers
 * expert e at base + e*rows_per_expert*row_bytes, in BYTES, because a Q6_K row
 * (420 B at ncols=512) is not a multiple of 16. */
static void g5_expert_slab(int type, int e, int rows_per_expert, int ncols,
                           size_t *off, size_t *len)
{
    const size_t rb = g5_expert_row_bytes(type, ncols);
    *off = (size_t)e * (size_t)rows_per_expert * rb;
    *len = (size_t)rows_per_expert * rb;
}

/* Sparse mode: copy only the k chosen experts' slabs, at their natural offsets
 * inside the (full-size) arena slot.  orn_moe_forward re-routes internally and
 * lands on the same ids because routing is deterministic and both calls use the
 * same gate_inp, the same x and the same kernel. */
static int g5_upload_experts_sparse(orn_gpu_model *g, const ornith_tensor *t,
                                    void *dst, int rows_per_expert, int ncols,
                                    const int32_t *ids, int k, const char *what,
                                    int il)
{
    for (int i = 0; i < k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= g->hp.n_expert) {
            g5_err(g, -3, "sparse %s L%02d: expert id %d out of range", what, il, e);
            return -1;
        }
        size_t off, len;
        g5_expert_slab((int)t->type, e, rows_per_expert, ncols, &off, &len);
        const cudaError_t ce = cudaMemcpy((char *)dst + off,
                                          (const char *)t->data + off, len,
                                          cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            g5_err(g, -3, "sparse %s L%02d expert %d: %s", what, il, e,
                   cudaGetErrorString(ce));
            return -1;
        }
        g->up_bytes_tok += (unsigned long long)len;
        g->up_calls_tok += 1;
    }
    return 0;
}

/* ------------------------------------------------------------- open / close */

static int g5_mkdir(const char *dir)
{
    struct stat st;
    if (stat(dir, &st) == 0) return S_ISDIR(st.st_mode) ? 0 : -1;
    return mkdir(dir, 0777) == 0 ? 0 : -1;
}

orn_gpu_model *orn_gpu_open(const ornith_model *m, const orn_gpu_opt *o)
{
    if (!m) return NULL;
    orn_gpu_opt opt;
    if (o) opt = *o; else orn_gpu_opt_init(&opt);
    if (opt.rpw <= 0) opt.rpw = 8;
    if (opt.n_ctx <= 0) opt.n_ctx = 512;

    const ornith_hparams *hp = &m->hp;
    if (hp->n_layer <= 0 || hp->n_embd != 2048) {
        fprintf(stderr, "g5: unexpected geometry n_layer=%d n_embd=%d "
                        "(this driver is written for the 2048-wide model)\n",
                hp->n_layer, hp->n_embd);
        return NULL;
    }
    if (hp->n_head != 16 || hp->n_head_kv != 2 || hp->head_dim != 256 ||
        hp->rope_dim != 64) {
        fprintf(stderr, "g5: unexpected attention geometry heads=%d/%d hd=%d n_rot=%d\n",
                hp->n_head, hp->n_head_kv, hp->head_dim, hp->rope_dim);
        return NULL;
    }
    if (g5_type_table_mismatches(hp->n_layer) != 0)
        fprintf(stderr, "g5: WARNING the (L+1)%%4 rule disagrees with the explicit "
                        "table; the table in model_gpu.cu wins\n");

    orn_gpu_model *g = (orn_gpu_model *)calloc(1, sizeof(orn_gpu_model));
    if (!g) return NULL;
    g->m = m;
    g->hp = *hp;
    g->opt = opt;

    const int ne = hp->n_embd;
    const int nv = hp->n_vocab;
    const int ndn = hp->ssm_v_heads * hp->ssm_head_dim * hp->ssm_head_dim;
    const int conv_dim = 2 * hp->ssm_k_heads * hp->ssm_head_dim +
                         hp->ssm_v_heads * hp->ssm_head_dim;
    const float eps = (float)hp->rms_eps;

    /* ---- plans: per layer, then one arena of the maximum size ----------- */
    size_t stage_max = 0;
    for (int il = 0; il < hp->n_layer; il++) {
        if (g5_build_plan(m, il, &g->plan[il], &g->tset[il]) != 0) {
            fprintf(stderr, "g5: cannot plan layer %d\n", il);
            free(g);
            return NULL;
        }
        if (g->plan[il].bytes > stage_max) stage_max = g->plan[il].bytes;
    }
    g->stage_bytes = stage_max;

    /* ---- device allocations --------------------------------------------- */
    int ok = 1;
    ok &= (cudaMalloc(&g->d_stage, stage_max) == cudaSuccess);
    g->vram += stage_max;

    /* LM head + output_norm: resident (read every token) */
    const ornith_tensor *tout = m->output;
    const ornith_tensor *tnorm = m->output_norm;
    if (!tout || !tout->data || !tnorm || !tnorm->data) {
        fprintf(stderr, "g5: missing output.weight / output_norm.weight\n");
        ok = 0;
    } else {
        ok &= (cudaMalloc(&g->d_output, (size_t)tout->nbytes) == cudaSuccess);
        ok &= (cudaMalloc(&g->d_output_norm, sizeof(float) * (size_t)ne) == cudaSuccess);
        g->vram += (size_t)tout->nbytes + sizeof(float) * (size_t)ne;
    }

    /* one quantized embedding row */
    const ornith_tensor *te = m->token_embd;
    const size_t erow = te ? g5_row_bytes((int)te->type, ne) : 0;
    if (erow == 0) {
        fprintf(stderr, "g5: unsupported token_embd type %d\n", te ? (int)te->type : -1);
        ok = 0;
    } else {
        ok &= (cudaMalloc(&g->d_embd_row, erow) == cudaSuccess);
        g->vram += erow;
    }

    const size_t act = sizeof(float) * (size_t)ne;
    ok &= (cudaMalloc(&g->d_x, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_hn, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_att, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_pn, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_fn, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_logits, sizeof(float) * (size_t)nv) == cudaSuccess);
    g->vram += 6 * act + sizeof(float) * (size_t)nv;

    /* MoE scratch: a/b need max(n_embd, n_ff, n_ff_sh, ne) floats */
    int smo = ne;
    if (hp->n_ff_exp > smo) smo = hp->n_ff_exp;
    if (hp->n_ff_shexp > smo) smo = hp->n_ff_shexp;
    if (hp->n_expert > smo) smo = hp->n_expert;
    const size_t smo_b = sizeof(float) * (size_t)smo;
    ok &= (cudaMalloc(&g->d_moe_a, smo_b) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_b, smo_b) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_c, act) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_sg, sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_logits, sizeof(float) * (size_t)hp->n_expert) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_idx, sizeof(int32_t) * 32) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_moe_wsel, sizeof(float) * 32) == cudaSuccess);
    g->vram += 2 * smo_b + act + sizeof(float) * (size_t)(hp->n_expert + 33) +
               sizeof(int32_t) * 32;

    /* delta-net state + conv state + scratch, one region for all 30 layers */
    int n_dn = 0;
    for (int il = 0; il < hp->n_layer; il++) {
        if (!g5_is_full_attn(il)) g->dn_slot[il] = n_dn++;
        else                       g->dn_slot[il] = -1;
    }
    g->dn_cfg.n_embd   = ne;
    g->dn_cfg.k_heads  = hp->ssm_k_heads;
    g->dn_cfg.v_heads  = hp->ssm_v_heads;
    g->dn_cfg.head_dim = hp->ssm_head_dim;
    g->dn_cfg.conv_k   = hp->ssm_conv_kernel;
    g->dn_cfg.eps      = eps;

    const size_t dn_state_b = sizeof(float) * (size_t)ndn * (size_t)n_dn;
    const size_t dn_conv_b  = sizeof(float) * (size_t)(hp->ssm_conv_kernel - 1) *
                              (size_t)conv_dim * (size_t)n_dn;
    const size_t dn_scr_b   = sizeof(float) * orn_deltanet_scratch_floats(&g->dn_cfg);
    ok &= (cudaMalloc(&g->d_dn_state, dn_state_b) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_dn_conv, dn_conv_b) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_dn_scratch, dn_scr_b) == cudaSuccess);
    g->vram += dn_state_b + dn_conv_b + dn_scr_b;

    if (!ok) {
        fprintf(stderr, "g5: device allocation failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        orn_gpu_close(g);
        return NULL;
    }
    /* every recurrent state starts at zero (conv row 0 = oldest sample) */
    cudaMemset(g->d_dn_state, 0, dn_state_b);
    cudaMemset(g->d_dn_conv, 0, dn_conv_b);

    /* ---- KV cache + attention workspace --------------------------------- */
    /* fp32 KV by default: the CPU oracle keeps K/V in fp32, and rounding them
     * to fp16 perturbs the attention scores -- a real (if small) divergence
     * source for a token-exact gate.  At short context fp32 costs 10 MiB, so
     * there is no reason to gamble; --kv-f16 exists for long-context timing. */
    if (hp->n_layer > ORNITH_MAX_LAYERS) {
        fprintf(stderr, "g5: n_layer=%d > ORNITH_MAX_LAYERS=%d\n", hp->n_layer,
                ORNITH_MAX_LAYERS);
        orn_gpu_close(g);
        return NULL;
    }
    g->kv = orn_kv_new(hp->n_layer, opt.n_ctx, hp->n_head_kv, hp->head_dim,
                       opt.kv_f16 ? ORN_KV_F16 : ORN_KV_F32);
    if (!g->kv) { fprintf(stderr, "g5: orn_kv_new failed\n"); orn_gpu_close(g); return NULL; }
    g->ws = orn_attn_ws_new(opt.n_ctx, hp->n_head, hp->n_head_kv, hp->head_dim, ne);
    if (!g->ws) { fprintf(stderr, "g5: orn_attn_ws_new failed\n"); orn_gpu_close(g); return NULL; }

    /* inv_freq, bit-identical to the CPU oracle:
     *   inv_freq[j] = freq_base ^ (-j / (n_rot/2))      (double pow -> float) */
    {
        const int half = hp->rope_dim / 2;
        for (int j = 0; j < half && j < 64; j++)
            g->inv_freq[j] = (float)pow(hp->rope_freq_base, -(double)j / (double)half);
        if (orn_attn_ws_set_inv_freq(g->ws, g->inv_freq, hp->rope_dim) != 0) {
            fprintf(stderr, "g5: orn_attn_ws_set_inv_freq failed\n");
            orn_gpu_close(g);
            return NULL;
        }
    }
    /* the kv object hides its own cudaMalloc; account for it from its geometry */
    g->vram += (size_t)hp->n_layer * (size_t)opt.n_ctx *
               (size_t)(2 * hp->n_head_kv * hp->head_dim) *
               (opt.kv_f16 ? 2u : 4u);

    /* ---- resident uploads ----------------------------------------------- */
    if (ok && tout && tnorm) {
        if (g5_upload(g, tout, g->d_output, "output.weight", -1) != 0 ||
            g5_upload(g, tnorm, g->d_output_norm, "output_norm.weight", -1) != 0) {
            orn_gpu_close(g);
            return NULL;
        }
    }

    /* ---- host side dump buffers ----------------------------------------- */
    if (opt.dump_dir && opt.dump_dir[0]) {
        if (g5_mkdir(opt.dump_dir) != 0) {
            fprintf(stderr, "g5: cannot create dump dir %s\n", opt.dump_dir);
            orn_gpu_close(g);
            return NULL;
        }
        snprintf(g->dump_dir, sizeof(g->dump_dir), "%s", opt.dump_dir);
        g->h_prev = (float *)calloc((size_t)ne, sizeof(float));
        g->h_att  = (float *)calloc((size_t)ne, sizeof(float));
        g->h_moe  = (float *)calloc((size_t)ne, sizeof(float));
        g->h_tmp  = (float *)calloc((size_t)ne, sizeof(float));
        if (!g->h_prev || !g->h_att || !g->h_moe || !g->h_tmp) {
            fprintf(stderr, "g5: dump host buffers: alloc failed\n");
            orn_gpu_close(g);
            return NULL;
        }
        g->dump_on = 1;
        fprintf(stderr, "g5: dump -> %s (1 row per tag = newest token)\n", g->dump_dir);
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr,
            "g5: open ok  layers=%d ctx=%d stage=%.1f MiB resident(lm_head+norm)=%.1f MiB "
            "vram~%.1f MiB free=%.1f MiB sparse_moe=%d rpw=%d kv=%s\n",
            hp->n_layer, opt.n_ctx, (double)stage_max / 1048576.0,
            tout ? (double)tout->nbytes / 1048576.0 : 0.0,
            (double)g->vram / 1048576.0, (double)free_b / 1048576.0,
            opt.sparse_moe, opt.rpw, opt.kv_f16 ? "f16" : "f32");

    /* The expert types are PER LAYER (ffn_down_exps is Q6_K on 21 of the 40
     * layers), so print the mapping once: it is the first thing to check when a
     * slab-bounds or a wrong-numbers report comes in. */
    if (opt.verbose) {
        for (int il = 0; il < hp->n_layer; il++) {
            fprintf(stderr, "INFO|g5_plan|L=%02d|type=%s|gate_t=%d up_t=%d down_t=%d|"
                            "expert_cap=%zu|stage=%.1f MiB\n",
                    il, g5_is_full_attn(il) ? "full_attn" : "deltanet",
                    g->tset[il].type[SL_GE], g->tset[il].type[SL_UE],
                    g->tset[il].type[SL_DE], g->plan[il].expert_cap,
                    (double)g->plan[il].bytes / 1048576.0);
        }
    }
    return g;
}

void orn_gpu_close(orn_gpu_model *g)
{
    if (!g) return;
    if (g->opt.verbose && g->n_steps > 0) {
        /* Aggregate of every token this handle evaluated.  This is the line the
         * window report quotes: it separates upload (PCIe) from compute and
         * gives the effective bandwidth of the upload phase. */
        const double n = (double)g->n_steps;
        const double up_s = g->sum_upload > 1e-9 ? g->sum_upload : 1e-9;
        fprintf(stderr,
                "INFO|g5_summary|steps=%d|ms_per_tok=%.1f|upload_ms=%.1f|attn_ms=%.1f|"
                "moe_ms=%.1f|tail_ms=%.1f|up_bytes_per_tok=%.0f|up_calls_per_tok=%.1f|"
                "up_GBs=%.3f|up_bytes_total=%.2f GiB|sparse_moe=%d\n",
                g->n_steps, 1e3 * g->sum_wall / n, 1e3 * g->sum_upload / n,
                1e3 * g->sum_attn / n, 1e3 * g->sum_moe / n, 1e3 * g->sum_tail / n,
                (double)g->up_bytes_all / n, (double)g->up_calls_all / n,
                (double)g->up_bytes_all / 1e9 / up_s,
                (double)g->up_bytes_all / 1073741824.0, g->opt.sparse_moe);
    }
    if (g->ws) { orn_attn_ws_free(g->ws); g->ws = NULL; }
    if (g->kv) { orn_kv_free(g->kv); g->kv = NULL; }
    if (g->d_stage) cudaFree(g->d_stage);
    if (g->d_output) cudaFree(g->d_output);
    if (g->d_output_norm) cudaFree(g->d_output_norm);
    if (g->d_embd_row) cudaFree(g->d_embd_row);
    if (g->d_x) cudaFree(g->d_x);
    if (g->d_hn) cudaFree(g->d_hn);
    if (g->d_att) cudaFree(g->d_att);
    if (g->d_pn) cudaFree(g->d_pn);
    if (g->d_moe) cudaFree(g->d_moe);
    if (g->d_fn) cudaFree(g->d_fn);
    if (g->d_logits) cudaFree(g->d_logits);
    if (g->d_moe_a) cudaFree(g->d_moe_a);
    if (g->d_moe_b) cudaFree(g->d_moe_b);
    if (g->d_moe_c) cudaFree(g->d_moe_c);
    if (g->d_moe_sg) cudaFree(g->d_moe_sg);
    if (g->d_moe_logits) cudaFree(g->d_moe_logits);
    if (g->d_moe_idx) cudaFree(g->d_moe_idx);
    if (g->d_moe_wsel) cudaFree(g->d_moe_wsel);
    if (g->d_dn_state) cudaFree(g->d_dn_state);
    if (g->d_dn_conv) cudaFree(g->d_dn_conv);
    if (g->d_dn_scratch) cudaFree(g->d_dn_scratch);
    free(g->h_prev); free(g->h_att); free(g->h_moe); free(g->h_tmp);
    free(g);
}

int     orn_gpu_n_used(const orn_gpu_model *g)     { return g ? g->n_used : -1; }
int     orn_gpu_n_ctx(const orn_gpu_model *g)      { return g ? g->opt.n_ctx : -1; }
size_t  orn_gpu_vram_bytes(const orn_gpu_model *g) { return g ? g->vram : 0; }
const char *orn_gpu_last_error(const orn_gpu_model *g) { return g ? g->last_err : ""; }
unsigned long long orn_gpu_upload_bytes(const orn_gpu_model *g)
{
    return g ? g->up_bytes_all : 0ULL;
}
unsigned long long orn_gpu_upload_calls(const orn_gpu_model *g)
{
    return g ? g->up_calls_all : 0ULL;
}

/* --------------------------------------------------------------- evaluation */

/* G1 matvec wrappers: the int return value is the "did a kernel actually
 * launch" flag.  Ignoring it is how a 4096-wide ssm_out produced a clean zero. */
/* Every Q4_K GEMV of the model is issued inside a sub-layer TU (attn.cu,
 * deltanet.cu, moe.cu), which check their own dispatches.  The wrapper is kept
 * because a future in-driver GEMV (the LM head alpha path, G6) must not be able
 * to forget the check, and because g5_mv_q6k below is used every token. */
__attribute__((unused))
static int g5_mv_q4k(orn_gpu_model *g, const void *W, const float *x, float *y,
                     int nrows, int ncols, const char *tag)
{
    const int rc = orn_matvec_q4k(W, x, y, nrows, ncols, g->opt.rpw);
    if (rc != 0) {
        g5_err(g, -7, "orn_matvec_q4k(%s) not launched: nrows=%d ncols=%d rc=%d",
               tag, nrows, ncols, rc);
        return -1;
    }
    return 0;
}

static int g5_mv_q6k(orn_gpu_model *g, const void *W, const float *x, float *y,
                     int nrows, int ncols, const char *tag)
{
    const int rc = orn_matvec_q6k(W, x, y, nrows, ncols, g->opt.rpw);
    if (rc != 0) {
        g5_err(g, -8, "orn_matvec_q6k(%s) not launched: nrows=%d ncols=%d rc=%d",
               tag, nrows, ncols, rc);
        return -1;
    }
    return 0;
}

/* rmsnorm + immediate last-error probe (a failed launch leaves the buffer
 * untouched, and the following layer would happily consume it) */
static int g5_rmsnorm(orn_gpu_model *g, const float *x, const float *w, float *y,
                      const char *what, int il)
{
    orn_rmsnorm(x, w, y, 1, g->hp.n_embd, (float)g->hp.rms_eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g5_err(g, -7, "orn_rmsnorm(%s) L%02d: %s", what, il, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

/* Token embedding: gather ONE row of token_embd (Q4_K here) and dequantize it
 * on the device -- 1152 B of PCIe traffic instead of 286 MiB. */
static int g5_embed(orn_gpu_model *g, int32_t tok)
{
    const ornith_tensor *t = g->m->token_embd;
    const int ne = g->hp.n_embd;
    if (!t || !t->data) { g5_err(g, -1, "no token_embd"); return -1; }
    if (tok < 0 || tok >= g->hp.n_vocab) {
        g5_err(g, -1, "token %d out of range [0,%d)", tok, g->hp.n_vocab);
        return -1;
    }
    const size_t rb = g5_row_bytes((int)t->type, ne);
    if (rb == 0) { g5_err(g, -1, "unsupported token_embd type %d", (int)t->type); return -1; }
    const char *row = (const char *)t->data + (size_t)tok * rb;

    if ((int)t->type == 0) {                       /* F32: straight copy */
        const cudaError_t e = cudaMemcpy(g->d_x, row, (size_t)ne * sizeof(float),
                                         cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { g5_err(g, -3, "embd copy: %s", cudaGetErrorString(e)); return -1; }
        return 0;
    }
    cudaError_t e = cudaMemcpy(g->d_embd_row, row, rb, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { g5_err(g, -3, "embd row copy: %s", cudaGetErrorString(e)); return -1; }
    if ((int)t->type == 12)      orn_dequant_q4k_rows(g->d_embd_row, g->d_x, 1, ne);
    else if ((int)t->type == 14) orn_dequant_q6k_rows(g->d_embd_row, g->d_x, 1, ne);
    else { g5_err(g, -1, "no device dequant for token_embd type %d", (int)t->type); return -1; }
    e = cudaGetLastError();
    if (e != cudaSuccess) { g5_err(g, -7, "embd dequant: %s", cudaGetErrorString(e)); return -1; }
    return 0;
}

/* Stage the sub-layer weights of layer `il` (everything up to the router). */
static int g5_stage_attn(orn_gpu_model *g, int il)
{
    const g5_plan *p = &g->plan[il];
    const g5_tset *s = &g->tset[il];
    for (int k = 0; k < SL_GINP; k++) {
        if (!p->has[k]) continue;
        if (g5_upload(g, s->t[k], (char *)g->d_stage + p->off[k], g5_slot_name[k], il) != 0)
            return -1;
    }
    return 0;
}

/* Stage the MoE weights of layer `il`.  With sparse_moe the three expert
 * tensors get only the top-k slabs, so d_moe_in (the post-norm output) must
 * already be on the device -- it is: the MoE staging happens after the norm. */
static int g5_stage_moe(orn_gpu_model *g, int il, const float *d_moe_in)
{
    const g5_plan *p = &g->plan[il];
    const g5_tset *s = &g->tset[il];

    /* router (F32, 2 MiB) and the shared expert are small: always full copies */
    if (g5_upload(g, s->t[SL_GINP],    (char *)g->d_stage + p->off[SL_GINP],    "ffn_gate_inp", il) != 0) return -1;
    if (g5_upload(g, s->t[SL_GINP_SH], (char *)g->d_stage + p->off[SL_GINP_SH], "ffn_gate_inp_shexp", il) != 0) return -1;
    if (g5_upload(g, s->t[SL_GSH],     (char *)g->d_stage + p->off[SL_GSH],     "ffn_gate_shexp", il) != 0) return -1;
    if (g5_upload(g, s->t[SL_USH],     (char *)g->d_stage + p->off[SL_USH],     "ffn_up_shexp", il) != 0) return -1;
    if (g5_upload(g, s->t[SL_DSH],     (char *)g->d_stage + p->off[SL_DSH],     "ffn_down_shexp", il) != 0) return -1;

    if (!g->opt.sparse_moe) {
        if (g5_upload(g, s->t[SL_GE], (char *)g->d_stage + p->off[SL_GE], "ffn_gate_exps", il) != 0) return -1;
        if (g5_upload(g, s->t[SL_UE], (char *)g->d_stage + p->off[SL_UE], "ffn_up_exps", il) != 0) return -1;
        if (g5_upload(g, s->t[SL_DE], (char *)g->d_stage + p->off[SL_DE], "ffn_down_exps", il) != 0) return -1;
        return 0;
    }

    /* sparse: route, read back the k ids, copy only those slabs */
    const int ne = g->hp.n_embd, nex = g->hp.n_expert, k = g->hp.n_expert_used;
    orn_moe_route(d_moe_in, (const float *)((char *)g->d_stage + p->off[SL_GINP]),
                  nex, ne, k, g->d_moe_logits, g->d_moe_idx, g->d_moe_wsel);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g5_err(g, -6, "sparse route L%02d: %s", il, cudaGetErrorString(e));
        return -1;
    }
    int32_t ids[32];
    if (k > 32) { g5_err(g, -6, "sparse route L%02d: k=%d > 32", il, k); return -1; }
    if (cudaMemcpy(ids, g->d_moe_idx, sizeof(int32_t) * (size_t)k,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        g5_err(g, -6, "sparse route ids L%02d: %s", il,
               cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (g5_upload_experts_sparse(g, s->t[SL_GE], (char *)g->d_stage + p->off[SL_GE],
                                 g->hp.n_ff_exp, ne, ids, k, "ffn_gate_exps", il) != 0) return -1;
    if (g5_upload_experts_sparse(g, s->t[SL_UE], (char *)g->d_stage + p->off[SL_UE],
                                 g->hp.n_ff_exp, ne, ids, k, "ffn_up_exps", il) != 0) return -1;
    if (g5_upload_experts_sparse(g, s->t[SL_DE], (char *)g->d_stage + p->off[SL_DE],
                                 ne, g->hp.n_ff_exp, ids, k, "ffn_down_exps", il) != 0) return -1;
    return 0;
}

int orn_gpu_eval_token(orn_gpu_model *g, int32_t token, int32_t pos,
                       float *logits, int32_t logits_cap)
{
    if (!g) return -1;
    g->last_err[0] = 0;
    if (!logits || logits_cap < g->hp.n_vocab) {
        g5_err(g, -1, "logits buffer too small: cap=%d need=%d", logits_cap, g->hp.n_vocab);
        return -1;
    }
    if (pos != g->n_used) {
        g5_err(g, -1, "pos=%d but %d position(s) already consumed", pos, g->n_used);
        return -1;
    }
    if (pos >= g->opt.n_ctx) { g5_err(g, -1, "pos=%d >= n_ctx=%d", pos, g->opt.n_ctx); return -1; }

    const int ne = g->hp.n_embd;
    const int nl = g->hp.n_layer;
    const float eps = (float)g->hp.rms_eps;
    const double t0 = g5_now();
    double t_copy = 0.0, t_attn = 0.0, t_moe = 0.0, t_tail = 0.0;
    g->up_bytes_tok = 0;
    g->up_calls_tok = 0;

    /* ---- embedding gather ------------------------------------------------ */
    if (g5_embed(g, token) != 0) return -1;
    if (g->dump_on) {
        g->dump_rows = 0;
        if (g5_dump_dev(g, "embd", g->d_x, g->h_prev, 1, ne) != 0) return -9;
    }

    for (int il = 0; il < nl; il++) {
        const g5_plan *p = &g->plan[il];
        const g5_tset *s = &g->tset[il];
        const int is_full = g5_is_full_attn(il);

        double tc = g5_now();
        if (g5_stage_attn(g, il) != 0) return -3;
        t_copy += g5_now() - tc;

        /* ---- h = rmsnorm(x, attn_norm[L]) ------------------------------- */
        const float *w_an = (const float *)((char *)g->d_stage + p->off[SL_ANORM]);
        if (g5_rmsnorm(g, g->d_x, w_an, g->d_hn, "attn_norm", il) != 0) return -7;
        if (g->dump_on) {
            char tag[32];
            snprintf(tag, sizeof(tag), "L%02d_norm", il);
            if (g5_dump_dev(g, tag, g->d_hn, g->h_tmp, 1, ne) != 0) return -9;
        }

        /* ---- attention sublayer: `att` is the value BEFORE residual 1 ---- */
        const double ta = g5_now();
        if (is_full) {
            orn_attn_w w;
            memset(&w, 0, sizeof(w));
            w.wq = (const void *)((char *)g->d_stage + p->off[SL_WQ]);
            w.wk = (const void *)((char *)g->d_stage + p->off[SL_WK]);
            w.wv = (const void *)((char *)g->d_stage + p->off[SL_WV]);
            w.wo = (const void *)((char *)g->d_stage + p->off[SL_WO]);
            w.type_q = s->type[SL_WQ];
            w.type_k = s->type[SL_WK];
            w.type_v = s->type[SL_WV];
            w.type_o = s->type[SL_WO];
            w.attn_norm = w_an;
            w.q_norm = (const float *)((char *)g->d_stage + p->off[SL_QNORM]);
            w.k_norm = (const float *)((char *)g->d_stage + p->off[SL_KNORM]);
            /* pre_normalized = 1: d_hn IS the attn_norm output, so the dumped
             * L%02d_norm row and the row the layer consumes are the same. */
            const int rc = orn_attn_layer_decode(&w, g->d_hn, 1, g->d_att, g->kv,
                                                 il, pos, g->ws, ne,
                                                 g->hp.n_head, g->hp.n_head_kv,
                                                 g->hp.head_dim, g->hp.rope_dim,
                                                 g->inv_freq, eps);
            if (rc != 0) {
                g5_err(g, -4, "orn_attn_layer_decode L%02d rc=%d (see ATTN_ERR| above)",
                       il, rc);
                return -4;
            }
        } else {
            orn_dn_weights w;
            memset(&w, 0, sizeof(w));
            w.type_qkv   = s->type[SL_QKV];
            w.type_gate  = s->type[SL_GATE];
            w.type_beta  = s->type[SL_BETA];
            w.type_alpha = s->type[SL_ALPHA];
            w.type_out   = s->type[SL_OUT];
            w.w_qkv   = (const void *)((char *)g->d_stage + p->off[SL_QKV]);
            w.w_gate  = (const void *)((char *)g->d_stage + p->off[SL_GATE]);
            w.w_beta  = (const void *)((char *)g->d_stage + p->off[SL_BETA]);
            w.w_alpha = (const void *)((char *)g->d_stage + p->off[SL_ALPHA]);
            w.w_out   = (const void *)((char *)g->d_stage + p->off[SL_OUT]);
            w.w_attn_norm = w_an;
            w.w_conv      = (const float *)((char *)g->d_stage + p->off[SL_CONV]);
            w.w_ssm_a     = (const float *)((char *)g->d_stage + p->off[SL_SSM_A]);
            w.w_dt_bias   = (const float *)((char *)g->d_stage + p->off[SL_DT_BIAS]);
            w.w_ssm_norm  = (const float *)((char *)g->d_stage + p->off[SL_SSM_NORM]);

            const int slot = g->dn_slot[il];
            const int hd = g->hp.ssm_head_dim;
            orn_dn_cache cache;
            cache.conv_state = g->d_dn_conv +
                (size_t)slot * (size_t)(g->hp.ssm_conv_kernel - 1) *
                (size_t)(2 * g->hp.ssm_k_heads * hd + g->hp.ssm_v_heads * hd);
            cache.state = g->d_dn_state +
                (size_t)slot * (size_t)g->hp.ssm_v_heads * (size_t)hd * (size_t)hd;
            /* pre-norm residual stream in, sublayer output out; the layer
             * performs its own attn_norm, identical to the one dumped above. */
            orn_deltanet_token(g->d_x, g->d_att, &w, &cache, &g->dn_cfg,
                               g->d_dn_scratch);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                g5_err(g, -5, "orn_deltanet_token L%02d: %s", il, cudaGetErrorString(e));
                return -5;
            }
        }
        t_attn += g5_now() - ta;

        if (g->dump_on) {
            char tag[32];
            snprintf(tag, sizeof(tag), "L%02d_attn", il);
            if (g5_dump_dev(g, tag, g->d_att, g->h_att, 1, ne) != 0) return -9;
        }

        /* ---- residual 1: x = x + att ------------------------------------ */
        orn_add(g->d_x, g->d_att, g->d_x, ne);

        /* ---- pn = rmsnorm(x, post_attention_norm[L]) -------------------- */
        const float *w_pn = (const float *)((char *)g->d_stage + p->off[SL_PNORM]);
        if (g5_rmsnorm(g, g->d_x, w_pn, g->d_pn, "post_attention_norm", il) != 0) return -7;
        if (g->dump_on) {
            char tag[32];
            snprintf(tag, sizeof(tag), "L%02d_postnorm", il);
            if (g5_dump_dev(g, tag, g->d_pn, g->h_tmp, 1, ne) != 0) return -9;
        }

        /* ---- MoE -------------------------------------------------------- */
        tc = g5_now();
        if (g5_stage_moe(g, il, g->d_pn) != 0) return -3;
        t_copy += g5_now() - tc;
        const double tm = g5_now();     /* the MoE compute only, upload excluded */

        orn_moe_forward(g->d_pn,
                        (const float *)((char *)g->d_stage + p->off[SL_GINP]),
                        (const float *)((char *)g->d_stage + p->off[SL_GINP_SH]),
                        (const void *)((char *)g->d_stage + p->off[SL_GE]),  s->type[SL_GE],
                        (const void *)((char *)g->d_stage + p->off[SL_UE]),  s->type[SL_UE],
                        (const void *)((char *)g->d_stage + p->off[SL_DE]),  s->type[SL_DE],
                        (const void *)((char *)g->d_stage + p->off[SL_GSH]), s->type[SL_GSH],
                        (const void *)((char *)g->d_stage + p->off[SL_USH]), s->type[SL_USH],
                        (const void *)((char *)g->d_stage + p->off[SL_DSH]), s->type[SL_DSH],
                        /* expert_cap_bytes: ONE capacity for all three expert
                         * buffers, = max(gate, up, down) for this layer, i.e.
                         * exactly what each of the three slots was allocated
                         * (see the note in g5_build_plan; 0 disables the check
                         * and must never be passed here) */
                        p->expert_cap,
                        ne, g->hp.n_ff_exp, g->hp.n_ff_shexp,
                        g->hp.n_expert, g->hp.n_expert_used, g->opt.rpw,
                        g->d_moe_a, g->d_moe_b, g->d_moe_c, g->d_moe_sg,
                        g->d_moe_logits, g->d_moe_idx, g->d_moe_wsel,
                        g->d_moe);
        {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                g5_err(g, -6, "orn_moe_forward L%02d: %s (set ORNITH_MOE_SYNC=1 for "
                              "the failing stage)", il, cudaGetErrorString(e));
                return -6;
            }
        }
        t_moe += g5_now() - tm;

        if (g->dump_on) {
            char tag[32];
            snprintf(tag, sizeof(tag), "L%02d_moe", il);
            if (g5_dump_dev(g, tag, g->d_moe, g->h_moe, 1, ne) != 0) return -9;
        }

        /* ---- residual 2: x = x + moe ------------------------------------ */
        orn_add(g->d_x, g->d_moe, g->d_x, ne);

        if (g->dump_on) {
            char tag[32];
            snprintf(tag, sizeof(tag), "L%02d_h", il);
            if (g5_dump_dev(g, tag, g->d_x, g->h_tmp, 1, ne) != 0) return -9;
            if (g5_dump_identity(g, il) != 0) return -10;
            memcpy(g->h_prev, g->h_tmp, sizeof(float) * (size_t)ne);
        }

        if (g->opt.verbose) {
            fprintf(stderr, "INFO|g5_layer|L=%02d|type=%s|stage=%.1f MiB\n",
                    il, is_full ? "full_attn" : "deltanet",
                    (double)p->bytes / 1048576.0);
        }
    }

    g->n_used = pos + 1;

    /* ---- output_norm + LM head ------------------------------------------ */
    const double tf = g5_now();
    if (g5_rmsnorm(g, g->d_x, g->d_output_norm, g->d_fn, "output_norm", -1) != 0) return -7;
    if (g->dump_on) {
        if (g5_dump_dev(g, "final_norm", g->d_fn, g->h_tmp, 1, ne) != 0) return -9;
    }
    if (g5_mv_q6k(g, g->d_output, g->d_fn, g->d_logits, g->hp.n_vocab, ne,
                  "output.weight") != 0) return -8;
    {
        const cudaError_t e = cudaMemcpy(logits, g->d_logits,
                                         sizeof(float) * (size_t)g->hp.n_vocab,
                                         cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { g5_err(g, -2, "logits D2H: %s", cudaGetErrorString(e)); return -2; }
    }
    t_tail += g5_now() - tf;

    if (g->dump_on) {
        if (g5_dump_raw(g, "logits", logits, 1, g->hp.n_vocab) != 0) return -9;
        g->dump_rows++;
        g5_dump_manifest(g);
    }

    g->up_bytes_all += g->up_bytes_tok;
    g->up_calls_all += g->up_calls_tok;
    {
        const double wall = g5_now() - t0;
        g->sum_wall += wall;
        g->sum_upload += t_copy;
        g->sum_attn += t_attn;
        g->sum_moe += t_moe;
        g->sum_tail += t_tail;
        g->n_steps++;
    }

    if (g->opt.verbose) {
        /* One machine-readable line per token (key=value, no spaces) so the
         * window script can aggregate it with awk.  `up_GBs` is the EFFECTIVE
         * PCIe bandwidth of the upload phase -- bytes actually pushed over the
         * bus divided by the seconds spent pushing them.  Compare it with the
         * bus peak (~3.2 GB/s for this box's Gen3 slot per docs) before
         * "optimising" anything: if it already sits near peak, only moving
         * fewer bytes helps. */
        const double up_s = t_copy > 1e-9 ? t_copy : 1e-9;
        fprintf(stderr,
                "INFO|g5_step|pos=%d|tok=%d|wall_ms=%.1f|upload_ms=%.1f|attn_ms=%.1f|"
                "moe_ms=%.1f|tail_ms=%.1f|up_bytes=%llu|up_calls=%llu|up_GBs=%.3f|"
                "sparse_moe=%d|identity_max_err=%.3e|dump=%d\n",
                pos, token, (g5_now() - t0) * 1e3, t_copy * 1e3, t_attn * 1e3,
                t_moe * 1e3, t_tail * 1e3,
                g->up_bytes_tok, g->up_calls_tok,
                (double)g->up_bytes_tok / 1e9 / up_s,
                g->opt.sparse_moe, g->dump_max_err, g->dump_on);
    }
    return 0;
}

