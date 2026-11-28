/* forward.c -- CPU fp32 reference forward pass for Ornith-1.5-35B-A3B (qwen35moe).
 * Contract: docs/design/01-compute-graph.md. Correctness over speed.
 * ASCII only. */
#include "ornith.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAXBUF 8192

/* ------------------------------------------------------------------ utils */

static inline float fsilu(float x) { return x / (1.0f + expf(-x)); }
static inline float fsigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static inline float fsoftplus(float x)
{
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

typedef struct {
    ornith_model *model;
    int32_t n_ctx;
    int32_t n_past;
    int32_t n_vocab;
    int32_t n_embd;
    int32_t n_head, n_head_kv, head_dim, rope_dim;
    int32_t n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int32_t ssm_inner, ssm_state, ssm_k_heads, ssm_v_heads, ssm_head_dim, ssm_conv_k;

    float eps;
    float inv_freq[128];

    /* work buffers */
    float *x;      /* n_embd */
    float *h;      /* n_embd  (post-norm activation) */
    float *qg;     /* 2*n_head*head_dim (full) or 2*key_dim (linear, 8192) */
    float *z;      /* 4096 gate / z */
    float *q;      /* n_head*head_dim */
    float *kb;     /* n_head_kv*head_dim */
    float *vb;     /* n_head_kv*head_dim */
    float *att;    /* 4096 */
    float *tmp;    /* n_embd */
    float *moe;    /* n_embd */
    float *router; /* n_expert */
    float *ff1;    /* max(n_ff_exp, n_ff_shexp) */
    float *ff2;
    float *scores;   /* n_ctx * n_head */
    float *conv_in;  /* (conv_k-1 + 1) * conv_dim */
    float *conv_out; /* conv_dim */
    float *g;        /* ssm_v_heads (decay) */
    float *beta;     /* ssm_v_heads */
    float *alpha;    /* ssm_v_heads */
    float *oval;     /* ssm_inner */
    int32_t *topi;

    /* activation dump (G0 verification contract, docs/design/07-gpu-plan.md s1).
     * Enabled by the ORNITH_DUMP_DIR environment variable, which main.c's
     * --dump-dir flag sets. Kept out of the public header on purpose: the dump
     * is a debug facility, not part of the engine API. */
    int      dump_on;
    int      dump_all;              /* 1 = every token gets a row (--dump-all-tokens) */
    char     dump_dir[480];
    int64_t  dump_rows;             /* rows written so far (n_tok in the manifest) */
    float   *dump_hprev;            /* hidden state at layer entry */
    float   *dump_attn;             /* attn sublayer output before the residual add */
    double   dump_max_err;          /* worst identity error, for the summary line */

    /* per-layer caches */
    float *kvk[ORNITH_MAX_LAYERS];
    float *kvv[ORNITH_MAX_LAYERS];
    float *ss[ORNITH_MAX_LAYERS];   /* ssm_state*ssm_state*ssm_v_heads */
    float *cst[ORNITH_MAX_LAYERS];  /* (conv_k-1)*conv_dim */
} orn_impl;

void ornith__impl_free(void *p)
{
    orn_impl *s = (orn_impl *)p;
    if (!s) return;
    for (int i = 0; i < ORNITH_MAX_LAYERS; i++) {
        free(s->kvk[i]);
        free(s->kvv[i]);
        free(s->ss[i]);
        free(s->cst[i]);
    }
    free(s->x); free(s->h); free(s->qg); free(s->z); free(s->q); free(s->kb);
    free(s->vb); free(s->att); free(s->tmp); free(s->moe); free(s->router);
    free(s->ff1); free(s->ff2); free(s->scores); free(s->conv_in);
    free(s->conv_out); free(s->g); free(s->beta); free(s->alpha); free(s->oval);
    free(s->topi);
    free(s->dump_hprev); free(s->dump_attn);
    free(s);
}

static int64_t row_bytes(const ornith_tensor *t)
{
    int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    if (rows <= 0) return 0;
    return t->nbytes / rows;
}

/* llama.cpp never feeds a raw f32 activation vector into a quantized weight
 * matrix: ggml_compute_forward_mul_mat casts src1 to the vector type of src0
 * (Q8_K for every K-quant) before the dot product:
 *   ggml-quants.c quantize_row_q8_K_ref():
 *     per 256-value block: iscale = -127/max(signed value with largest |.|),
 *     q = min(127, round(iscale*x)), d = 1/iscale, dequant = d*q
 * i.e. every activation that enters a Q4_K/Q6_K GEMM is 8-bit quantized with a
 * per-256-block scale. That is a ~amax/254 absolute perturbation (one part in
 * ~254 of the block maximum) and it is the dominant source of the residual
 * f32-vs-llama.cpp gap. ORNITH_Q8ACT=1 reproduces it. */
#define Q8K_BLOCK 256

static int q8act_on(void)
{
    static int v = -1;
    if (v < 0) v = getenv("ORNITH_Q8ACT") ? 1 : 0;
    return v;
}

/* Reconstitute the activation vector the way ggml quantizes it into Q8_K. */
static void q8act_quantize(const float *x, float *out, int64_t n)
{
    for (int64_t b0 = 0; b0 < n; b0 += Q8K_BLOCK) {
        const int64_t bn = (n - b0 < Q8K_BLOCK) ? (n - b0) : Q8K_BLOCK;
        float amax = 0.0f, vmax = 0.0f;
        for (int64_t j = 0; j < bn; j++) {
            const float ax = fabsf(x[b0 + j]);
            if (ax > amax) { amax = ax; vmax = x[b0 + j]; }
        }
        if (amax == 0.0f) {
            for (int64_t j = 0; j < bn; j++) out[b0 + j] = 0.0f;
            continue;
        }
        const float iscale = -127.0f / vmax;
        const float d = 1.0f / iscale;
        for (int64_t j = 0; j < bn; j++) {
            float q = roundf(iscale * x[b0 + j]);
            if (q > 127.0f) q = 127.0f;
            out[b0 + j] = d * q;
        }
    }
}

/* matvec rows: y[0..nrows) = W[row_begin .. +nrows) . x   (fp32 accumulate) */
static void matvec(const ornith_tensor *t, const float *x, float *y, int64_t row_begin,
                   int64_t nrows)
{
    if (!t) { fprintf(stderr, "ornith: matvec on NULL tensor\n"); return; }
    const int64_t in = t->ne[0];
    const int64_t rb = row_bytes(t);
    const char *base = (const char *)t->data;
    const int32_t type = t->type;

    if (in > MAXBUF) { fprintf(stderr, "ornith: matvec row too wide %lld\n", (long long)in); return; }

    float xq[MAXBUF];
    if (type != 0 && q8act_on()) {
        q8act_quantize(x, xq, in);
        x = xq;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < nrows; r++) {
        float buf[MAXBUF];
        const char *rowp = base + (row_begin + r) * rb;
        const float *src;
        if (type == 0) {
            src = (const float *)rowp;
        } else {
            if (ornith_dequant_row(type, rowp, in, buf) != 0) {
                fprintf(stderr, "ornith: dequant failed type=%d\n", type);
                for (int64_t i = 0; i < in; i++) buf[i] = 0.0f;
            }
            src = buf;
        }
        float acc = 0.0f;
        for (int64_t i = 0; i < in; i++) acc += src[i] * x[i];
        y[r] = acc;
    }
}

/* rmsnorm with optional per-element weight; in and out may alias */
static void rmsnorm(float *out, const float *in, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)in[i] * (double)in[i];
    float sc = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = in[i] * sc * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = in[i] * sc;
    }
}

/* GDN q/k normalisation: x / sqrt(sum x^2 + eps)  (== rms_norm(x, eps/n)/sqrt(n)) */
static void l2norm(float *v, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
    float sc = 1.0f / sqrtf((float)ss + eps);
    for (int i = 0; i < n; i++) v[i] *= sc;
}

/* NEOX half-split RoPE over the first n_rot dims of each head.
 * Text-only input => all three mrope sectors carry the same position, so the
 * sector interleave degenerates to a plain NEOX rotation. */
static void rope_apply(const orn_impl *s, float *v, int n_heads, int head_dim, int n_rot,
                       int32_t pos)
{
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; h++) {
        float *p = v + (int64_t)h * head_dim;
        for (int j = 0; j < half; j++) {
            double ang = (double)pos * (double)s->inv_freq[j];
            float c = (float)cos(ang), sn = (float)sin(ang);
            float x1 = p[j], x2 = p[j + half];
            p[j] = x1 * c - x2 * sn;
            p[j + half] = x1 * sn + x2 * c;
        }
    }
}

static void softmax_inplace(float *v, int n)
{
    float mx = v[0];
    for (int i = 1; i < n; i++) if (v[i] > mx) mx = v[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { v[i] = expf(v[i] - mx); sum += (double)v[i]; }
    float inv = (float)(1.0 / (sum > 0.0 ? sum : 1.0));
    for (int i = 0; i < n; i++) v[i] *= inv;
}

/* -------------------------------------------------------- activation dump */
/* Format contract: docs/design/07-gpu-plan.md s1.
 *   <dir>/<tag>.f32       raw little-endian fp32, row major, rows*cols*4 bytes
 *   <dir>/manifest.jsonl  {"tag":...,"shape":[rows,cols],"dtype":"f32","note":...}
 *
 * Tags (fixed names, the GPU side looks them up verbatim):
 *   embd, L%02d_norm, L%02d_attn, L%02d_postnorm, L%02d_moe, L%02d_h,
 *   final_norm, logits
 * L%02d_attn / L%02d_moe are the sublayer outputs BEFORE the residual add,
 * L%02d_h is the hidden state AFTER it, so every layer must satisfy
 *   L%02d_h == L%(02d-1)_h + L%02d_attn + L%02d_moe     (embd for layer 0)
 * which dump_check_identity() asserts.
 *
 * Rows: by default only the newest token (n_tok=1), so a tag file is rewritten
 * per token; with --dump-all-tokens rows accumulate (append) and n_tok grows. */

static void dump_file_write(orn_impl *s, const char *tag, const float *data,
                            int64_t rows, int64_t cols, int append)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.f32", s->dump_dir, tag);
    FILE *f = fopen(path, append ? "ab" : "wb");
    if (!f) { fprintf(stderr, "ornith: dump: cannot open %s\n", path); return; }
    const size_t n = (size_t)(rows * cols);
    if (fwrite(data, sizeof(float), n, f) != n)
        fprintf(stderr, "ornith: dump: short write on %s\n", path);
    if (fclose(f) != 0) fprintf(stderr, "ornith: dump: close failed on %s\n", path);
}

/* One row set: truncate on the first token, append afterwards (dump-all mode). */
static void dump_tag(orn_impl *s, const char *tag, const float *data,
                     int64_t rows, int64_t cols)
{
    if (!s->dump_on) return;
    dump_file_write(s, tag, data, rows, cols, s->dump_rows > 0);
}

/* L%02d_<what>, one row of n_embd. */
static void dump_layer_row(orn_impl *s, int il, const char *what, const float *data)
{
    if (!s->dump_on) return;
    char tag[32];
    snprintf(tag, sizeof(tag), "L%02d_%s", il, what);
    dump_tag(s, tag, data, 1, s->n_embd);
}

/* Rewritten after every dumped token, so the last write describes the files. */
static void dump_manifest(orn_impl *s, int32_t n_layer)
{
    if (!s->dump_on) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/manifest.jsonl", s->dump_dir);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "ornith: dump: cannot open %s\n", path); return; }
    const int64_t mt = s->dump_all ? s->dump_rows : 1;
    fprintf(f, "{\"tag\":\"embd\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
               "\"note\":\"token embedding, rows=token positions\"}\n",
            (long long)mt, s->n_embd);
    for (int32_t il = 0; il < n_layer; il++) {
        fprintf(f, "{\"tag\":\"L%02d_norm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn_norm output\"}\n", il, (long long)mt, s->n_embd);
        fprintf(f, "{\"tag\":\"L%02d_attn\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn/delta-net sublayer output, BEFORE residual add\"}\n",
                il, (long long)mt, s->n_embd);
        fprintf(f, "{\"tag\":\"L%02d_postnorm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"post_attention_norm output (MoE input)\"}\n",
                il, (long long)mt, s->n_embd);
        fprintf(f, "{\"tag\":\"L%02d_moe\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"MoE output, BEFORE residual add\"}\n",
                il, (long long)mt, s->n_embd);
        fprintf(f, "{\"tag\":\"L%02d_h\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"layer hidden state, AFTER residual add\"}\n",
                il, (long long)mt, s->n_embd);
    }
    fprintf(f, "{\"tag\":\"final_norm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
               "\"note\":\"output_norm output\"}\n", (long long)mt, s->n_embd);
    fprintf(f, "{\"tag\":\"logits\",\"shape\":[1,%d],\"dtype\":\"f32\","
               "\"note\":\"lm_head output, last token row only\"}\n", s->n_vocab);
    fclose(f);
}

/* G0 self-check. The residual path computes x = (h_prev + attn) + moe, in that
 * order and in fp32, so replaying it from the dumped vectors must reproduce the
 * dumped L%02d_h exactly. A non-zero error means a dump point is misplaced
 * (e.g. attn captured before attn_output, or moe after the residual add).
 * Contract tolerance: 1e-5 absolute. */
static int dump_check_identity(orn_impl *s, int32_t il)
{
    if (!s->dump_on) return 0;
    const int n = s->n_embd;
    float worst_v = 0.0f;
    double maxerr = 0.0;
    int32_t worst = -1;
    for (int i = 0; i < n; i++) {
        const float chk = (s->dump_hprev[i] + s->dump_attn[i]) + s->moe[i];
        const double e = fabs((double)chk - (double)s->x[i]);
        if (e > maxerr) { maxerr = e; worst = i; worst_v = chk; }
    }
    if (maxerr > s->dump_max_err) s->dump_max_err = maxerr;
    if (maxerr >= 1e-5) {
        fprintf(stderr,
                "ornith: dump SELF-CHECK FAIL L%02d: max|L%02d_h-(h_prev+attn+moe)|"
                "=%.6e at i=%d (chk=%.9g h=%.9g)\n",
                il, il, maxerr, worst, (double)worst_v, (double)s->x[worst]);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------- MoE */

static void moe_block(orn_impl *s, const ornith_layer *L, const float *hn, float *out)
{
    const int n_embd = s->n_embd;
    const int ne = s->n_expert, k = s->n_expert_used, nff = s->n_ff_exp;

    matvec(L->ffn_gate_inp, hn, s->router, 0, ne);
    softmax_inplace(s->router, ne);

    /* top-k, stable */
    for (int i = 0; i < k; i++) s->topi[i] = -1;
    float wsel[64];
    for (int e = 0; e < ne; e++) {
        float p = s->router[e];
        for (int i = 0; i < k; i++) {
            if (s->topi[i] < 0 || p > wsel[i]) {
                for (int j = k - 1; j > i; j--) { wsel[j] = wsel[j - 1]; s->topi[j] = s->topi[j - 1]; }
                wsel[i] = p; s->topi[i] = e;
                break;
            }
        }
    }
    /* llama-graph.cpp:2134-2147 renormalizes the top-k weights with the
     * denominator clamped from below at 6.103515625e-05 (2^-14). */
    double wsum = 0.0;
    for (int i = 0; i < k; i++) wsum += (double)wsel[i];
    if (wsum < 6.103515625e-05) wsum = 6.103515625e-05;
    float inv = (float)(1.0 / wsum);
    for (int i = 0; i < k; i++) wsel[i] *= inv;

    memset(out, 0, (size_t)n_embd * sizeof(float));
    for (int i = 0; i < k; i++) {
        const int e = s->topi[i];
        const float wt = wsel[i];
        matvec(L->ffn_gate_exps, hn, s->ff1, (int64_t)e * nff, nff);
        matvec(L->ffn_up_exps, hn, s->ff2, (int64_t)e * nff, nff);
        for (int j = 0; j < nff; j++) s->ff1[j] = fsilu(s->ff1[j]) * s->ff2[j];
        matvec(L->ffn_down_exps, s->ff1, s->tmp, (int64_t)e * n_embd, n_embd);
        for (int j = 0; j < n_embd; j++) out[j] += wt * s->tmp[j];
    }

    /* shared expert with sigmoid scalar gate */
    const float *gs = (const float *)L->ffn_gate_inp_shexp->data;
    float dot = 0.0f;
    for (int j = 0; j < n_embd; j++) dot += hn[j] * gs[j];
    const float sg = fsigmoid(dot);
    const int nsh = s->n_ff_shexp;
    matvec(L->ffn_gate_shexp, hn, s->ff1, 0, nsh);
    matvec(L->ffn_up_shexp, hn, s->ff2, 0, nsh);
    for (int j = 0; j < nsh; j++) s->ff1[j] = fsilu(s->ff1[j]) * s->ff2[j];
    matvec(L->ffn_down_shexp, s->ff1, s->tmp, 0, n_embd);
    for (int j = 0; j < n_embd; j++) out[j] += sg * s->tmp[j];
}

/* ----------------------------------------------------------------- layers */

static void layer_full_attn(orn_impl *s, const ornith_layer *L, int il, int32_t pos)
{
    const int n_embd = s->n_embd, nh = s->n_head, nkv = s->n_head_kv, hd = s->head_dim;
    const float eps = s->eps;

    rmsnorm(s->h, s->x, (const float *)L->attn_norm->data, n_embd, eps);
    dump_layer_row(s, il, "norm", s->h);
    matvec(L->attn_q, s->h, s->qg, 0, (int64_t)nh * hd * 2);

    /* head-interleaved: [q_h (256) | gate_h (256)] per head */
    const int hstride = 2 * hd;
    for (int h = 0; h < nh; h++) {
        memcpy(s->q + (int64_t)h * hd, s->qg + (int64_t)h * hstride, (size_t)hd * sizeof(float));
        memcpy(s->z + (int64_t)h * hd, s->qg + (int64_t)h * hstride + hd,
               (size_t)hd * sizeof(float));
    }
    const float *qtw = (const float *)L->attn_q_norm->data;
    for (int h = 0; h < nh; h++) rmsnorm(s->q + (int64_t)h * hd, s->q + (int64_t)h * hd, qtw, hd, eps);

    matvec(L->attn_k, s->h, s->kb, 0, (int64_t)nkv * hd);
    matvec(L->attn_v, s->h, s->vb, 0, (int64_t)nkv * hd);
    const float *ktw = (const float *)L->attn_k_norm->data;
    for (int h = 0; h < nkv; h++) rmsnorm(s->kb + (int64_t)h * hd, s->kb + (int64_t)h * hd, ktw, hd, eps);

    rope_apply(s, s->q, nh, hd, s->rope_dim, pos);
    rope_apply(s, s->kb, nkv, hd, s->rope_dim, pos);

    float *K = s->kvk[il], *V = s->kvv[il];
    const int64_t kvw = (int64_t)nkv * hd;
    memcpy(K + (int64_t)pos * kvw, s->kb, (size_t)kvw * sizeof(float));
    memcpy(V + (int64_t)pos * kvw, s->vb, (size_t)kvw * sizeof(float));

    const int nt = pos + 1;
    const int grp = nh / (nkv > 0 ? nkv : 1);
    const float scale = 1.0f / sqrtf((float)hd);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < nh; h++) {
        const int g = (grp > 0) ? h / grp : 0;
        float *sc = s->scores + (int64_t)h * s->n_ctx;
        const float *qh = s->q + (int64_t)h * hd;
        for (int t2 = 0; t2 < nt; t2++) {
            const float *kt = K + (int64_t)t2 * kvw + (int64_t)g * hd;
            float acc = 0.0f;
            for (int d2 = 0; d2 < hd; d2++) acc += qh[d2] * kt[d2];
            sc[t2] = acc * scale;
        }
        softmax_inplace(sc, nt);
        float *oh = s->att + (int64_t)h * hd;
        for (int d2 = 0; d2 < hd; d2++) oh[d2] = 0.0f;
        for (int t2 = 0; t2 < nt; t2++) {
            const float w = sc[t2];
            if (w == 0.0f) continue;
            const float *vt = V + (int64_t)t2 * kvw + (int64_t)g * hd;
            for (int d2 = 0; d2 < hd; d2++) oh[d2] += w * vt[d2];
        }
    }

    /* gated output: attn * sigmoid(gate), then wo */
    const int outd = nh * hd;
    for (int i = 0; i < outd; i++) s->att[i] *= fsigmoid(s->z[i]);
    matvec(L->attn_output, s->att, s->tmp, 0, n_embd);
    /* dump point: attn sublayer output, BEFORE the residual add */
    if (s->dump_on) memcpy(s->dump_attn, s->tmp, (size_t)n_embd * sizeof(float));
    dump_layer_row(s, il, "attn", s->tmp);
    for (int i = 0; i < n_embd; i++) s->x[i] += s->tmp[i];
}

static void layer_linear_attn(orn_impl *s, const ornith_layer *L, int il)
{
    const int n_embd = s->n_embd;
    const int nk = s->ssm_k_heads, nv = s->ssm_v_heads, hdim = s->ssm_head_dim;
    const int key_dim = nk * hdim;      /* 2048 */
    const int val_dim = nv * hdim;      /* 4096 */
    const int conv_dim = 2 * key_dim + val_dim; /* 8192 */
    const int ck = s->ssm_conv_k;       /* 4 */
    const float eps = s->eps;

    rmsnorm(s->h, s->x, (const float *)L->attn_norm->data, n_embd, eps);
    dump_layer_row(s, il, "norm", s->h);

    matvec(L->attn_qkv, s->h, s->qg, 0, conv_dim);
    matvec(L->attn_gate, s->h, s->z, 0, val_dim);
    matvec(L->ssm_beta, s->h, s->beta, 0, nv);
    matvec(L->ssm_alpha, s->h, s->alpha, 0, nv);

    const float *dtb = (const float *)L->ssm_dt_bias->data;
    const float *sm_a = (const float *)L->ssm_a->data;
    for (int j = 0; j < nv; j++)
        s->g[j] = fsoftplus(s->alpha[j] + dtb[j]) * sm_a[j];
    for (int j = 0; j < nv; j++) s->beta[j] = fsigmoid(s->beta[j]);

    /* causal depthwise conv, kernel 4, no bias: y[t] = sum_k x[t-ck+1+k]*w[c*ck+k] */
    const int nprev = ck - 1;
    const int convrev = getenv("ORNITH_CONVREV") != NULL;
    float *cst = s->cst[il];
    float *cin = s->conv_in;
    memcpy(cin, cst, (size_t)nprev * conv_dim * sizeof(float));
    memcpy(cin + (int64_t)nprev * conv_dim, s->qg, (size_t)conv_dim * sizeof(float));
    const float *cw = (const float *)L->ssm_conv1d->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < conv_dim; c++) {
        float acc = 0.0f;
        for (int k = 0; k < ck; k++) {
            const int kk = convrev ? (ck - 1 - k) : k;
            acc += cin[(int64_t)k * conv_dim + c] * cw[(int64_t)c * ck + kk];
        }
        s->conv_out[c] = fsilu(acc);
    }
    /* shift conv state: keep the last nprev rows */
    for (int r = 0; r < nprev; r++)
        memcpy(cst + (int64_t)r * conv_dim, cin + (int64_t)(r + 1) * conv_dim,
               (size_t)conv_dim * sizeof(float));

    float *cq = s->conv_out;                  /* q: key_dim */
    float *ck_ = s->conv_out + key_dim;       /* k: key_dim */
    const float *cv = s->conv_out + 2 * key_dim;    /* v: val_dim */

    /* per-head l2 norm on q,k */
    for (int h = 0; h < nk; h++) {
        l2norm(cq + (int64_t)h * hdim, hdim, eps);
        l2norm(ck_ + (int64_t)h * hdim, hdim, eps);
    }
    /* q scale 1/sqrt(S_k) */
    {
        static int qs_on = -1;
        if (qs_on < 0) qs_on = getenv("ORNITH_NOQSCALE") ? 0 : 1;
        float qs = qs_on ? 1.0f / sqrtf((float)hdim) : 1.0f;
        for (int j = 0; j < key_dim; j++) cq[j] *= qs;
    }

    /* ssm state update: s[a][b] per v-head */
    const int Sd = s->ssm_state;
    static int kmap = -1;
    if (kmap < 0) kmap = getenv("ORNITH_KINTERLEAVE") ? 1 : 0;
    float *ss = s->ss[il];
    float *oval = s->oval;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < nv; h++) {
        const int kh = kmap ? (h / (nv / nk)) : (h % nk);
        const float *qv = cq + (int64_t)kh * hdim;
        const float *kv = ck_ + (int64_t)kh * hdim;
        const float *vv = cv + (int64_t)h * hdim;
        float *S = ss + (int64_t)h * Sd * Sd;
        const float decay = expf(s->g[h]);
        const float bt = s->beta[h];
        float sk[512];
        /* decay */
        for (int i = 0; i < Sd * Sd; i++) S[i] *= decay;
        /* sk[b] = sum_a S[a][b] * k[a] */
        for (int b = 0; b < Sd; b++) sk[b] = 0.0f;
        for (int a = 0; a < Sd; a++) {
            const float ka = kv[a];
            const float *Sr = S + (int64_t)a * Sd;
            for (int b = 0; b < Sd; b++) sk[b] += Sr[b] * ka;
        }
        /* d[b] = (v[b] - sk[b]) * beta ; S[a][b] += k[a]*d[b] */
        float d[512];
        for (int b = 0; b < Sd; b++) d[b] = (vv[b] - sk[b]) * bt;
        for (int a = 0; a < Sd; a++) {
            const float ka = kv[a];
            float *Sr = S + (int64_t)a * Sd;
            for (int b = 0; b < Sd; b++) Sr[b] += ka * d[b];
        }
        /* o[j] = sum_i S[i][j] * q[i]  (same axis-0 contraction as sk, per contract) */
        float *o = oval + (int64_t)h * hdim;
        static int omode = -1;
        if (omode < 0) omode = getenv("ORNITH_OTRANS") ? 1 : 0;
        if (omode == 0) {
            for (int j = 0; j < Sd; j++) o[j] = 0.0f;
            for (int i = 0; i < Sd; i++) {
                const float qi = qv[i];
                const float *Sr = S + (int64_t)i * Sd;
                for (int j = 0; j < Sd; j++) o[j] += Sr[j] * qi;
            }
        } else {
            for (int i = 0; i < Sd; i++) {
                const float *Sr = S + (int64_t)i * Sd;
                float acc = 0.0f;
                for (int j = 0; j < Sd; j++) acc += Sr[j] * qv[j];
                o[i] = acc;
            }
        }
    }

    /* ssm_norm per head (weight [128]) then * silu(z) */
    const float *nw = (const float *)L->ssm_norm->data;
    for (int h = 0; h < nv; h++) {
        float *o = oval + (int64_t)h * hdim;
        rmsnorm(o, o, nw, hdim, eps);
        float *zh = s->z + (int64_t)h * hdim;
        for (int d2 = 0; d2 < hdim; d2++) o[d2] *= fsilu(zh[d2]);
    }

    matvec(L->ssm_out, oval, s->tmp, 0, n_embd);
    /* dump point: delta-net sublayer output, BEFORE the residual add */
    if (s->dump_on) memcpy(s->dump_attn, s->tmp, (size_t)n_embd * sizeof(float));
    dump_layer_row(s, il, "attn", s->tmp);
    for (int i = 0; i < n_embd; i++) s->x[i] += s->tmp[i];
}

/* -------------------------------------------------------------- lifecycle */

ornith_state *ornith_state_new(ornith_model *m, int32_t n_ctx)
{
    if (!m) return NULL;
    ornith_hparams *hp = &m->hp;
    orn_impl *s = (orn_impl *)calloc(1, sizeof(orn_impl));
    if (!s) return NULL;
    s->model = m;

    s->n_ctx = n_ctx < 8 ? 8 : n_ctx;
    s->n_past = 0;
    s->n_vocab = hp->n_vocab;
    s->n_embd = hp->n_embd;
    s->n_head = hp->n_head;
    s->n_head_kv = hp->n_head_kv;
    s->head_dim = hp->head_dim;
    s->rope_dim = hp->rope_dim;
    s->n_expert = hp->n_expert;
    s->n_expert_used = hp->n_expert_used;
    s->n_ff_exp = hp->n_ff_exp;
    s->n_ff_shexp = hp->n_ff_shexp;
    s->ssm_inner = hp->ssm_inner;
    s->ssm_state = hp->ssm_state;
    s->ssm_k_heads = hp->ssm_k_heads;
    s->ssm_v_heads = hp->ssm_v_heads;
    s->ssm_head_dim = hp->ssm_head_dim;
    s->ssm_conv_k = hp->ssm_conv_kernel;
    s->eps = (float)hp->rms_eps;

    const int half = hp->rope_dim / 2;
    for (int j = 0; j < half && j < 128; j++)
        s->inv_freq[j] = (float)pow((double)hp->rope_freq_base, -(double)j / (double)half);

    const int conv_dim = 2 * s->ssm_k_heads * s->ssm_head_dim + s->ssm_v_heads * s->ssm_head_dim;
    const int nffmax = (s->n_ff_exp > s->n_ff_shexp ? s->n_ff_exp : s->n_ff_shexp);

    s->x = (float *)calloc((size_t)hp->n_embd, sizeof(float));
    s->h = (float *)calloc((size_t)hp->n_embd, sizeof(float));
    s->qg = (float *)calloc((size_t)(conv_dim > 4096 ? conv_dim : 4096), sizeof(float));
    s->z = (float *)calloc((size_t)4096, sizeof(float));
    s->q = (float *)calloc((size_t)(hp->n_head * hp->head_dim), sizeof(float));
    s->kb = (float *)calloc((size_t)(hp->n_head_kv * hp->head_dim), sizeof(float));
    s->vb = (float *)calloc((size_t)(hp->n_head_kv * hp->head_dim), sizeof(float));
    s->att = (float *)calloc((size_t)4096, sizeof(float));
    s->tmp = (float *)calloc((size_t)hp->n_embd, sizeof(float));
    s->moe = (float *)calloc((size_t)hp->n_embd, sizeof(float));
    s->router = (float *)calloc((size_t)hp->n_expert, sizeof(float));
    s->ff1 = (float *)calloc((size_t)nffmax, sizeof(float));
    s->ff2 = (float *)calloc((size_t)nffmax, sizeof(float));
    s->scores = (float *)calloc((size_t)s->n_ctx * hp->n_head, sizeof(float));
    s->conv_in = (float *)calloc((size_t)(s->ssm_conv_k) * conv_dim, sizeof(float));
    s->conv_out = (float *)calloc((size_t)conv_dim, sizeof(float));
    s->g = (float *)calloc((size_t)s->ssm_v_heads, sizeof(float));
    s->beta = (float *)calloc((size_t)s->ssm_v_heads, sizeof(float));
    s->alpha = (float *)calloc((size_t)s->ssm_v_heads, sizeof(float));
    s->oval = (float *)calloc((size_t)hp->ssm_inner, sizeof(float));
    s->topi = (int32_t *)calloc((size_t)hp->n_expert_used + 1, sizeof(int32_t));

    /* activation dump: enabled only through ORNITH_DUMP_DIR (main.c --dump-dir). */
    const char *dd = getenv("ORNITH_DUMP_DIR");
    if (dd && *dd) {
        int len = snprintf(s->dump_dir, sizeof(s->dump_dir), "%s", dd);
        if (len < 0 || (size_t)len >= sizeof(s->dump_dir)) {
            fprintf(stderr, "ornith: dump: dir path too long: %s\n", dd);
        } else {
            s->dump_all  = getenv("ORNITH_DUMP_ALL_TOKENS") ? 1 : 0;
            s->dump_hprev = (float *)calloc((size_t)hp->n_embd, sizeof(float));
            s->dump_attn  = (float *)calloc((size_t)hp->n_embd, sizeof(float));
            if (!s->dump_hprev || !s->dump_attn) {
                fprintf(stderr, "ornith: dump: alloc failed, dump disabled\n");
            } else {
                s->dump_on = 1;
                fprintf(stderr, "ornith: dump -> %s (rows per tag: %s)\n", s->dump_dir,
                        s->dump_all ? "all tokens" : "1, newest token only");
            }
        }
    }

    for (int il = 0; il < hp->n_layer; il++) {
        if (m->layers[il].is_full_attention) {
            int64_t kvn = (int64_t)s->n_ctx * hp->n_head_kv * hp->head_dim;
            s->kvk[il] = (float *)calloc((size_t)kvn, sizeof(float));
            s->kvv[il] = (float *)calloc((size_t)kvn, sizeof(float));
        } else {
            int64_t sn = (int64_t)hp->ssm_state * hp->ssm_state * s->ssm_v_heads;
            s->ss[il] = (float *)calloc((size_t)sn, sizeof(float));
            s->cst[il] = (float *)calloc((size_t)(s->ssm_conv_k - 1) * conv_dim, sizeof(float));
        }
    }

    m->impl = s;
    return (ornith_state *)s;
}

void ornith_state_free(ornith_state *st)
{
    if (!st) return;
    orn_impl *s = (orn_impl *)st;
    if (s->model && s->model->impl == (void *)s) s->model->impl = NULL;
    ornith__impl_free((void *)st);
}

/* ------------------------------------------------------------------ eval */

static int embed_token(orn_impl *s, ornith_model *m, int32_t tok)
{
    if (tok < 0 || tok >= s->n_vocab) return -1;
    const ornith_tensor *t = m->token_embd;
    const int64_t rb = row_bytes(t);
    const void *row = (const char *)t->data + (int64_t)tok * rb;
    if (t->type == 0) {
        memcpy(s->x, row, (size_t)s->n_embd * sizeof(float));
    } else if (ornith_dequant_row(t->type, row, s->n_embd, s->x) != 0) {
        return -1;
    }
    return 0;
}

static void final_norm_logits(orn_impl *s, ornith_model *m, float *logits)
{
    rmsnorm(s->h, s->x, (const float *)m->output_norm->data, s->n_embd, s->eps);
    /* final_norm is dumped by eval_one (every position, like the other 2048-wide
     * tags); only the lm_head row stays last-token-only here. */
    matvec(m->output, s->h, logits, 0, s->n_vocab);
    /* contract: logits is always ONE row, the last token, no matter what the
     * other tags hold; hence truncate instead of append. */
    if (s->dump_on)
        dump_file_write(s, "logits", logits, 1, s->n_vocab, 0);
}

static int eval_one(orn_impl *s, ornith_model *m, int32_t tok, float *logits)
{
    if (s->n_past >= s->n_ctx) return -1;
    if (embed_token(s, m, tok) != 0) return -1;

    /* dump: fresh row set per token unless --dump-all-tokens accumulates rows */
    if (s->dump_on) {
        if (!s->dump_all) s->dump_rows = 0;
        dump_tag(s, "embd", s->x, 1, s->n_embd);
        memcpy(s->dump_hprev, s->x, (size_t)s->n_embd * sizeof(float));
    }

    const int trace = getenv("ORNITH_TRACE") != NULL;
    if (trace) {
        float mx = 0.0f;
        for (int i = 0; i < s->n_embd; i++) if (fabsf(s->x[i]) > mx) mx = fabsf(s->x[i]);
        fprintf(stderr, "trace: pos=%d embd max|x|=%.4f x0=%.4f\n", s->n_past, mx, s->x[0]);
    }

    const int32_t pos = s->n_past;
    for (int il = 0; il < m->hp.n_layer; il++) {
        const ornith_layer *L = &m->layers[il];
        if (L->is_full_attention) {
            layer_full_attn(s, L, il, pos);
        } else {
            layer_linear_attn(s, L, il);
        }
        if (trace) {
            float mx = 0.0f;
            for (int i = 0; i < s->n_embd; i++) if (fabsf(s->x[i]) > mx) mx = fabsf(s->x[i]);
            fprintf(stderr, "trace: L%-2d %s attn_out max|x|=%.4f\n", il,
                    L->is_full_attention ? "F" : "S", mx);
        }
        /* post-norm + second residual: residual taken before post_attention_norm */
        rmsnorm(s->h, s->x, (const float *)L->post_attention_norm->data, s->n_embd, s->eps);
        dump_layer_row(s, il, "postnorm", s->h);
        moe_block(s, L, s->h, s->moe);
        /* dump point: MoE output, BEFORE the residual add */
        dump_layer_row(s, il, "moe", s->moe);
        for (int i = 0; i < s->n_embd; i++) s->x[i] += s->moe[i];
        /* dump point: layer hidden state, AFTER the residual add */
        dump_layer_row(s, il, "h", s->x);
        if (dump_check_identity(s, il) != 0) return -1;
        if (s->dump_on) memcpy(s->dump_hprev, s->x, (size_t)s->n_embd * sizeof(float));
        if (trace) {
            float mx = 0.0f, mm = 0.0f;
            for (int i = 0; i < s->n_embd; i++) {
                if (fabsf(s->x[i]) > mx) mx = fabsf(s->x[i]);
                if (fabsf(s->moe[i]) > mm) mm = fabsf(s->moe[i]);
            }
            fprintf(stderr, "trace: L%-2d moe max=%.4f x max=%.4f\n", il, mm, mx);
        }
    }
    s->n_past++;
    if (s->dump_on) {
        /* output_norm output for THIS position, so final_norm is [n_tok,2048]
         * like the other 2048-wide tags even when logits is not wanted. */
        rmsnorm(s->h, s->x, (const float *)m->output_norm->data, s->n_embd, s->eps);
        dump_tag(s, "final_norm", s->h, 1, s->n_embd);
    }
    if (logits) final_norm_logits(s, m, logits);
    if (s->dump_on) {
        s->dump_rows++;
        dump_manifest(s, m->hp.n_layer);
        fprintf(stderr, "ornith: dump pos=%d rows_per_tag=%lld max_identity_err=%.3e\n",
                pos, (long long)(s->dump_all ? s->dump_rows : 1), s->dump_max_err);
    }
    return 0;
}

int ornith_eval_prompt(ornith_state *st, const int32_t *tokens, int32_t n_tokens, float *logits)
{
    orn_impl *s = (orn_impl *)st;
    if (!s || !tokens || n_tokens <= 0) return -1;
    ornith_model *m = s->model;
    if (!m) return -1;
    for (int32_t i = 0; i < n_tokens; i++) {
        int rc = eval_one(s, m, tokens[i], (i == n_tokens - 1) ? logits : NULL);
        if (rc != 0) return rc;
    }
    return 0;
}

int ornith_eval_token(ornith_state *st, int32_t token, float *logits)
{
    orn_impl *s = (orn_impl *)st;
    if (!s || !s->model) return -1;
    return eval_one(s, s->model, token, logits);
}


