/* attn_selftest.cu -- G2 self-verification for the full-attention layer and the
 * KV cache, compiled into the same bin/gpu-selftest binary as everything else.
 *
 * WHY THIS IS NOT IN selftest.cu: three GPU workers (G2 / G3 / G4) all extend
 * selftest.cu at the same time, and a full-file rewrite by one of them silently
 * deletes the others' sections (this happened once during G2).  The whole G2
 * section therefore lives here and selftest.cu only carries
 *
 *     int orn_attn_selftest_section(const char *gguf_path, int *npass, int *nfail);
 *
 * so that a lost section costs three lines to restore instead of three hundred.
 * Output format, gate convention and the device guard stay identical to the
 * rest of the binary (main() runs the guard before this is called).
 *
 * Oracle: the CPU engine's activation dump (G0 contract,
 * docs/design/07-gpu-plan.md s1).  The dump directory must hold, for every
 * full-attention layer, the MULTI-ROW variants produced by
 *
 *   ./bin/ornith-run <gguf> --ids 760,6511,314,9338,369 --n-predict 0 \
 *       --dump-all-tokens --dump-dir /tmp/dump-g2
 *
 * i.e. L%02d_norm.f32 = [n_tok, 2048] in position order, and L%02d_attn.f32 =
 * [n_tok, 2048] = the sublayer output BEFORE the residual add.  With
 * --dump-all-tokens the dump *is* the prefill sequence this section replays:
 * token t goes through orn_attn_layer_decode at pos = t, which writes its own
 * KV row and attends over 0..t, so position t is comparable row by row.  A
 * single-row dump (no --dump-all-tokens) still works but only verifies pos 0 --
 * the note prints pos=N so that is visible rather than silent.
 *
 * Input = the dumped norm row (pre_normalized = 1), so this section gates
 * B2..B11 of docs/design/01-compute-graph.md s2.2; B1 (attn_norm) is G1's
 * rmsnorm and is covered by the G1 items.
 *
 * Gate: vector-level max|d| / max|ref| < 1e-3 per layer, worst over positions.
 * Element-wise relative error is printed but NOT gated: fp32 accumulation over
 * 4096 terms cannot reach 1e-5 element-wise (G1 already hit that wall).
 *
 * Both KV storage types run for every layer: ORN_KV_F16 is the contract (fp16
 * cache) and is what the gate uses; ORN_KV_F32 is a diagnostic that separates
 * attention math from KV rounding, printed in the same line so a failure can be
 * attributed immediately.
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
#include "attn.cuh"
#include "ornith.h"

/* ggml type ids, same numbering as ornith.h */
#define G2_F32   0
#define G2_Q4K  12
#define G2_Q6K  14

#define G2_EMB       2048
#define G2_NHEAD       16
#define G2_NKV          2
#define G2_HD         256
#define G2_ROT         64
#define G2_EPS     1e-6f
#define G2_FREQ      1e7
#define G2_NLAYERS     10

static const int g2_layers[G2_NLAYERS] = { 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 };

static int g2_pass = 0;
static int g2_fail = 0;

static void g2_report(const char *name, int ok, double metric, const char *note)
{
    printf("SELFTEST|%s|status=%s|metric=%.9g|note=%s\n",
           name, ok ? "PASS" : "FAIL", metric, note);
    if (ok) g2_pass++; else g2_fail++;
    fflush(stdout);
}

static void g2_report_skip(const char *name, const char *note)
{
    printf("SELFTEST|%s|status=SKIP|metric=-1|note=%s\n", name, note);
    fflush(stdout);
}

static const char *g2_cu_err(void)
{
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? "ok" : cudaGetErrorString(e);
}

static uint32_t g2_fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static double g2_rel_err(double got, double ref, double floor_abs)
{
    const double den = (fabs(ref) > floor_abs) ? fabs(ref) : floor_abs;
    return fabs(got - ref) / den;
}

static int64_t g2_nrows_of(const ornith_tensor *t)
{
    return t->ne[1] * t->ne[2] * t->ne[3];
}

static int64_t g2_row_bytes_of(const ornith_tensor *t)
{
    const int64_t rows = g2_nrows_of(t);
    return (rows <= 0) ? 0 : (t->nbytes / rows);
}

static float *g2_read_f32(const char *dir, const char *tag, int row_elems, int *nrow)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, tag);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    const long row_bytes = (long)row_elems * 4L;
    if (sz <= 0 || row_bytes <= 0 || (sz % row_bytes) != 0) { fclose(f); return 0; }
    float *p = (float *)malloc((size_t)sz);
    if (!p) { fclose(f); return 0; }
    if (fread(p, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(p); return 0; }
    fclose(f);
    *nrow = (int)(sz / row_bytes);
    return p;
}

/* vector-level relative error (the gate) plus element-wise worst (informational) */
static void g2_metric(const float *got, const float *ref, int n, double *vrel,
                      double *erel)
{
    double amax = 0.0, dmax = 0.0;
    for (int i = 0; i < n; i++) {
        const double a = fabs((double)ref[i]);
        if (a > amax) amax = a;
        const double d = fabs((double)got[i] - (double)ref[i]);
        if (d > dmax) dmax = d;
    }
    if (amax <= 0.0) amax = 1.0;
    *vrel = dmax / amax;
    const double floor_abs = 1e-6 * amax;
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        const double e = g2_rel_err((double)got[i], (double)ref[i], floor_abs);
        if (e > worst) worst = e;
    }
    *erel = worst;
}

/* ==========================================================================
 * (a) head-interleaved split, pinned on its own:
 *     attn_q is 8192 rows = 16 heads x [q(256) | gate(256)], NOT 4096 + 4096.
 * ========================================================================== */
static void g2_test_qg_split(void)
{
    const int nh = G2_NHEAD, hd = G2_HD;
    const int nqg = nh * 2 * hd;
    const int nq  = nh * hd;

    float *qg = (float *)malloc(sizeof(float) * (size_t)nqg);
    float *q  = (float *)malloc(sizeof(float) * (size_t)nq);
    float *z  = (float *)malloc(sizeof(float) * (size_t)nq);
    float *qh = (float *)malloc(sizeof(float) * (size_t)nq);
    float *zh = (float *)malloc(sizeof(float) * (size_t)nq);
    if (!qg || !q || !z || !qh || !zh) {
        g2_report("attn_qg_split", 0, -1, "host malloc failed");
        goto done;
    }

    /* every element encodes its own index, so a wrong offset cannot alias */
    for (int i = 0; i < nqg; i++) qg[i] = (float)i * 1e-3f + 0.25f;

    {
        float *d_qg = 0, *d_q = 0, *d_z = 0;
        if (cudaMalloc(&d_qg, sizeof(float) * (size_t)nqg) != cudaSuccess ||
            cudaMalloc(&d_q, sizeof(float) * (size_t)nq) != cudaSuccess ||
            cudaMalloc(&d_z, sizeof(float) * (size_t)nq) != cudaSuccess) {
            g2_report("attn_qg_split", 0, -1, "cudaMalloc failed");
            if (d_qg) cudaFree(d_qg);
            if (d_q) cudaFree(d_q);
            if (d_z) cudaFree(d_z);
            goto done;
        }
        cudaMemcpy(d_qg, qg, sizeof(float) * (size_t)nqg, cudaMemcpyHostToDevice);
        orn_attn_split_qgate(d_qg, d_q, d_z, nh, hd);
        cudaDeviceSynchronize();
        cudaMemcpy(q, d_q, sizeof(float) * (size_t)nq, cudaMemcpyDeviceToHost);
        cudaMemcpy(z, d_z, sizeof(float) * (size_t)nq, cudaMemcpyDeviceToHost);

        for (int h = 0; h < nh; h++) {
            for (int d = 0; d < hd; d++) {
                qh[h * hd + d] = qg[h * 2 * hd + d];
                zh[h * hd + d] = qg[h * 2 * hd + hd + d];
            }
        }
        int64_t nmis = 0;
        for (int i = 0; i < nq; i++) {
            if (g2_fbits(q[i]) != g2_fbits(qh[i])) nmis++;
            if (g2_fbits(z[i]) != g2_fbits(zh[i])) nmis++;
        }
        char note[256];
        snprintf(note, sizeof(note),
                 "8192 = %d heads x [q%d | gate%d]: q at h*512+[0,256), gate at"
                 " h*512+[256,512); mismatches=%lld; err=%s",
                 nh, hd, hd, (long long)nmis, g2_cu_err());
        g2_report("attn_qg_split", nmis == 0, (double)nmis, note);

        cudaFree(d_qg); cudaFree(d_q); cudaFree(d_z);
    }
done:
    free(qg); free(q); free(z); free(qh); free(zh);
}

/* One line per intermediate, formatted exactly like tmp/g2_host_replay.c so the
 * GPU numbers can be diffed against the CPU reference with a plain diff. */
static void g2_stage_line(int il, const char *name, orn_attn_ws *ws, int stage, int cap)
{
    float *buf = (float *)malloc(sizeof(float) * (size_t)cap);
    if (!buf) return;
    const int n = orn_attn_ws_peek(ws, stage, buf, cap);
    if (n <= 0) {
        printf("INFO|g2_stage|L%02d|%s=<peek failed stage %d>\n", il, name, stage);
        free(buf);
        return;
    }
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)buf[i] * (double)buf[i];
    printf("INFO|g2_stage|L%02d|%-10s norm=%.6g [", il, name, sqrt(ss));
    for (int i = 0; i < 4 && i < n; i++) printf("%s%.6g", i ? "," : "", buf[i]);
    printf("]\n");
    free(buf);
}
/* ==========================================================================
 * (b) per-layer, per-position replay against the CPU dump
 * ========================================================================== */
/* G30: the G0 dump lives in a persistent directory produced by the CPU fp32
 * oracle (./bin/ornith-run --dump-all-tokens --dump-dir ...).  /tmp gets
 * wiped, and a half-restored survivor copy is not a reference: see
 * README-g6.md s14b and bench/G0-dump-manifest.txt. */
#define G30_G0_DUMP_DEFAULT "/home/yu/ornith-dumps/g0"

static void g2_test_layers(ornith_gguf *g)
{
    const char *dir = getenv("ORNITH_G2_DUMP");
    if (!dir || !*dir) dir = getenv("ORNITH_DUMP_DIR");
    if (!dir || !*dir) dir = G30_G0_DUMP_DEFAULT;

    char probe[600];
    snprintf(probe, sizeof(probe), "%s/L%02d_norm.f32", dir, g2_layers[0]);
    FILE *pf = fopen(probe, "rb");
    if (!pf) {
        char note[700];
        snprintf(note, sizeof(note),
                 "no dump in %s (missing L%02d_norm.f32): run ./bin/ornith-run <gguf>"
                 " --ids 760,6511,314,9338,369 --n-predict 0 --dump-all-tokens"
                 " --dump-dir %s ; ORNITH_G2_DUMP overrides the directory",
                 dir, g2_layers[0], dir);
        g2_report_skip("attn_layer", note);
        return;
    }
    fclose(pf);

    float inv_freq[G2_ROT / 2];
    for (int j = 0; j < G2_ROT / 2; j++)
        inv_freq[j] = (float)pow((double)G2_FREQ, -(double)j / (double)(G2_ROT / 2));

    const int nh = G2_NHEAD, nkv = G2_NKV, hd = G2_HD;
    const int nhd = nh * hd;

    for (int li = 0; li < G2_NLAYERS; li++) {
        const int il = g2_layers[li];
        char tag[64], tagn[64], taga[64], note[512];
        snprintf(tag,  sizeof(tag),  "attn_L%02d", il);
        snprintf(tagn, sizeof(tagn), "L%02d_norm", il);
        snprintf(taga, sizeof(taga), "L%02d_attn", il);

        static const char *suffix[7] = { "attn_q.weight", "attn_k.weight",
                                         "attn_v.weight", "attn_output.weight",
                                         "attn_q_norm.weight", "attn_k_norm.weight",
                                         "attn_norm.weight" };
        ornith_tensor *T[7];
        int missing = 0;
        for (int k = 0; k < 7; k++) {
            char nm[128];
            snprintf(nm, sizeof(nm), "blk.%d.%s", il, suffix[k]);
            T[k] = ornith_gguf_find(g, nm);
            if (!T[k]) missing = 1;
        }
        if (missing) {
            g2_report(tag, 0, -1, "layer tensors missing from the gguf");
            continue;
        }

        /* shape / type checks, before anything is allocated */
        int bad = 0;
        if (T[0]->ne[0] != G2_EMB || T[0]->ne[1] != 2 * nhd) bad = 1;
        if (T[1]->ne[0] != G2_EMB || T[1]->ne[1] != nkv * hd) bad = 1;
        if (T[2]->ne[0] != G2_EMB || T[2]->ne[1] != nkv * hd) bad = 1;
        if (T[3]->ne[0] != nhd    || T[3]->ne[1] != G2_EMB) bad = 1;
        if (T[4]->ne[0] != hd || T[4]->type != G2_F32) bad = 1;
        if (T[5]->ne[0] != hd || T[5]->type != G2_F32) bad = 1;
        if (T[6]->ne[0] != G2_EMB || T[6]->type != G2_F32) bad = 1;
        for (int k = 0; k < 4; k++)
            if (T[k]->type != G2_Q4K && T[k]->type != G2_Q6K) bad = 1;
        if (bad) {
            g2_report(tag, 0, -1, "unexpected tensor shape/type for this layer");
            continue;
        }

        int n_norm = 0, n_ref = 0;
        float *h_norm = g2_read_f32(dir, tagn, G2_EMB, &n_norm);
        float *h_ref  = g2_read_f32(dir, taga, G2_EMB, &n_ref);
        if (!h_norm || !h_ref || n_norm <= 0 || n_norm != n_ref) {
            snprintf(note, sizeof(note),
                     "dump rows unreadable or mismatched (%d vs %d)", n_norm, n_ref);
            g2_report(tag, 0, -1, note);
            free(h_norm); free(h_ref);
            continue;
        }
        const int nt = n_norm;
        if (nt > 4096) {
            g2_report(tag, 0, -1, "dump has an implausible row count");
            free(h_norm); free(h_ref);
            continue;
        }

        /* the API takes DEVICE activations: upload the whole norm block once
         * and hand out row pointers (2048 floats = 8192 B, so every row stays
         * 16-byte aligned for the float4 loads in the GEMV kernels).
         * Passing the host buffer here was the G2 window-1 bug. */
        void  *d_w[4] = { 0, 0, 0, 0 };
        float *d_v[3] = { 0, 0, 0 };
        float *d_x = 0;
        int alloc_ok = 1;
        for (int k = 0; k < 4 && alloc_ok; k++) {
            const int64_t nb  = g2_row_bytes_of(T[k]) * g2_nrows_of(T[k]);
            if (cudaMalloc(&d_w[k], (size_t)nb) != cudaSuccess) alloc_ok = 0;
            else cudaMemcpy(d_w[k], T[k]->data, (size_t)nb, cudaMemcpyHostToDevice);
        }
        const int64_t vn[3] = { hd, hd, G2_EMB };
        for (int k = 0; k < 3 && alloc_ok; k++) {
            if (cudaMalloc(&d_v[k], sizeof(float) * (size_t)vn[k]) != cudaSuccess) alloc_ok = 0;
            else cudaMemcpy(d_v[k], T[4 + k]->data, sizeof(float) * (size_t)vn[k],
                            cudaMemcpyHostToDevice);
        }
        if (alloc_ok &&
            cudaMalloc(&d_x, sizeof(float) * (size_t)nt * G2_EMB) == cudaSuccess) {
            cudaMemcpy(d_x, h_norm, sizeof(float) * (size_t)nt * G2_EMB,
                       cudaMemcpyHostToDevice);
        } else {
            alloc_ok = 0;
        }
        if (!alloc_ok) {
            g2_report(tag, 0, -1, "cudaMalloc / upload failed");
            for (int k = 0; k < 4; k++) if (d_w[k]) cudaFree(d_w[k]);
            for (int k = 0; k < 3; k++) if (d_v[k]) cudaFree(d_v[k]);
            if (d_x) cudaFree(d_x);
            free(h_norm); free(h_ref);
            continue;
        }

        /* one INFO line per layer: the ggml types and shapes actually in play,
         * so an -17 (GEMV dispatch) can never again be a guessing game */
        printf("INFO|g2_layer|L%02d|q=t%d[%lldx%lld] k=t%d[%lldx%lld] v=t%d[%lldx%lld]"
               " o=t%d[%lldx%lld]|qnorm=%lld knorm=%lld anorm=%lld|rows=%d\n",
               il,
               T[0]->type, (long long)T[0]->ne[0], (long long)T[0]->ne[1],
               T[1]->type, (long long)T[1]->ne[0], (long long)T[1]->ne[1],
               T[2]->type, (long long)T[2]->ne[0], (long long)T[2]->ne[1],
               T[3]->type, (long long)T[3]->ne[0], (long long)T[3]->ne[1],
               (long long)T[4]->ne[0], (long long)T[5]->ne[0], (long long)T[6]->ne[0],
               nt);
        fflush(stdout);

        orn_attn_w w;
        w.wq = d_w[0]; w.type_q = T[0]->type;
        w.wk = d_w[1]; w.type_k = T[1]->type;
        w.wv = d_w[2]; w.type_v = T[2]->type;
        w.wo = d_w[3]; w.type_o = T[3]->type;
        w.attn_norm = d_v[2];
        w.q_norm    = d_v[0];
        w.k_norm    = d_v[1];

        /* fp16 KV = the contract; fp32 KV = the same math without KV rounding */
        const int kvt[2] = { ORN_KV_F16, ORN_KV_F32 };
        orn_attn_ws *lastws = 0;   /* fp16 pass, kept for the stage dump */
        void        *lastkv = 0;
        double vrel[2] = { -1.0, -1.0 }, erel[2] = { -1.0, -1.0 };
        int okall = 1;

        for (int m = 0; m < 2 && okall; m++) {
            void *kv = orn_kv_new(ORNITH_MAX_LAYERS, nt, nkv, hd, kvt[m]);
            orn_attn_ws *ws = orn_attn_ws_new(nt, nh, nkv, hd, G2_EMB);
            float *d_out = 0;
            float *h_out = (float *)malloc(sizeof(float) * (size_t)nt * G2_EMB);
            if (!kv || !ws || !h_out ||
                cudaMalloc(&d_out, sizeof(float) * (size_t)G2_EMB) != cudaSuccess ||
                orn_attn_ws_set_inv_freq(ws, inv_freq, G2_ROT) != 0) {
                g2_report(tag, 0, -1, "device allocation / inv_freq upload failed");
                okall = 0;
            } else {
                if (m == 0) orn_attn_ws_set_debug(ws, 1);   /* snapshot att pre-gate */
                double wv = 0.0, we = 0.0;
                for (int t = 0; t < nt; t++) {
                    /* d_x + t*EMB: device row, NOT h_norm (see above) */
                    const int rc = orn_attn_layer_decode(&w, d_x + (size_t)t * G2_EMB, 1,
                                                         d_out, kv, il, t, ws, G2_EMB,
                                                         nh, nkv, hd, G2_ROT, inv_freq,
                                                         G2_EPS);
                    if (rc == 0 && m == 0 && t == 0 && getenv("ORNITH_G2_STAGES")) {
                        /* nt == 1: softmax is exactly 1, so the PV output must be
                         * V[0] bit for bit.  Any difference isolates attn_pv. */
                        float *a0 = (float *)malloc(sizeof(float) * (size_t)2 * G2_EMB);
                        float *v0 = (float *)malloc(sizeof(float) * (size_t)2 * G2_EMB);
                        if (a0 && v0 &&
                            orn_attn_ws_peek(ws, 7, a0, 2 * G2_EMB) > 0 &&
                            orn_attn_ws_peek(ws, 5, v0, 2 * G2_EMB) > 0) {
                            int nmis = 0;
                            double amax = 0.0, dmax = 0.0, n0 = 0.0, npv = 0.0;
                            for (int i = 0; i < G2_NHEAD * G2_HD; i++) {
                                const double d = fabs((double)a0[i] - (double)v0[i]);
                                const double a = fabs((double)v0[i]);
                                if (a > amax) amax = a;
                                if (d > dmax) dmax = d;
                                if (d != 0.0) nmis++;
                                npv += (double)a0[i] * (double)a0[i];
                                n0  += (double)v0[i] * (double)v0[i];
                            }
                            printf("INFO|g2_stage|L%02d|pos0_pv: att norm=%.6g vs v norm=%.6g"
                                   " maxabsdiff=%.3e mismatches=%d/%d\n",
                                   il, sqrt(npv), sqrt(n0), dmax, nmis, G2_NHEAD * G2_HD);
                        }
                        free(a0); free(v0);
                    }
                    if (rc != 0) {
                        snprintf(note, sizeof(note),
                                 "orn_attn_layer_decode rc=%d at pos %d (kv_n_ctx=%d"
                                 " ws_ctx=%d) -- see the ATTN_ERR line on stderr",
                                 rc, t, orn_kv_n_ctx(kv), nt);
                        g2_report(tag, 0, -1, note);
                        okall = 0;
                        break;
                    }
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        snprintf(note, sizeof(note), "kernel failure at pos %d: %s",
                                 t, g2_cu_err());
                        g2_report(tag, 0, -1, note);
                        okall = 0;
                        break;
                    }
                    cudaMemcpy(h_out + (size_t)t * G2_EMB, d_out,
                               sizeof(float) * G2_EMB, cudaMemcpyDeviceToHost);
                    double v1 = 0.0, e1 = 0.0;
                    g2_metric(h_out + (size_t)t * G2_EMB, h_ref + (size_t)t * G2_EMB,
                              G2_EMB, &v1, &e1);
                    if (v1 > wv) wv = v1;
                    if (e1 > we) we = e1;
                }
                vrel[m] = wv;
                erel[m] = we;
            }
            cudaFree(d_out);
            if (m == 0) { lastws = ws; lastkv = kv; }   /* free after the stage dump */
            else { orn_attn_ws_free(ws); orn_kv_free(kv); }
            free(h_out);
        }

        if (okall && getenv("ORNITH_G2_STAGES")) {
            /* GPU intermediates of the last position, for diffing against the
             * CPU replay: q / k[0] / v[0] / z / att-pre-gate / softmax / out.
             * k and v are printed for KV head 0 only, like the reference. */
            printf("INFO|g2_stage|L%02d|-- intermediates at pos %d (nt=%d) --\n", il, nt - 1, nt);
            g2_stage_line(il, "q",         lastws, 3, 2 * G2_EMB);
            {
                float *kb = (float *)malloc(sizeof(float) * (size_t)G2_HD * 2);
                if (kb) {
                    if (orn_attn_ws_peek(lastws, 4, kb, G2_HD * 2) == G2_HD * 2) {
                        double ss = 0.0;
                        for (int i = 0; i < G2_HD; i++) ss += (double)kb[i] * (double)kb[i];
                        printf("INFO|g2_stage|L%02d|%-10s norm=%.6g [%.6g,%.6g,%.6g,%.6g]\n",
                               il, "k[0]", sqrt(ss), kb[0], kb[1], kb[2], kb[3]);
                    }
                    if (orn_attn_ws_peek(lastws, 5, kb, G2_HD * 2) == G2_HD * 2) {
                        double ss = 0.0;
                        for (int i = 0; i < G2_HD; i++) ss += (double)kb[i] * (double)kb[i];
                        printf("INFO|g2_stage|L%02d|%-10s norm=%.6g [%.6g,%.6g,%.6g,%.6g]\n",
                               il, "v[0]", sqrt(ss), kb[0], kb[1], kb[2], kb[3]);
                    }
                    free(kb);
                }
            }
            g2_stage_line(il, "z(gate)",  lastws, 6, 2 * G2_EMB);
            g2_stage_line(il, "att[pregt]", lastws, 7, 2 * G2_EMB);
            {
                float *sc = (float *)malloc(sizeof(float) * (size_t)nt * G2_NHEAD);
                if (sc && orn_attn_ws_peek(lastws, 9, sc, nt * G2_NHEAD) > 0)
                    printf("INFO|g2_stage|L%02d|%-10s [%.6f,%.6f,%.6f,%.6f]  (head 0)\n",
                           il, "softmax", sc[0],
                           nt > 1 ? sc[1] : 0.0f, nt > 2 ? sc[2] : 0.0f, nt > 3 ? sc[3] : 0.0f);
                free(sc);
            }
            g2_stage_line(il, "out", lastws, 8, 2 * G2_EMB);
            {
                /* Is the damping uniform over heads?  A partial write shows up
                 * as some heads ~0; a data/reduction bug as all heads scaled. */
                float *att = (float *)malloc(sizeof(float) * (size_t)2 * G2_EMB);
                if (att && orn_attn_ws_peek(lastws, 7, att, 2 * G2_EMB) > 0) {
                    /* "all/first32": if only the first 32 dims of a head carry
                     * energy, the warp-0-style write bug is back */
                    printf("INFO|g2_stage|L%02d|att_head_norms all/first32 [", il);
                    for (int hh = 0; hh < G2_NHEAD; hh++) {
                        double ss = 0.0, s32 = 0.0;
                        for (int i = 0; i < G2_HD; i++) {
                            const double v = (double)att[hh * G2_HD + i];
                            ss += v * v;
                            if (i < 32) s32 += v * v;
                        }
                        printf("%s%.4g/%.4g", hh ? "," : "", sqrt(ss), sqrt(s32));
                    }
                    printf("]\n");
                }
                free(att);
            }
            {
                /* write->read round trip of the KV cache itself: must equal the
                 * v/k stage printed above (up to fp16 rounding) */
                float *rb = (float *)malloc(sizeof(float) * (size_t)G2_HD * 2);
                if (rb) {
                    if (orn_kv_row_to_host(lastkv, il, nt - 1, 1, rb, G2_HD * 2) > 0) {
                        double ss = 0.0;
                        for (int i = 0; i < G2_HD; i++) ss += (double)rb[i] * (double)rb[i];
                        printf("INFO|g2_stage|L%02d|%-10s norm=%.6g [%.6g,%.6g,%.6g,%.6g]\n",
                               il, "kvV[pos]", sqrt(ss), rb[0], rb[1], rb[2], rb[3]);
                    } else {
                        printf("INFO|g2_stage|L%02d|kvV[pos]=<readback failed>\n", il);
                    }
                    if (orn_kv_row_to_host(lastkv, il, nt - 1, 0, rb, G2_HD * 2) > 0) {
                        double ss = 0.0;
                        for (int i = 0; i < G2_HD; i++) ss += (double)rb[i] * (double)rb[i];
                        printf("INFO|g2_stage|L%02d|%-10s norm=%.6g [%.6g,%.6g,%.6g,%.6g]\n",
                               il, "kvK[pos]", sqrt(ss), rb[0], rb[1], rb[2], rb[3]);
                    }
                    free(rb);
                }
            }
        }

        if (lastws) { orn_attn_ws_free(lastws); lastws = 0; }
        if (lastkv) { orn_kv_free(lastkv); lastkv = 0; }

        if (okall) {
            snprintf(note, sizeof(note),
                     "pos=%d replay of %s/%s; q/gate head-interleaved, per-head norm"
                     " before RoPE, GQA 8:1, scale=1/16, sigmoid gate; gate vec_rel"
                     " <1e-3; kv16=%.3e kv32=%.3e (elem16_max=%.3g); err=%s",
                     nt, dir, tagn, vrel[0], vrel[1], erel[0], g2_cu_err());
            g2_report(tag, vrel[0] >= 0.0 && vrel[0] < 1e-3, vrel[0], note);
        }

        for (int k = 0; k < 4; k++) if (d_w[k]) cudaFree(d_w[k]);
        for (int k = 0; k < 3; k++) if (d_v[k]) cudaFree(d_v[k]);
        if (d_x) cudaFree(d_x);
        free(h_norm); free(h_ref);
    }
}

/* ================================================================ entry ==== */

extern "C" int orn_attn_selftest_section(const char *gguf_path, int *npass, int *nfail)
{
    g2_pass = 0;
    g2_fail = 0;

    printf("INFO|g2|attention layer (decode q_len=1) + KV cache; dump dir=%s\n",
           getenv("ORNITH_G2_DUMP") ? getenv("ORNITH_G2_DUMP")
           : (getenv("ORNITH_DUMP_DIR") ? getenv("ORNITH_DUMP_DIR") : G30_G0_DUMP_DEFAULT));

    g2_test_qg_split();

    ornith_gguf *g = ornith_gguf_open(gguf_path);
    if (!g) {
        g2_report("attn_layer", 0, -1, "cannot open the gguf for the layer replay");
    } else {
        g2_test_layers(g);
        ornith_gguf_close(g);
    }

    if (npass) *npass = g2_pass;
    if (nfail) *nfail = g2_fail;
    return g2_fail == 0 ? 0 : 1;
}

