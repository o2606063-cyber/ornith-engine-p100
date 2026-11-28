/* main_gpu.cu -- bin/ornith-gpu: one command that runs the G5 whole-model GPU
 * driver and compares it token by token against the CPU oracle.  ASCII only.
 *
 * Usage (everything after the GGUF is optional):
 *
 *   bin/ornith-gpu <gguf> --ids 760,6511,314 --n-predict 32
 *                        [--n-ctx N] [--prompt "text"] [--nobos]
 *                        [--dump-cuda DIR] [--parity-out PATH] [--case NAME]
 *                        [--sparse-moe] [--verbose] [--cpu-only] [--gpu-only]
 *                        [--stop-at-eos]
 *
 * Default behaviour is the G5 gate:
 *   1. prefill the prompt on the GPU, greedily extend by --n-predict tokens;
 *   2. do the same on the CPU reference (engine/src/forward.c, the W2-verified
 *      oracle -- 635 ms/token, so keep --n-predict short);
 *   3. print both gen_ids lists and G5 RESULT|...|gen_ids_equal=YES/NO.
 *
 * --cpu-only skips the GPU entirely (useful to produce a reference dump or to
 * check the oracle itself without a P100 in the box).  --gpu-only skips the CPU
 * leg (use it for timing runs in a window).
 *
 * Exit codes: 0 pass, 1 mismatch/failure, 2 usage, 3 not a P100.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "model_gpu.cuh"

#define G5_MAX_PROMPT 8192
#define G5_TOPK       5

static double g5_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int32_t parse_ids(const char *s, int32_t *out, int32_t cap)
{
    if (!s || !*s) return -1;
    char *copy = strdup(s);
    if (!copy) return -1;
    int32_t n = 0;
    char *p = copy;
    while (p && *p && n < cap) {
        char *q = strchr(p, ',');
        if (q) *q = 0;
        while (*p == ' ' || *p == '\t') p++;
        if (*p) out[n++] = (int32_t)strtol(p, NULL, 10);
        p = q ? q + 1 : NULL;
    }
    free(copy);
    return n > 0 ? n : -1;
}

static int32_t argmax_f32(const float *v, int32_t n)
{
    int32_t best = 0;
    float bv = v[0];
    for (int32_t i = 1; i < n; i++)
        if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

/* top-k by value, descending; ties keep the smaller id */
static void topk_f32(const float *v, int32_t n, int k, int32_t *ids, float *vals)
{
    for (int j = 0; j < k; j++) { ids[j] = -1; vals[j] = -INFINITY; }
    for (int32_t i = 0; i < n; i++) {
        const float x = v[i];
        if (!(x == x)) continue;
        if (x <= vals[k - 1]) continue;
        int j = k - 1;
        while (j > 0 && vals[j - 1] < x) { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j--; }
        vals[j] = x;
        ids[j] = i;
    }
}

static double logsumexp_f32(const float *v, int32_t n)
{
    float mx = -INFINITY;
    for (int32_t i = 0; i < n; i++) if (v[i] == v[i] && v[i] > mx) mx = v[i];
    if (!(mx > -INFINITY)) return 0.0;
    double sum = 0.0;
    for (int32_t i = 0; i < n; i++) {
        const double d = (double)v[i] - (double)mx;
        if (d > -745.0) sum += exp(d);
    }
    if (!(sum > 0.0)) sum = 1.0;
    return (double)mx + log(sum);
}

/* ------------------------------------------------------------------ config */

typedef struct {
    const char *gguf;
    const char *ids;
    const char *prompt;
    const char *dump_dir;
    const char *parity_out;
    const char *case_name;
    int32_t n_predict;
    int32_t n_ctx;
    int     sparse_moe;
    int     verbose;
    int     kv_f16;
    int     cpu_only;
    int     gpu_only;
    int     nobos;
    int     stop_at_eos;
} g5_args;

static void usage(const char *argv0)
{
    fprintf(stderr,
        "usage: %s <gguf> [--ids a,b,c | --prompt \"...\"] [--n-predict N] [--n-ctx N]\n"
        "         [--dump-cuda DIR] [--parity-out PATH] [--case NAME]\n"
        "         [--sparse-moe] [--verbose] [--kv-f16] [--cpu-only] [--gpu-only]\n"
        "         [--nobos] [--stop-at-eos]\n"
        "  --ids         token ids, bypasses the tokenizer (needed for a clean\n"
        "                bit-for-bit comparison; the tokenizer is a CPU component)\n"
        "  --n-predict   greedy tokens to generate (default 32)\n"
        "  --n-ctx       context capacity (default n_prompt + n_predict + 8)\n"
        "  --dump-cuda   write the G0 tag set (embd, L%02d_norm/attn/postnorm/moe/h,\n"
        "                final_norm, logits + manifest.jsonl) into DIR, so it can be\n"
        "                diffed against the CPU --dump-dir output tag by tag\n"
        "  --parity-out  write one jsonl record in the parity-contract schema\n"
        "  --sparse-moe  upload only the top-k expert slabs per layer (~30x less\n"
        "                PCIe traffic, same numbers; see README-g5.md)\n"
        "  --verbose     per-layer / per-step INFO lines on stderr\n"
        "  --kv-f16      store the KV cache as fp16 (default fp32 = parity mode;\n"
        "                fp16 halves the cache but perturbs the scores)\n"
        "  --cpu-only    CPU oracle only (no GPU, no P100 needed)\n"
        "  --gpu-only    GPU only (no in-process CPU comparison)\n"
        "  --stop-at-eos stop both legs at the tokenizer's eos (default: ignore)\n",
        argv0);
}

/* ----------------------------------------------------------------- GPU leg */

typedef struct {
    int32_t *ids;
    int32_t  n;
    int32_t  n_steps;
    int32_t  step_pos[64];
    int32_t  step_ids[64][G5_TOPK];
    double   step_lp[64][G5_TOPK];
} g5_gen;

static int gpu_run(const g5_args *a, const ornith_model *m, int32_t n_ctx,
                   const int32_t *prompt, int32_t n_prompt, g5_gen *out,
                   double *elapsed)
{
    orn_gpu_opt opt;
    orn_gpu_opt_init(&opt);
    opt.n_ctx = n_ctx;
    opt.sparse_moe = a->sparse_moe;
    opt.verbose = a->verbose;
    opt.kv_f16 = a->kv_f16;
    opt.dump_dir = a->dump_dir;

    orn_gpu_model *g = orn_gpu_open(m, &opt);
    if (!g) {
        fprintf(stderr, "ornith-gpu: GPU open failed\n");
        return -1;
    }
    const int32_t nv = m->hp.n_vocab;
    float *logits = (float *)malloc((size_t)nv * sizeof(float));
    if (!logits) { orn_gpu_close(g); return -1; }

    const double t0 = g5_now();
    int rc = 0;
    int32_t pos = 0;
    for (int32_t i = 0; i < n_prompt && rc == 0; i++, pos++) {
        rc = orn_gpu_eval_token(g, prompt[i], pos, logits, nv);
        if (rc != 0)
            fprintf(stderr, "ornith-gpu: prefill failed at token %d (rc=%d: %s)\n",
                    i, rc, orn_gpu_last_error(g));
    }

    out->n = 0;
    out->n_steps = 0;
    for (int32_t i = 0; i < a->n_predict && rc == 0; i++) {
        if (out->n_steps < 64) {
            g5_gen *o = out;
            const int32_t s = o->n_steps++;
            float vals[G5_TOPK];
            int32_t ids[G5_TOPK];
            topk_f32(logits, nv, G5_TOPK, ids, vals);
            const double lse = logsumexp_f32(logits, nv);
            o->step_pos[s] = pos;
            for (int j = 0; j < G5_TOPK; j++) {
                o->step_ids[s][j] = ids[j];
                o->step_lp[s][j] = (ids[j] >= 0) ? (double)vals[j] - lse : 0.0;
            }
        }
        const int32_t nxt = argmax_f32(logits, nv);
        out->ids[out->n++] = nxt;
        if (i + 1 < a->n_predict) {
            rc = orn_gpu_eval_token(g, nxt, pos, logits, nv);
            if (rc != 0)
                fprintf(stderr, "ornith-gpu: eval failed at step %d (rc=%d: %s)\n",
                        i, rc, orn_gpu_last_error(g));
            pos++;
        }
    }
    *elapsed = g5_now() - t0;

    fprintf(stderr, "ornith-gpu: gpu  %d prompt + %d gen tok in %.2f s (%.1f ms/token)\n",
            n_prompt, out->n, *elapsed,
            1000.0 * *elapsed / (double)(n_prompt + out->n > 0 ? n_prompt + out->n : 1));
    fprintf(stderr, "ornith-gpu: vram~%.1f MiB  last_error=%s\n",
            (double)orn_gpu_vram_bytes(g) / 1048576.0,
            orn_gpu_last_error(g)[0] ? orn_gpu_last_error(g) : "(none)");

    free(logits);
    orn_gpu_close(g);
    return rc;
}

/* ----------------------------------------------------------------- CPU leg */

static int cpu_run(ornith_model *m, int32_t n_ctx, const int32_t *prompt,
                   int32_t n_prompt, int32_t n_predict, g5_gen *out, double *elapsed,
                   int stop_at_eos, int32_t eos)
{
    ornith_state *st = ornith_state_new(m, n_ctx);
    if (!st) { fprintf(stderr, "ornith-gpu: cpu state alloc failed\n"); return -1; }
    const int32_t nv = m->hp.n_vocab;
    float *logits = (float *)malloc((size_t)nv * sizeof(float));
    if (!logits) { ornith_state_free(st); return -1; }

    const double t0 = g5_now();
    int rc = ornith_eval_prompt(st, prompt, n_prompt, logits);
    out->n = 0;
    out->n_steps = 0;
    int32_t pos = n_prompt;
    for (int32_t i = 0; i < n_predict && rc == 0; i++) {
        if (out->n == 0 || 1) {                       /* keep every step's top-5 */
            if (out->n_steps < 64) {
                float vals[G5_TOPK];
                int32_t ids[G5_TOPK];
                topk_f32(logits, nv, G5_TOPK, ids, vals);
                const double lse = logsumexp_f32(logits, nv);
                const int32_t s = out->n_steps++;
                out->step_pos[s] = pos + out->n;
                for (int j = 0; j < G5_TOPK; j++) {
                    out->step_ids[s][j] = ids[j];
                    out->step_lp[s][j] = (ids[j] >= 0) ? (double)vals[j] - lse : 0.0;
                }
            }
        }
        const int32_t nxt = argmax_f32(logits, nv);
        if (stop_at_eos && eos >= 0 && nxt == eos) break;
        out->ids[out->n++] = nxt;
        if (i + 1 < n_predict) rc = ornith_eval_token(st, nxt, logits);
    }
    *elapsed = g5_now() - t0;

    fprintf(stderr, "ornith-gpu: cpu  %d prompt + %d gen tok in %.2f s (%.1f ms/token)\n",
            n_prompt, out->n, *elapsed,
            1000.0 * *elapsed / (double)(n_prompt + out->n > 0 ? n_prompt + out->n : 1));

    free(logits);
    ornith_state_free(st);
    return rc;
}

/* ------------------------------------------------------------------- main */

static void print_ids(const char *who, const g5_gen *g)
{
    fprintf(stderr, "ornith-gpu: %s gen_ids (%d):", who, g->n);
    for (int32_t i = 0; i < g->n && i < 64; i++) fprintf(stderr, " %d", g->ids[i]);
    if (g->n > 64) fprintf(stderr, " ...");
    fprintf(stderr, "\n");
}

static int write_parity(const g5_args *a, const int32_t *prompt, int32_t n_prompt,
                        const g5_gen *g)
{
    if (!a->parity_out) return 0;
    FILE *f = fopen(a->parity_out, "w");
    if (!f) { fprintf(stderr, "ornith-gpu: cannot open %s\n", a->parity_out); return -1; }
    fputs("{\"case\":\"", f);
    fputs(a->case_name ? a->case_name : "g5", f);
    fputs("\",\"prompt_ids\":[", f);
    for (int32_t i = 0; i < n_prompt; i++) fprintf(f, "%s%d", i ? "," : "", prompt[i]);
    fprintf(f, "],\"n_predict\":%d,\"steps\":[", a->n_predict);
    for (int32_t i = 0; i < g->n_steps; i++) {
        fprintf(f, "%s{\"pos\":%d,\"top\":[", i ? "," : "", g->step_pos[i]);
        for (int j = 0; j < G5_TOPK; j++)
            fprintf(f, "%s[%d,%.6f]", j ? "," : "", g->step_ids[i][j], g->step_lp[i][j]);
        fputs("]}", f);
    }
    fputs("],\"gen_ids\":[", f);
    for (int32_t i = 0; i < g->n; i++) fprintf(f, "%s%d", i ? "," : "", g->ids[i]);
    fputs("],\"vendor\":\"ornith-self\",\"build\":\"g5-gpu\",\"ngl\":1}\n", f);
    const int bad = (fclose(f) != 0);
    if (bad) fprintf(stderr, "ornith-gpu: write error on %s\n", a->parity_out);
    else fprintf(stderr, "ornith-gpu: wrote %s (%d gen tokens)\n", a->parity_out, g->n);
    return bad ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(argv[0]); return 2; }

    g5_args a;
    memset(&a, 0, sizeof(a));
    a.gguf = argv[1];
    a.n_predict = 0;

    for (int i = 2; i < argc; i++) {
        const char *s = argv[i];
        if      (!strcmp(s, "--ids") && i + 1 < argc)        a.ids = argv[++i];
        else if (!strcmp(s, "--prompt") && i + 1 < argc)     a.prompt = argv[++i];
        else if (!strcmp(s, "--n-predict") && i + 1 < argc)  a.n_predict = atoi(argv[++i]);
        else if (!strcmp(s, "--n-ctx") && i + 1 < argc)      a.n_ctx = atoi(argv[++i]);
        else if (!strcmp(s, "--dump-cuda") && i + 1 < argc)  a.dump_dir = argv[++i];
        else if (!strcmp(s, "--parity-out") && i + 1 < argc) a.parity_out = argv[++i];
        else if (!strcmp(s, "--case") && i + 1 < argc)       a.case_name = argv[++i];
        else if (!strcmp(s, "--sparse-moe"))                 a.sparse_moe = 1;
        else if (!strcmp(s, "--verbose"))                    a.verbose = 1;
        else if (!strcmp(s, "--kv-f16"))                     a.kv_f16 = 1;
        else if (!strcmp(s, "--cpu-only"))                   a.cpu_only = 1;
        else if (!strcmp(s, "--gpu-only"))                   a.gpu_only = 1;
        else if (!strcmp(s, "--nobos"))                      a.nobos = 1;
        else if (!strcmp(s, "--stop-at-eos"))                a.stop_at_eos = 1;
        else {
            fprintf(stderr, "ornith-gpu: unknown option %s\n", s);
            usage(argv[0]);
            return 2;
        }
    }
    if (a.n_predict <= 0) a.n_predict = 32;

    /* The GPU leg is the thing under test, so the device guard comes first: a
     * run on anything but a P100 has no meaning (W1 lost a window to that). */
    if (!a.cpu_only) {
        if (orn_gpu_device_guard() != 0) {
            fprintf(stderr, "ornith-gpu: refusing to run: no Tesla P100 (exit 3)\n");
            return 3;
        }
    }

    const double t_load = g5_now();
    ornith_model *m = ornith_model_load(a.gguf);
    if (!m) return 1;
    fprintf(stderr, "ornith-gpu: loaded %s in %.2f s\n", a.gguf, g5_now() - t_load);

    /* ---- prompt tokens -------------------------------------------------- */
    int32_t prompt[G5_MAX_PROMPT];
    int32_t n_prompt = 0;
    ornith_tokenizer *tk = NULL;
    if (a.ids) {
        n_prompt = parse_ids(a.ids, prompt, G5_MAX_PROMPT);
        if (n_prompt <= 0) { fprintf(stderr, "ornith-gpu: bad --ids\n"); return 2; }
    } else {
        if (!a.prompt) { fprintf(stderr, "ornith-gpu: need --ids or --prompt\n"); usage(argv[0]); return 2; }
        tk = ornith_tokenizer_new(m->gguf);
        if (!tk) { fprintf(stderr, "ornith-gpu: tokenizer init failed\n"); return 1; }
        const int n = ornith_tokenize(tk, a.prompt, a.nobos ? 0 : 1, prompt, G5_MAX_PROMPT);
        if (n <= 0) { fprintf(stderr, "ornith-gpu: tokenize failed\n"); return 1; }
        n_prompt = n;
    }
    const int32_t eos = tk ? ornith_token_eos(tk) : -1;

    int32_t n_ctx = a.n_ctx;
    if (n_ctx <= 0) n_ctx = n_prompt + a.n_predict + 8;
    if (n_ctx < n_prompt + a.n_predict + 2) n_ctx = n_prompt + a.n_predict + 2;

    fprintf(stderr, "ornith-gpu: prompt=%d tokens n_predict=%d ctx=%d ids:", n_prompt,
            a.n_predict, n_ctx);
    for (int32_t i = 0; i < n_prompt && i < 32; i++) fprintf(stderr, " %d", prompt[i]);
    fprintf(stderr, "%s\n", n_prompt > 32 ? " ..." : "");

    g5_gen *gres = (g5_gen *)calloc(1, sizeof(g5_gen));
    g5_gen *cres = (g5_gen *)calloc(1, sizeof(g5_gen));
    gres->ids = (int32_t *)calloc((size_t)a.n_predict + 1, sizeof(int32_t));
    cres->ids = (int32_t *)calloc((size_t)a.n_predict + 1, sizeof(int32_t));
    if (!gres || !cres || !gres->ids || !cres->ids) return 1;

    int rc = 0;
    double t_gpu = 0.0, t_cpu = 0.0;

    if (!a.cpu_only) {
        rc = gpu_run(&a, m, n_ctx, prompt, n_prompt, gres, &t_gpu);
        if (rc != 0) {
            fprintf(stderr, "G5 RESULT|status=GPU_FAIL|rc=%d\n", rc);
            return 1;
        }
        print_ids("gpu", gres);
        if (write_parity(&a, prompt, n_prompt, gres) != 0) return 1;
    }

    if (!a.gpu_only) {
        const int crc = cpu_run(m, n_ctx, prompt, n_prompt, a.n_predict, cres, &t_cpu,
                                a.stop_at_eos, eos);
        if (crc != 0) {
            fprintf(stderr, "G5 RESULT|status=CPU_FAIL\n");
            return 1;
        }
        print_ids("cpu", cres);
    }

    int pass = 1, first_diff = -1;
    if (!a.cpu_only && !a.gpu_only) {
        const int32_t n = gres->n < cres->n ? gres->n : cres->n;
        for (int32_t i = 0; i < n; i++) {
            if (gres->ids[i] != cres->ids[i]) { first_diff = i; pass = 0; break; }
        }
        if (first_diff < 0 && gres->n != cres->n) pass = 0;
        if (!pass) {
            fprintf(stderr, "ornith-gpu: MISMATCH at step %d: gpu=%d cpu=%d\n",
                    first_diff,
                    first_diff >= 0 ? gres->ids[first_diff] : -1,
                    first_diff >= 0 ? cres->ids[first_diff] : -1);
        }
        fprintf(stderr,
                "G5 RESULT|status=%s|n_prompt=%d|n_gen=%d|gen_ids_equal=%s|"
                "first_diff=%d|gpu_s=%.2f|cpu_s=%.2f%s\n",
                pass ? "PASS" : "FAIL", n_prompt, gres->n, pass ? "YES" : "NO",
                first_diff, t_gpu, t_cpu, a.dump_dir ? "|dump=on" : "");
    } else {
        fprintf(stderr, "G5 RESULT|status=SINGLE_LEG|mode=%s|n_prompt=%d|n_gen=%d\n",
                a.cpu_only ? "cpu" : "gpu", n_prompt,
                a.cpu_only ? cres->n : gres->n);
    }

    if (tk) ornith_tokenizer_free(tk);
    ornith_model_free(m);
    free(gres->ids); free(cres->ids); free(gres); free(cres);
    return pass ? 0 : 1;
}

