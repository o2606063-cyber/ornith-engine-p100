/* main_gpu2.cu -- bin/ornith-gpu2: the G6 gate in one command.
 * ASCII only.
 *
 *   bin/ornith-gpu2 <gguf> --ids 760,6511,314,9338,369 --n-predict 32
 *
 * Runs the two-card driver, then the CPU oracle, and prints
 *   G6 RESULT|status=PASS|gen_ids_equal=YES|...
 * plus the per-token timing decomposition (dense / moe / sync / head), the
 * cross-card reduction count and the per-card cudaMemGetInfo before and after
 * the run.  Exit codes: 0 pass, 1 mismatch/failure, 2 usage, 3 not two P100s.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "model_gpu2.cuh"

#define G6_MAX_PROMPT 8192
#define G6_TOPK       5

static double g6_now(void)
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
    for (int32_t i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

/* Top-2 logit gap and top1 - logsumexp.  WHY THIS EXISTS: gen_ids equality is a
 * weak criterion on a degenerate prompt.  The 5-token ids prompt makes the model
 * emit a counting loop ("198 33 13 198 34 13 ...") whose top1/top2 gap can be a
 * few 1e-3 -- there a 1e-7 summation difference (G6 is documented as NOT
 * bit-exact: MoE partial sums and the TP2 halves are added in a different
 * association than the CPU's single accumulation) is enough to flip an argmax,
 * and the token gate then reports a "bug" that is really rounding.  Printing the
 * margin turns that into a decidable question:
 *   gap ~1e-3 .. 1e-2  -> near tie, a flip tells you nothing
 *   gap large and still wrong -> a real defect, go dump-Diff it
 * `--margins` prints one line per step for both legs. */
static void g6_margin(const float *v, int32_t n, double *gap, double *gap_lse,
                      int32_t *top1, int32_t *top2)
{
    int32_t i1 = 0, i2 = -1;
    float v1 = v[0], v2 = -3.402823466e+38f;
    for (int32_t i = 1; i < n; i++) {
        if (v[i] > v1) { v2 = v1; i2 = i1; v1 = v[i]; i1 = i; }
        else if (v[i] > v2) { v2 = v[i]; i2 = i; }
    }
    double mx = (double)v1, sum = 0.0;
    for (int32_t i = 0; i < n; i++) {
        const double d = (double)v[i] - mx;
        if (d > -745.0) sum += exp(d);
    }
    if (!(sum > 0.0)) sum = 1.0;
    *gap = (double)v1 - (double)v2;
    *gap_lse = (double)v1 - (mx + log(sum));
    *top1 = i1;
    *top2 = i2;
}

typedef struct {
    const char *gguf, *ids, *prompt, *parity_out, *case_name, *dump_dir;
    int32_t n_predict, n_ctx;
    int verbose, kv_f16, cpu_only, gpu_only, nobos, stop_at_eos, dry_run, margins;
    int moe_fused, moe_profile;   /* G8: batched MoE GEMVs / MoE breakdown     */
    int moe_nslab_log; /* G10: MOE_NSLAB| per layer per card, both paths       */
    int time_account;  /* G11: 0 off, 1 coarse, 2 fine -- per-card timeline    */
    int launch_inventory; /* G16: LAUNCH_INV| per launch SITE, top 20 by host_us   */
    int pack_layers;   /* --pack N: run the real packer for N layers and exit */
    int prefill;       /* G55: --prefill = whole prompt through orn_prefill */
    const char *kv_dump; /* G55: --kv-dump P = raw KV bytes after the prompt */
} g6_args;

static void usage(const char *argv0)
{
    fprintf(stderr,
        "usage: %s <gguf> [--ids a,b,c | --prompt \"...\"] [--n-predict N]\n"
        "         [--n-ctx N] [--parity-out PATH] [--case NAME]\n"
        "         [--dump-cuda DIR] [--dry-run] [--pack N] [--verbose]\n"
        "         [--kv-f16] [--cpu-only] [--gpu-only] [--margins] [--nobos]\n"
        "         [--stop-at-eos]\n"
        "  --margins  print top1-top2 and top1-lse per step for both legs.  A token\n"
        "             flip at gap ~1e-3 is a near tie (G6 is not bit-exact by\n"
        "             design); at a large gap it is a real defect.\n"
        "  --dump-cuda DIR  write the G0 tag set (embd, L%%02d_norm/attn/postnorm/\n"
        "             moe/h, final_norm, logits + manifest.jsonl) into DIR -- ONE\n"
        "             ROW PER TOKEN, so pair it with `ornith-run --dump-all-tokens`\n"
        "             and diff with engine/tests/dump_diff.py.  Debug only.\n"
        "  --moe-fused  G8: run each card's experts as ONE batched GEMV pair\n"
        "             (gate+up+SwiGLU, then down+wacc) instead of 5 launches per\n"
        "             expert.  Bit-identical to the per-expert path: the batched\n"
        "             kernels carry matvec.cu's per-row body verbatim, only the\n"
        "             grid is bigger.  ORNITH_MOE_FUSED=1 does the same.\n"
        "  --moe-profile  G8: print MOE_PROFILE| lines -- the MoE window split\n"
        "             into 8 buckets (memset, route, route readback, gate+up,\n"
        "             down, wacc, shared expert, reduce) with DEVICE time\n"
        "             (cudaEvent) and HOST issue time side by side, so launch\n"
        "             overhead and the blocking routing readback are visible as\n"
        "             themselves instead of hiding inside 'moe'.  Rows-per-warp\n"
        "             of the batched kernels: ORNITH_MOE_R_GU (default 2) and\n"
        "             ORNITH_MOE_R_DOWN (default 1).\n"
        "  --moe-nslab-log  G10: print ONE MOE_NSLAB|L=%%02d|card=%%d|nslab=%%d|ids=\n"
        "             line per layer per card, in BOTH the legacy and the fused\n"
        "             path, so a per-layer dump diff can be read against the\n"
        "             number of expert slabs that card actually served.  nslab is\n"
        "             NOT k/2: EP2 splits on e & 1 and the top-8 is not\n"
        "             parity-balanced, so it ranges 0..8 (8/0 and 7/1 are real).\n"
        "             Costs one k-int D2H per layer per card in the fused path\n"
        "             (which otherwise never reads the ids back).  Debug only.\n"
        "  --time-account[=N]  G11: measure a per-card cudaEvent TIMELINE of one\n"
        "             token and print it as TIME_ACCT| lines.  N=1 (default) is\n"
        "             coarse, N=2 adds a marker per expert-iteration stage.  It\n"
        "             records events only -- no launch is added and no arithmetic\n"
        "             changes, so gen_ids are identical -- but the flush costs a\n"
        "             few ms, so tok/s from a --time-account run is NOT a\n"
        "             benchmark number.  Off by default (zero extra CUDA calls).\n"
        "  --launch-inventory  G16: print LAUNCH_INV| once per token -- every\n"
        "             COUNTED launch site with n_per_token and the HOST us of the\n"
        "             window it issues in, top 20 by host time, plus a PASS/FAIL\n"
        "             that the per-site counts add up to `launch=`.  It is what\n"
        "             turns the fusion list from a hypothesis into a work queue.\n"
        "             One clock read per site, no CUDA call; off by default\n"
        "             (ORNITH_LAUNCH_INV=1 does the same thing from the env).\n"
        "  --dump-all-tokens  accepted and ignored: bin/ornith-gpu2 ALWAYS writes\n"
        "             one row per evaluated token (see --dump-cuda), so this flag\n"
        "             only exists to keep the same command line usable for both\n"
        "             drivers (ornith-run needs it, this one does not).\n"
        "  --dry-run  walk the whole split plan and print the audit WITHOUT\n"
        "             touching a GPU (no device query, no cudaMalloc, no kernel):\n"
        "             verify the plan outside a service window. exit 0 = OK.\n"
        "  --pack N   run the REAL packer for the first N layers: host mirror always,\n"
        "             plus cudaMalloc + pack + readback when two P100s are visible\n"
        "             (~276 MiB/card per layer, freed again). exit 0 = OK.\n"
        "  Two Tesla P100 must be visible (CUDA_VISIBLE_DEVICES=1,2 on this box);\n"
        "  the guard refuses anything else with exit 3 before allocating.\n",
        argv0);
}

typedef struct {
    int32_t *ids;
    int32_t  n;
} g6_gen;

/* ----------------------------------------------------------------- GPU leg */
static int gpu_run(const g6_args *a, const ornith_model *m, int32_t n_ctx,
                   const int32_t *prompt, int32_t n_prompt, g6_gen *out,
                   double *elapsed, orn_gpu2_timing *tm_acc)
{
    orn_gpu2_opt opt;
    orn_gpu2_opt_init(&opt);
    opt.n_ctx = n_ctx;
    opt.verbose = a->verbose;
    opt.kv_f16 = a->kv_f16;
    opt.dump_dir = a->dump_dir;
    opt.moe_fused = a->moe_fused;      /* G8: batched multi-expert MoE GEMVs  */
    opt.moe_profile = a->moe_profile;  /* G8: 6-bucket MoE breakdown          */
    opt.moe_nslab_log = a->moe_nslab_log; /* G10: MOE_NSLAB| lines, both paths */
    opt.time_account = a->time_account;   /* G11: --time-account timeline     */
    opt.launch_inventory = a->launch_inventory; /* G16: per-site inventory    */

    size_t f0[2] = {0, 0}, t0b[2] = {0, 0}, f1[2] = {0, 0}, t1b[2] = {0, 0};
    for (int c = 0; c < 2; c++) orn_gpu2_meminfo(c, &f0[c], &t0b[c]);

    orn_gpu2_model *g = orn_gpu2_open(m, &opt);
    if (!g) { fprintf(stderr, "ornith-gpu2: GPU open failed\n"); return -1; }
    const int32_t nv = m->hp.n_vocab;
    float *logits = (float *)malloc((size_t)nv * sizeof(float));
    if (!logits) { orn_gpu2_close(g); return -1; }

    memset(tm_acc, 0, sizeof(*tm_acc));
    const double tstart = g6_now();
    int rc = 0;
    int32_t pos = 0;
    long n_steps = 0;
    if (a->prefill) {
        /* G55: the whole prompt in ONE call.  Positions 0..n-2 skip the LM head
         * (nothing reads their logits); position n-1 fills `logits` exactly as a
         * decode step would, so the sampler below is unchanged. */
        orn_gpu2_prefill_t pf;
        memset(&pf, 0, sizeof(pf));
        rc = orn_gpu2_prefill(g, prompt, n_prompt, logits, nv, &pf);
        if (rc != 0) {
            fprintf(stderr, "ornith-gpu2: orn_prefill failed (rc=%d: %s)\n",
                    rc, orn_gpu2_last_error(g));
        } else {
            n_steps += n_prompt;
            pos     += n_prompt;
            fprintf(stderr,
                    "PREFILL|n=%d|wall_ms=%.3f|tok_s=%.3f|ms_per_tok=%.4f|"
                    "dense_ms=%.1f|moe_ms=%.1f|sync_ms=%.1f|head_ms=%.1f|"
                    "align_ms=%.1f|reduce=%ld|launch=%ld|wire_kib=%.1f|n_tok=%d\n",
                    n_prompt, pf.wall_ms, (double)n_prompt / (pf.wall_ms * 1e-3),
                    pf.wall_ms / (double)n_prompt, pf.dense_ms, pf.moe_ms,
                    pf.sync_ms, pf.head_ms, pf.align_ms, pf.n_reduce,
                    pf.n_launch, pf.reduce_kib, (int)pf.n_tokens);
            fflush(stderr);
        }
    } else {
    for (int32_t i = 0; i < n_prompt && rc == 0; i++, pos++) {
        rc = orn_gpu2_eval_token(g, prompt[i], pos, logits, nv);
        if (rc != 0)
            fprintf(stderr, "ornith-gpu2: prefill failed at token %d (rc=%d: %s)\n",
                    i, rc, orn_gpu2_last_error(g));
        else n_steps++;
    }
    }

    if (a->kv_dump && rc == 0) {
        if (orn_gpu2_kv_dump(g, pos, a->kv_dump) != 0) {
            fprintf(stderr, "ornith-gpu2: kv dump failed (rc=%d: %s)\n",
                    rc, orn_gpu2_last_error(g));
            rc = -1;
        }
    }

    out->n = 0;
    /* G11: `sample` lives HERE, not in eval_token -- the argmax (and --margins'
     * top-2/LSE pass) runs between two eval_token calls, so it is outside the
     * wall_ms those calls report.  Measured only when --time-account is on, so a
     * normal run keeps its exact old timing behaviour. */
    double t_sample = 0.0;
    long   n_sample = 0;
    for (int32_t i = 0; i < a->n_predict && rc == 0; i++) {
        const double tsamp = a->time_account ? g6_now() : 0.0;
        const int32_t nxt = argmax_f32(logits, nv);
        if (a->margins) {
            double gap = 0.0, gl = 0.0; int32_t t1 = 0, t2 = -1;
            g6_margin(logits, nv, &gap, &gl, &t1, &t2);
            fprintf(stderr, "MARGIN|who=gpu|step=%d|top1=%d|top2=%d|gap=%.6e"
                            "|top1_minus_lse=%.6e\n", i, t1, t2, gap, gl);
        }
        if (a->time_account) { t_sample += g6_now() - tsamp; n_sample++; }
        out->ids[out->n++] = nxt;
        if (i + 1 < a->n_predict) {
            rc = orn_gpu2_eval_token(g, nxt, pos, logits, nv);
            if (rc != 0)
                fprintf(stderr, "ornith-gpu2: eval failed at step %d (rc=%d: %s)\n",
                        i, rc, orn_gpu2_last_error(g));
            pos++;
            n_steps++;
        }
    }
    *elapsed = g6_now() - tstart;
    if (a->time_account && n_sample > 0)
        fprintf(stderr,
                "TIME_ACCT_HOST|sample_ms=%.3f|per_step_ms=%.3f|n=%ld|note=%s\n",
                t_sample * 1e3, t_sample * 1e3 / (double)n_sample, n_sample,
                "host argmax(+margins), OUTSIDE orn_gpu2_eval_token wall");

    orn_gpu2_timing t;
    orn_gpu2_last_timing(g, &t);
    *tm_acc = t;   /* the last step, which is the steady state */

    for (int c = 0; c < 2; c++) orn_gpu2_meminfo(c, &f1[c], &t1b[c]);

    const double tok_s = (n_steps > 0) ? (double)n_steps / *elapsed : 0.0;
    fprintf(stderr,
            "ornith-gpu2: gpu  %d prompt + %d gen tok in %.2f s => %.1f tok/s "
            "(%.1f ms/token)\n", n_prompt, out->n, *elapsed, tok_s,
            (n_steps > 0) ? 1000.0 * *elapsed / (double)n_steps : 0.0);
    fprintf(stderr,
            "ornith-gpu2: last step  wall=%.1f ms  dense=%.1f moe=%.1f sync=%.1f "
            "head=%.1f  |  reductions=%ld  wire=%.1f KiB  gemv=%ld  launch=%ld\n",
            t.wall_ms, t.dense_ms, t.moe_ms, t.sync_ms, t.head_ms,
            t.n_reduce, t.reduce_kib, t.n_gemv, t.n_launch);
    for (int c = 0; c < 2; c++) {
        const double used = (double)(t1b[c] - f1[c]) / 1048576.0;
        fprintf(stderr,
                "ornith-gpu2: card %d weights=%.1f MiB  cudaMemGetInfo total=%.1f MiB "
                "free=%.1f MiB  => used_by_us=%.1f MiB (%.2f GiB)  %s\n",
                c, (double)orn_gpu2_weight_bytes(g, c) / 1048576.0,
                (double)t1b[c] / 1048576.0, (double)f1[c] / 1048576.0, used,
                used / 1024.0, (used < 15360.0) ? "OK(<15GiB)" : "OVER 15 GiB!");
    }
    fprintf(stderr, "ornith-gpu2: last_error=%s\n",
            orn_gpu2_last_error(g)[0] ? orn_gpu2_last_error(g) : "(none)");

    free(logits);
    orn_gpu2_close(g);
    return rc;
}

/* ----------------------------------------------------------------- CPU leg */
static int cpu_run(ornith_model *m, int32_t n_ctx, const int32_t *prompt,
                   int32_t n_prompt, int32_t n_predict, g6_gen *out,
                   double *elapsed, int stop_at_eos, int32_t eos, int a_margins)
{
    ornith_state *st = ornith_state_new(m, n_ctx);
    if (!st) { fprintf(stderr, "ornith-gpu2: cpu state alloc failed\n"); return -1; }
    const int32_t nv = m->hp.n_vocab;
    float *logits = (float *)malloc((size_t)nv * sizeof(float));
    if (!logits) { ornith_state_free(st); return -1; }

    const double t0 = g6_now();
    int rc = ornith_eval_prompt(st, prompt, n_prompt, logits);
    out->n = 0;
    for (int32_t i = 0; i < n_predict && rc == 0; i++) {
        const int32_t nxt = argmax_f32(logits, nv);
        if (a_margins) {
            double gap = 0.0, gl = 0.0; int32_t t1 = 0, t2 = -1;
            g6_margin(logits, nv, &gap, &gl, &t1, &t2);
            fprintf(stderr, "MARGIN|who=cpu|step=%d|top1=%d|top2=%d|gap=%.6e"
                            "|top1_minus_lse=%.6e\n", i, t1, t2, gap, gl);
        }
        if (stop_at_eos && eos >= 0 && nxt == eos) break;
        out->ids[out->n++] = nxt;
        if (i + 1 < n_predict) rc = ornith_eval_token(st, nxt, logits);
    }
    *elapsed = g6_now() - t0;
    fprintf(stderr, "ornith-gpu2: cpu  %d prompt + %d gen tok in %.2f s\n",
            n_prompt, out->n, *elapsed);
    free(logits);
    ornith_state_free(st);
    return rc;
}

static void print_ids(const char *who, const g6_gen *g)
{
    fprintf(stderr, "ornith-gpu2: %s gen_ids (%d):", who, g->n);
    for (int32_t i = 0; i < g->n && i < 40; i++) fprintf(stderr, " %d", g->ids[i]);
    if (g->n > 40) fprintf(stderr, " ...");
    fprintf(stderr, "\n");
}

static int write_parity(const g6_args *a, const int32_t *prompt, int32_t n_prompt,
                        const g6_gen *g)
{
    if (!a->parity_out) return 0;
    FILE *f = fopen(a->parity_out, "w");
    if (!f) { fprintf(stderr, "ornith-gpu2: cannot open %s\n", a->parity_out); return -1; }
    fputs("{\"case\":\"", f);
    fputs(a->case_name ? a->case_name : "g6", f);
    fputs("\",\"prompt_ids\":[", f);
    for (int32_t i = 0; i < n_prompt; i++) fprintf(f, "%s%d", i ? "," : "", prompt[i]);
    fprintf(f, "],\"n_predict\":%d,\"gen_ids\":[", a->n_predict);
    for (int32_t i = 0; i < g->n; i++) fprintf(f, "%s%d", i ? "," : "", g->ids[i]);
    fputs("],\"vendor\":\"ornith-self\",\"build\":\"g6-gpu2\",\"ngl\":2}\n", f);
    const int bad = (fclose(f) != 0);
    if (bad) fprintf(stderr, "ornith-gpu2: write error on %s\n", a->parity_out);
    else fprintf(stderr, "ornith-gpu2: wrote %s (%d gen tokens)\n", a->parity_out, g->n);
    return bad ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(argv[0]); return 2; }
    g6_args a;
    memset(&a, 0, sizeof(a));
    a.gguf = argv[1];

    for (int i = 2; i < argc; i++) {
        const char *s = argv[i];
        if      (!strcmp(s, "--ids") && i + 1 < argc)        a.ids = argv[++i];
        else if (!strcmp(s, "--prompt") && i + 1 < argc)     a.prompt = argv[++i];
        else if (!strcmp(s, "--n-predict") && i + 1 < argc)  a.n_predict = atoi(argv[++i]);
        else if (!strcmp(s, "--n-ctx") && i + 1 < argc)      a.n_ctx = atoi(argv[++i]);
        else if (!strcmp(s, "--parity-out") && i + 1 < argc) a.parity_out = argv[++i];
        else if (!strcmp(s, "--case") && i + 1 < argc)       a.case_name = argv[++i];
        else if (!strcmp(s, "--verbose"))                    a.verbose = 1;
        else if (!strcmp(s, "--margins"))                    a.margins = 1;
        else if (!strcmp(s, "--moe-fused"))                   a.moe_fused = 1;
        else if (!strcmp(s, "--moe-profile"))                 a.moe_profile = 1;
        else if (!strcmp(s, "--moe-ab"))                      setenv("ORNITH_MOE_AB", "1", 1);
        else if (!strcmp(s, "--moe-nslab-log"))               a.moe_nslab_log = 1;
        else if (!strcmp(s, "--time-account"))                a.time_account = 1;
        else if (!strncmp(s, "--time-account=", 15))          a.time_account = atoi(s + 15);
        else if (!strcmp(s, "--launch-inventory"))            a.launch_inventory = 1;
        else if (!strcmp(s, "--dump-all-tokens"))             (void)0; /* always on */
        else if (!strcmp(s, "--kv-f16"))                     a.kv_f16 = 1;
        else if (!strcmp(s, "--cpu-only"))                   a.cpu_only = 1;
        else if (!strcmp(s, "--gpu-only"))                   a.gpu_only = 1;
        else if (!strcmp(s, "--nobos"))                      a.nobos = 1;
        else if (!strcmp(s, "--stop-at-eos"))                a.stop_at_eos = 1;
        else if (!strcmp(s, "--dump-cuda") && i + 1 < argc)  a.dump_dir = argv[++i];
        else if (!strcmp(s, "--dry-run"))                    a.dry_run = 1;
        else if (!strcmp(s, "--pack") && i + 1 < argc)        a.pack_layers = atoi(argv[++i]);
else if (!strcmp(s, "--prefill"))                     a.prefill = 1;
else if (!strcmp(s, "--kv-dump") && i + 1 < argc)      a.kv_dump = argv[++i];
        else if (!strcmp(s, "--plan"))                       a.dry_run = 1;
        else { fprintf(stderr, "ornith-gpu2: unknown option %s\n", s); usage(argv[0]); return 2; }
    }
    if (a.n_predict <= 0) a.n_predict = 32;

    /* --dry-run: the whole split plan must be provable WITHOUT a GPU.  This runs
     * before the device guard on purpose -- it is the check that can be done
     * outside a service window (and the one whose absence cost a production
     * window on 2026-11-27: the plan pass used to dereference an uninitialised
     * pointer and segfault before the guard's buffered stdout was flushed). */
    if (a.dry_run || a.pack_layers > 0) {
        ornith_model *m = ornith_model_load(a.gguf);
        if (!m) { fprintf(stderr, "G6 DRY_RUN|status=LOAD_FAIL\n"); return 1; }
        const int rc = (a.pack_layers > 0)
                       ? orn_gpu2_pack_probe(m, NULL, a.pack_layers, stdout)
                       : orn_gpu2_dry_run(m, NULL, stdout);
        ornith_model_free(m);
        return rc == 0 ? 0 : 1;
    }

    /* G6's gate is on the GPU leg, so the two-card guard is the first act: a run
     * on anything but two P100s has no meaning (and would silently be one card). */
    if (!a.cpu_only) {
        if (orn_gpu2_device_guard() != 0) {
            fprintf(stderr, "ornith-gpu2: refusing to run: need TWO Tesla P100 "
                            "(exit 3)\n");
            return 3;
        }
    }

    ornith_model *m = ornith_model_load(a.gguf);
    if (!m) return 1;

    int32_t prompt[G6_MAX_PROMPT];
    int32_t n_prompt = 0;
    ornith_tokenizer *tk = NULL;
    if (a.ids) {
        n_prompt = parse_ids(a.ids, prompt, G6_MAX_PROMPT);
        if (n_prompt <= 0) { fprintf(stderr, "ornith-gpu2: bad --ids\n"); return 2; }
    } else {
        if (!a.prompt) { fprintf(stderr, "ornith-gpu2: need --ids or --prompt\n"); return 2; }
        tk = ornith_tokenizer_new(m->gguf);
        if (!tk) { fprintf(stderr, "ornith-gpu2: tokenizer init failed\n"); return 1; }
        const int n = ornith_tokenize(tk, a.prompt, a.nobos ? 0 : 1, prompt, G6_MAX_PROMPT);
        if (n <= 0) { fprintf(stderr, "ornith-gpu2: tokenize failed\n"); return 1; }
        n_prompt = n;
    }
    const int32_t eos = tk ? ornith_token_eos(tk) : -1;

    int32_t n_ctx = a.n_ctx;
    if (n_ctx <= 0) n_ctx = n_prompt + a.n_predict + 8;
    if (n_ctx < n_prompt + a.n_predict + 2) n_ctx = n_prompt + a.n_predict + 2;

    g6_gen *gres = (g6_gen *)calloc(1, sizeof(g6_gen));
    g6_gen *cres = (g6_gen *)calloc(1, sizeof(g6_gen));
    gres->ids = (int32_t *)calloc((size_t)a.n_predict + 1, sizeof(int32_t));
    cres->ids = (int32_t *)calloc((size_t)a.n_predict + 1, sizeof(int32_t));
    if (!gres || !cres || !gres->ids || !cres->ids) return 1;

    int rc = 0;
    double t_gpu = 0.0, t_cpu = 0.0;
    orn_gpu2_timing tm;
    memset(&tm, 0, sizeof(tm));

    if (!a.cpu_only) {
        rc = gpu_run(&a, m, n_ctx, prompt, n_prompt, gres, &t_gpu, &tm);
        if (rc != 0) {
            fprintf(stderr, "G6 RESULT|status=GPU_FAIL|rc=%d\n", rc);
            return 1;
        }
        print_ids("gpu", gres);
        if (write_parity(&a, prompt, n_prompt, gres) != 0) return 1;
    }
    if (!a.gpu_only) {
        if (cpu_run(m, n_ctx, prompt, n_prompt, a.n_predict, cres, &t_cpu,
                    a.stop_at_eos, eos, a.margins) != 0) {
            fprintf(stderr, "G6 RESULT|status=CPU_FAIL\n");
            return 1;
        }
        print_ids("cpu", cres);
    }

    int pass = 1, first_diff = -1;
    if (!a.cpu_only && !a.gpu_only) {
        const int32_t n = gres->n < cres->n ? gres->n : cres->n;
        for (int32_t i = 0; i < n; i++)
            if (gres->ids[i] != cres->ids[i]) { first_diff = i; pass = 0; break; }
        if (first_diff < 0 && gres->n != cres->n) pass = 0;
        if (!pass)
            fprintf(stderr, "ornith-gpu2: MISMATCH at step %d: gpu=%d cpu=%d\n",
                    first_diff, first_diff >= 0 ? gres->ids[first_diff] : -1,
                    first_diff >= 0 ? cres->ids[first_diff] : -1);
        const double ms_tok = (t_gpu > 0 && gres->n > 0)
                              ? 1000.0 * t_gpu / (double)(n_prompt + gres->n) : 0.0;
        fprintf(stderr,
                "G6 RESULT|status=%s|n_prompt=%d|n_gen=%d|gen_ids_equal=%s|"
                "first_diff=%d|gpu_s=%.2f|cpu_s=%.2f|tok_s=%.2f|ms_per_token=%.2f"
                "|reduce_per_token=%ld|sync_ms=%.2f|dense_ms=%.2f|moe_ms=%.2f|"
                "head_ms=%.2f|cards=2|split=EP2+TP2|p2p=off\n",
                pass ? "PASS" : "FAIL", n_prompt, gres->n, pass ? "YES" : "NO",
                first_diff, t_gpu, t_cpu,
                (ms_tok > 0) ? 1000.0 / ms_tok : 0.0, ms_tok,
                tm.n_reduce, tm.sync_ms, tm.dense_ms, tm.moe_ms, tm.head_ms);
    } else {
        fprintf(stderr, "G6 RESULT|status=SINGLE_LEG|mode=%s|n_prompt=%d|n_gen=%d\n",
                a.cpu_only ? "cpu" : "gpu", n_prompt,
                a.cpu_only ? cres->n : gres->n);
    }

    if (tk) ornith_tokenizer_free(tk);
    ornith_model_free(m);
    free(gres->ids); free(cres->ids); free(gres); free(cres);
    return pass ? 0 : 1;
}




