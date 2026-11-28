/* main.c -- CLI for the Ornith reference engine. ASCII only.
 *
 * Two invocation styles:
 *
 *   legacy:  ornith-run <gguf> "<prompt>" <n_predict> [n_ctx] [raw-ids]
 *
 *   parity:  ornith-run <gguf> --ids 760,6511,314,9338,369 --n-predict 512 \
 *                             --parity-out /tmp/ours-c1.jsonl --case c1
 *
 * --ids bypasses the tokenizer entirely: the forward pass is what we are
 * proving, not the tokenizer (docs/design/06-parity-contract.md sec.1).
 *
 * --parity-out writes ONE jsonl record in the parity contract schema:
 *   case, prompt_ids, n_predict, steps[{pos,top[[id,logprob]x5]}], gen_ids,
 *   vendor, build, ngl, ts
 * The logprob values are log-softmax over the FULL vocabulary in natural log,
 * computed stably as  x - max - log(sum(exp(x - max))).  Never raw logits.
 *
 * --parity-all records the top-5 row for every predicted position instead of
 * only the first N_STEPS; contract sec.8.3 needs the per-step tie margin over
 * the whole 512-token window, not just the head.
 */

/* POSIX bits we need under -std=c11 (clock_gettime, strdup, localtime_r). */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1

#include "ornith.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#define MAX_PROMPT 8192
#define N_STEPS    8   /* how many prediction positions get a top-5 record */
#define TOPK       5

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* "760,6511,314" -> int32 array. Returns count or -1. */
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
    for (int32_t i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

/* Top-k by value, descending. Ties keep the smaller token id first, so the
 * selection is deterministic run to run. */
static void topk_f32(const float *v, int32_t n, int k, int32_t *ids, float *vals)
{
    for (int j = 0; j < k; j++) { ids[j] = -1; vals[j] = -INFINITY; }
    for (int32_t i = 0; i < n; i++) {
        float x = v[i];
        if (!(x == x)) continue;              /* skip NaN */
        if (x <= vals[k - 1]) continue;       /* strictly greater only */
        int j = k - 1;
        while (j > 0 && vals[j - 1] < x) {
            vals[j] = vals[j - 1];
            ids[j]  = ids[j - 1];
            j--;
        }
        vals[j] = x;
        ids[j]  = i;
    }
}

/* log(sum(exp(v[i]))), numerically stable, fp64 accumulation. */
static double logsumexp_f32(const float *v, int32_t n)
{
    float mx = -INFINITY;
    for (int32_t i = 0; i < n; i++) {
        if (v[i] == v[i] && v[i] > mx) mx = v[i];
    }
    if (!(mx > -INFINITY)) return 0.0;
    double sum = 0.0;
    for (int32_t i = 0; i < n; i++) {
        double d = (double)v[i] - (double)mx;
        if (d > -745.0) sum += exp(d);        /* exp underflow guard */
    }
    if (!(sum > 0.0)) sum = 1.0;
    return (double)mx + log(sum);
}

static void json_escape(FILE *f, const char *s)
{
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f);  break;
        case '\r': fputs("\\r", f);  break;
        case '\t': fputs("\\t", f);  break;
        default:
            if (*p < 0x20 || *p > 0x7e) fprintf(f, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, f);
        }
    }
}

/* ------------------------------------------------------------------ parity */

/* Cheap fingerprint of the whole logits row. Used to prove that the logits
 * actually move with position: if two consecutive positions produce the same
 * fingerprint the engine is replaying a stale logits row (see the probe in
 * run_parity). Sampling every n/64-th entry keeps it O(4096) at worst. */
static unsigned long long logits_fingerprint(const float *v, int32_t n)
{
    unsigned long long h = 1469598103934665603ULL;
    int32_t step = n / 64;
    if (step < 1) step = 1;
    for (int32_t i = 0; i < n; i += step) {
        uint32_t u;
        memcpy(&u, &v[i], sizeof(u));
        h ^= (unsigned long long)u;
        h *= 1099511628211ULL;
    }
    return h;
}

static double logits_sum(const float *v, int32_t n)
{
    double s = 0.0;
    for (int32_t i = 0; i < n; i++) s += (double)v[i];
    return s;
}

/* Order-independent signature of a top-k id set. */
static unsigned long long idset_sig(const int32_t *ids, int k)
{
    int32_t c[TOPK];
    memcpy(c, ids, sizeof(int32_t) * (size_t)k);
    for (int a = 1; a < k; a++) {
        int32_t v = c[a], b = a - 1;
        while (b >= 0 && c[b] > v) { c[b + 1] = c[b]; b--; }
        c[b + 1] = v;
    }
    unsigned long long h = 1469598103934665603ULL;
    for (int j = 0; j < k; j++) {
        h ^= (unsigned long long)(uint32_t)c[j];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    int32_t pos;
    int32_t ids[TOPK];
    double  lp[TOPK];
} parity_step;

static int run_parity(ornith_model *m, ornith_tokenizer *tk,
                      const int32_t *prompt_tok, int32_t n_prompt,
                      int32_t n_predict, int32_t n_ctx_override,
                      const char *parity_out, const char *case_name,
                      int ignore_eos, int parity_all)
{
    int32_t n_ctx = n_ctx_override > 0 ? n_ctx_override : n_prompt + n_predict + 8;
    if (n_ctx > 32768) n_ctx = 32768;
    if (n_ctx < n_prompt + n_predict + 2) n_ctx = n_prompt + n_predict + 2;

    fprintf(stderr, "ornith: parity prompt=%d tokens n_predict=%d ctx=%d case=%s\n",
            n_prompt, n_predict, n_ctx, case_name ? case_name : "-");

    ornith_state *st = ornith_state_new(m, n_ctx);
    if (!st) { fprintf(stderr, "ornith: state alloc failed\n"); return 1; }

    const int32_t n_vocab = m->hp.n_vocab;
    float  *logits = (float *)malloc((size_t)n_vocab * sizeof(float));
    int32_t *gen   = (int32_t *)malloc((size_t)(n_predict > 0 ? n_predict : 1) * sizeof(int32_t));
    /* --parity-all records a top-5 row for EVERY prediction position, which is
     * what the 512-token L3 gate needs (docs sec.8.3 reads the tie margin at
     * every position, not just the first 8). */
    const int32_t n_rec_cap = parity_all && n_predict > 0 ? n_predict : N_STEPS;
    parity_step *steps = (parity_step *)calloc((size_t)n_rec_cap, sizeof(parity_step));
    if (!logits || !gen || !steps) {
        fprintf(stderr, "ornith: alloc failed\n");
        free(logits); free(gen); free(steps); ornith_state_free(st);
        return 1;
    }

    const int32_t eos = (!ignore_eos && tk) ? ornith_token_eos(tk) : -1;

    double t0 = now_s();
    if (ornith_eval_prompt(st, prompt_tok, n_prompt, logits) != 0) {
        fprintf(stderr, "ornith: eval_prompt failed\n");
        free(logits); free(gen); free(steps); ornith_state_free(st);
        return 1;
    }
    double t_prefill = now_s() - t0;

    int32_t n_gen = 0;
    int32_t n_steps = 0;
    int n_probe_moved = 0, n_probe_warn = 0, n_probe_cnt = 0;
    unsigned long long prev_setsig = 0, prev_fp = 0;

    double t1 = now_s();
    for (int32_t i = 0; i < n_predict; i++) {
        /* record top-5 log-softmax: the first N_STEPS positions, or every
         * position when --parity-all is given (the 512-token L3 gate needs the
         * top1-top2 margin at every position, see contract sec.8.3). */
        if (i < N_STEPS || parity_all) {
            int32_t ids[TOPK];
            float   vals[TOPK];
            topk_f32(logits, n_vocab, TOPK, ids, vals);
            const double lse = logsumexp_f32(logits, n_vocab);
            parity_step *ps = &steps[n_steps];
            ps->pos = n_prompt + i;      /* 0-based position of the predicted token */
            for (int j = 0; j < TOPK; j++) {
                ps->ids[j] = ids[j];
                ps->lp[j]  = (ids[j] >= 0) ? ((double)vals[j] - lse) : 0.0;
            }
            n_steps++;

            /* probe: the logits row must move with position. A stale/replayed
             * row shows up here immediately (identical top-5 set or identical
             * full-vocab fingerprint as the previous position). Startup check
             * only, so it stays on the first N_STEPS positions. */
          if (i < N_STEPS) {
            const unsigned long long setsig = idset_sig(ids, TOPK);
            const unsigned long long fp = logits_fingerprint(logits, n_vocab);
            fprintf(stderr,
                    "ornith: probe pos=%d top1=%d setsig=%016llx logits_fp=%016llx "
                    "sum=%.6f lse=%.6f\n",
                    ps->pos, ids[0], setsig, fp, logits_sum(logits, n_vocab), lse);
            if (i > 0) {
                if (setsig != prev_setsig) n_probe_moved++;
                if (setsig == prev_setsig) {
                    fprintf(stderr, "ornith: probe WARN pos=%d: top-5 id set identical "
                                    "to previous position (logits replay / position "
                                    "not advancing?)\n", ps->pos);
                    n_probe_warn++;
                }
                if (fp == prev_fp) {
                    fprintf(stderr, "ornith: probe WARN pos=%d: full-vocab logits "
                                    "fingerprint identical to previous position\n",
                            ps->pos);
                    n_probe_warn++;
                }
            }
            prev_setsig = setsig;
            prev_fp = fp;
            n_probe_cnt++;
          }
        }

        int32_t nxt = argmax_f32(logits, n_vocab);
        if (eos >= 0 && nxt == eos) {
            fprintf(stderr, "ornith: stop at eos id=%d after %d tokens\n", eos, n_gen);
            break;
        }
        gen[n_gen++] = nxt;
        if (i + 1 < n_predict) {
            if (ornith_eval_token(st, nxt, logits) != 0) {
                fprintf(stderr, "ornith: eval_token failed at step %d\n", i);
                break;
            }
        }
    }
    double t_gen = now_s() - t1;

    fprintf(stderr, "ornith: prefill %.2f s, decode %d tok in %.2f s (%.1f ms/token)\n",
            t_prefill, n_gen, t_gen, 1000.0 * t_gen / (double)(n_gen > 0 ? n_gen : 1));
    fprintf(stderr, "ornith: probe summary: %d/%d adjacent positions moved the logits, "
                    "%d warnings -> %s\n",
            n_probe_moved, n_probe_cnt > 1 ? n_probe_cnt - 1 : 0, n_probe_warn,
            (n_probe_warn == 0 && n_probe_cnt > 1) ? "PASS" : "CHECK");
    fprintf(stderr, "ornith: gen_ids:");
    for (int32_t i = 0; i < n_gen && i < 32; i++) fprintf(stderr, " %d", gen[i]);
    fprintf(stderr, "%s\n", n_gen > 32 ? " ..." : "");

    int rc = 0;
    if (parity_out) {
        FILE *f = fopen(parity_out, "w");
        if (!f) {
            fprintf(stderr, "ornith: cannot open %s\n", parity_out);
            rc = 1;
        } else {
            char tsbuf[64];
            time_t t = time(NULL);
            struct tm tmv;
            localtime_r(&t, &tmv);
            strftime(tsbuf, sizeof(tsbuf), "%Y-%m-%dT%H:%M:%S%z", &tmv);

            fputs("{\"case\":\"", f);
            json_escape(f, case_name ? case_name : "unnamed");
            fputs("\",\"prompt_ids\":[", f);
            for (int32_t i = 0; i < n_prompt; i++)
                fprintf(f, "%s%d", i ? "," : "", prompt_tok[i]);
            fprintf(f, "],\"n_predict\":%d,\"steps\":[", n_predict);
            for (int32_t i = 0; i < n_steps; i++) {
                fprintf(f, "%s{\"pos\":%d,\"top\":[", i ? "," : "", steps[i].pos);
                for (int j = 0; j < TOPK; j++)
                    fprintf(f, "%s[%d,%.6f]", j ? "," : "", steps[i].ids[j], steps[i].lp[j]);
                fputs("]}", f);
            }
            fputs("],\"gen_ids\":[", f);
            for (int32_t i = 0; i < n_gen; i++)
                fprintf(f, "%s%d", i ? "," : "", gen[i]);
            fputs("],\"vendor\":\"ornith-self\",\"build\":\"p2-parity\",\"ngl\":0,\"ts\":\"", f);
            fputs(tsbuf, f);
            fputs("\"}\n", f);
            if (fclose(f) != 0) {
                fprintf(stderr, "ornith: write error on %s\n", parity_out);
                rc = 1;
            } else {
                fprintf(stderr, "ornith: wrote %s (%d gen tokens, %d steps)\n",
                        parity_out, n_gen, n_steps);
            }
        }
    }

    free(logits);
    free(gen);
    free(steps);
    ornith_state_free(st);
    return rc;
}

/* Creates DIR if missing. Only the last component is created; the dump dir is
 * expected under /tmp, an existing bench tree, or similar. */
static int ensure_dir(const char *dir)
{
    if (!dir || !*dir) return -1;
    if (mkdir(dir, 0777) == 0) return 0;
    if (errno == EEXIST) return 0;
    fprintf(stderr, "ornith: cannot create dump dir %s: %s\n", dir, strerror(errno));
    return -1;
}

/* -------------------------------------------------------------------- main */

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr,
            "usage: %s <gguf> \"<prompt>\" <n_predict> [n_ctx] [raw-ids]\n"
            "       %s <gguf> [--ids a,b,c] [--prompt \"...\"] [--n-predict N]\n"
            "                 [--n-ctx N] [--parity-out PATH] [--case NAME] [--ignore-eos]\n"
            "                 [--parity-all] [--dump-dir DIR] [--dump-all-tokens]\n"
            "  --ids        comma separated token ids, bypasses the tokenizer\n"
            "  --parity-out write one jsonl record in the parity contract schema\n"
            "  --parity-all record a top-5 row for every predicted position\n"
            "               (default: only the first %d)\n"
            "  --dump-dir   write per-layer fp32 activations + manifest.jsonl into DIR\n"
            "               (format: docs/design/07-gpu-plan.md s1; one row per tag by\n"
            "               default = the newest token)\n"
            "  --dump-all-tokens  give every token its own row instead (n_tok grows)\n",
            argv[0], argv[0], N_STEPS);
        return 2;
    }

    const char *path   = argv[1];
    const char *prompt = NULL;
    const char *ids    = NULL;
    const char *parity_out = NULL;
    const char *case_name  = NULL;
    const char *dump_dir   = NULL;
    int n_predict = 0, n_ctx = 0, ignore_eos = 0, parity_all = 0, dump_all = 0;
    int n_pos = 0;              /* positional args seen after argv[1] */
    const char *pos_arg[4] = { NULL, NULL, NULL, NULL };

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--ids") && i + 1 < argc)            ids = argv[++i];
        else if (!strcmp(a, "--prompt") && i + 1 < argc)    prompt = argv[++i];
        else if (!strcmp(a, "--n-predict") && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (!strcmp(a, "--n-ctx") && i + 1 < argc)     n_ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--parity-out") && i + 1 < argc) parity_out = argv[++i];
        else if (!strcmp(a, "--case") && i + 1 < argc)      case_name = argv[++i];
        else if (!strcmp(a, "--dump-dir") && i + 1 < argc)   dump_dir = argv[++i];
        else if (!strcmp(a, "--dump-all-tokens"))            dump_all = 1;
        else if (!strcmp(a, "--ignore-eos"))                ignore_eos = 1;
        else if (!strcmp(a, "--parity-all"))                parity_all = 1;
        else if (a[0] == '-' && a[1] == '-') {
            fprintf(stderr, "ornith: unknown option %s\n", a);
            return 2;
        } else if (n_pos < 4) {
            pos_arg[n_pos++] = a;
        }
    }
    /* legacy positional form fills whatever the flags did not set */
    if (!prompt && !ids && n_pos > 0) prompt = pos_arg[0];
    if (n_predict == 0 && n_pos > 1)  n_predict = atoi(pos_arg[1]);
    if (n_ctx == 0 && n_pos > 2)      n_ctx = atoi(pos_arg[2]);
    if (!ids && n_pos > 3)            ids = pos_arg[3];

    /* activation dump, docs/design/07-gpu-plan.md s1. The forward pass picks the
     * request up from the environment, so the public header stays untouched. */
    if (dump_dir) {
        if (ensure_dir(dump_dir) != 0) return 1;
        setenv("ORNITH_DUMP_DIR", dump_dir, 1);
        if (dump_all) setenv("ORNITH_DUMP_ALL_TOKENS", "1", 1);
        fprintf(stderr, "ornith: dump-dir=%s (%s)\n", dump_dir,
                dump_all ? "rows = all tokens" : "rows = newest token only");
    } else if (dump_all) {
        fprintf(stderr, "ornith: --dump-all-tokens requires --dump-dir\n");
        return 2;
    }

    double t0 = now_s();
    ornith_model *m = ornith_model_load(path);
    if (!m) return 1;
    fprintf(stderr, "ornith: load %.2f s\n", now_s() - t0);

    ornith_tokenizer *tk = ornith_tokenizer_new(m->gguf);
    if (!tk) { fprintf(stderr, "ornith: tokenizer init failed\n"); return 1; }

    int32_t prompt_tok[MAX_PROMPT];
    int32_t n_prompt = 0;
    if (ids) {
        n_prompt = parse_ids(ids, prompt_tok, MAX_PROMPT);
        if (n_prompt <= 0) { fprintf(stderr, "ornith: bad --ids\n"); return 1; }
    } else {
        if (!prompt) { fprintf(stderr, "ornith: no prompt given\n"); return 1; }
        const int nobos = getenv("ORNITH_NOBOS") != NULL;
        int n = ornith_tokenize(tk, prompt, nobos ? 0 : 1, prompt_tok, MAX_PROMPT);
        if (n <= 0) { fprintf(stderr, "ornith: tokenize failed\n"); return 1; }
        n_prompt = n;
    }

    fprintf(stderr, "ornith: prompt=%d tokens prompt_ids:", n_prompt);
    for (int i = 0; i < n_prompt && i < 64; i++) fprintf(stderr, " %d", prompt_tok[i]);
    fprintf(stderr, "\n");

    if (parity_out || (n_predict > 0 && getenv("ORNITH_FORCE_PARITY") != NULL)) {
        return run_parity(m, tk, prompt_tok, n_prompt, n_predict, n_ctx,
                          parity_out, case_name, ignore_eos, parity_all);
    }

    if (n_ctx <= 0) n_ctx = n_prompt + n_predict + 16;
    if (n_ctx > 32768) n_ctx = 32768;
    if (n_ctx < n_prompt + n_predict + 2) n_ctx = n_prompt + n_predict + 2;

    ornith_state *st = ornith_state_new(m, n_ctx);
    if (!st) { fprintf(stderr, "ornith: state alloc failed\n"); return 1; }

    float *logits = (float *)malloc((size_t)m->hp.n_vocab * sizeof(float));
    int32_t *out = (int32_t *)malloc((size_t)(n_predict + 1) * sizeof(int32_t));
    if (!logits || !out) return 1;

    if (n_predict <= 0) {
        /* debug mode: prompt only, dump top logits */
        t0 = now_s();
        if (ornith_eval_prompt(st, prompt_tok, n_prompt, logits) != 0) {
            fprintf(stderr, "ornith: eval_prompt failed\n");
            return 1;
        }
        double dt = now_s() - t0;
        const double lse = logsumexp_f32(logits, m->hp.n_vocab);
        for (int k = 0; k < 10; k++) {
            int32_t bi = 0;
            for (int32_t i = 1; i < m->hp.n_vocab; i++) if (logits[i] > logits[bi]) bi = i;
            fprintf(stderr, "  top%d: id=%d logit=%.4f logprob=%.4f text=%s\n", k, bi,
                    logits[bi], (double)logits[bi] - lse, ornith_token_text(tk, bi));
            logits[bi] = -1e30f;
        }
        fprintf(stderr, "ornith: prefill %d tok in %.2f s (%.1f ms/tok)\n", n_prompt, dt,
                1000.0 * dt / (n_prompt > 0 ? n_prompt : 1));
        free(out); free(logits); ornith_state_free(st); ornith_tokenizer_free(tk);
        ornith_model_free(m);
        return 0;
    }

    t0 = now_s();
    int32_t n_out = ornith_generate(m, tk, prompt_tok, n_prompt, n_predict, 0.0f, out,
                                    n_predict + 1);
    double t_gen = now_s() - t0;
    if (n_out < 0) { fprintf(stderr, "ornith: generate failed\n"); return 1; }

    if (!ids) printf("%s", prompt);
    for (int32_t i = 0; i < n_out; i++) {
        const char *s = ornith_token_text(tk, out[i]);
        if (s) printf("%s", s);
    }
    printf("\n");
    fflush(stdout);

    if (n_out > 0)
        fprintf(stderr, "ornith: prompt=%d + gen %d tok in %.2f s (%.1f ms/token)\n",
                n_prompt, n_out, t_gen, 1000.0 * t_gen / (double)(n_out + n_prompt));
    fprintf(stderr, "ornith: ids:");
    for (int32_t i = 0; i < n_out && i < 64; i++) fprintf(stderr, " %d", out[i]);
    fprintf(stderr, "\n");

    free(out);
    free(logits);
    ornith_state_free(st);
    ornith_tokenizer_free(tk);
    ornith_model_free(m);
    return 0;
}

