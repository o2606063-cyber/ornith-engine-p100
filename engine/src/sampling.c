/* sampling.c -- greedy / temperature sampling loop. ASCII only. */
#include "ornith.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int32_t argmax_f32(const float *v, int32_t n)
{
    int32_t best = 0;
    float bv = v[0];
    for (int32_t i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

static int32_t sample_temp(const float *v, int32_t n, float temp)
{
    float mx = v[0];
    for (int32_t i = 1; i < n; i++) if (v[i] > mx) mx = v[i];
    double sum = 0.0;
    /* two-pass: first normalise into a rolling sum, then draw.
     * We avoid a 1 MB scratch by doing reservoir sampling with weights. */
    int32_t chosen = 0;
    for (int32_t i = 0; i < n; i++) {
        double w = exp((double)(v[i] - mx) / (double)temp);
        sum += w;
        if (((double)rand() / (double)RAND_MAX) * sum < w) chosen = i;
    }
    return chosen;
}

int32_t ornith_generate(ornith_model *m, ornith_tokenizer *t, const int32_t *prompt,
                        int32_t n_prompt, int32_t n_predict, float temperature,
                        int32_t *out, int32_t out_cap)
{
    if (!m || !prompt || n_prompt <= 0 || n_predict <= 0 || !out || out_cap <= 0) return -1;

    int32_t n_ctx = n_prompt + n_predict + 8;
    if (n_ctx > 32768) n_ctx = 32768;

    ornith_state *st = ornith_state_new(m, n_ctx);
    if (!st) return -1;

    float *logits = (float *)malloc((size_t)m->hp.n_vocab * sizeof(float));
    if (!logits) { ornith_state_free(st); return -1; }

    int32_t eos = t ? ornith_token_eos(t) : -1;
    int32_t n_out = 0;

    if (ornith_eval_prompt(st, prompt, n_prompt, logits) != 0) {
        free(logits);
        ornith_state_free(st);
        return -1;
    }

    for (int32_t i = 0; i < n_predict; i++) {
        int32_t nxt = (temperature <= 0.0f) ? argmax_f32(logits, m->hp.n_vocab)
                                            : sample_temp(logits, m->hp.n_vocab, temperature);
        if (eos >= 0 && nxt == eos) break;
        out[n_out++] = nxt;
        if (n_out >= out_cap) break;
        if (i + 1 < n_predict) {
            if (ornith_eval_token(st, nxt, logits) != 0) break;
        }
    }

    free(logits);
    ornith_state_free(st);
    return n_out;
}

