/* dump.c -- tensor sanity dump for the reference forward (debug helper). */
#include "ornith.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static void dumpvec(const char *what, const ornith_tensor *t, float *buf, int n)
{
    if (!t) { printf("%s: MISSING\n", what); return; }
    if (ornith_dequant_row(t->type, t->data, n, buf) != 0) { printf("%s: dequant fail\n", what); return; }
    double ss = 0; float mn = buf[0], mx = buf[0];
    for (int i = 0; i < n; i++) { ss += (double)buf[i]*buf[i]; if (buf[i]<mn) mn=buf[i]; if (buf[i]>mx) mx=buf[i]; }
    printf("%-34s n=%d rms=%.5f min=%.5f max=%.5f  [", what, n, sqrt(ss/n), mn, mx);
    for (int i = 0; i < n && i < 6; i++) printf("%.4f%s", buf[i], i+5<n?", ":"");
    printf("]\n");
}

int main(int argc, char **argv)
{
    ornith_model *m = ornith_model_load(argv[1]);
    if (!m) return 1;
    float *buf = malloc(1 << 20);
    const ornith_layer *L0 = &m->layers[0], *L3 = &m->layers[3];

    dumpvec("blk.0.ssm_a", L0->ssm_a, buf, 32);
    dumpvec("blk.0.ssm_dt.bias", L0->ssm_dt_bias, buf, 32);
    dumpvec("blk.0.ssm_norm", L0->ssm_norm, buf, 128);
    dumpvec("blk.0.attn_norm", L0->attn_norm, buf, 2048);
    dumpvec("blk.0.post_attention_norm", L0->post_attention_norm, buf, 2048);
    dumpvec("blk.0.ssm_conv1d[c0]", L0->ssm_conv1d, buf, 8192);
    dumpvec("blk.3.attn_q_norm", L3->attn_q_norm, buf, 256);
    dumpvec("blk.3.attn_k_norm", L3->attn_k_norm, buf, 256);
    dumpvec("output_norm", m->output_norm, buf, 2048);
    dumpvec("token_embd[760]", m->token_embd, buf, 2048);
    if (ornith_dequant_row(m->token_embd->type,
                           (const char*)m->token_embd->data + 760LL * (m->token_embd->nbytes / m->token_embd->ne[1]),
                           2048, buf) == 0) {
        printf("embd row 760 type=%d nbytes=%lld rowbytes=%lld first=%.5f %.5f %.5f\n",
               m->token_embd->type, (long long)m->token_embd->nbytes,
               (long long)(m->token_embd->nbytes / m->token_embd->ne[1]), buf[0], buf[1], buf[2]);
    }
    /* first output-neuron row of attn_qkv (Q4_K) */
    if (ornith_dequant_row(L0->attn_qkv->type, L0->attn_qkv->data, 2048, buf) == 0) {
        printf("attn_qkv row0 type=%d: ", L0->attn_qkv->type);
        for (int i = 0; i < 8; i++) printf("%.4f ", buf[i]);
        printf("\n");
    }
    /* expert tensors: ne layout check */
    printf("ffn_gate_exps ne=%lld,%lld,%lld type=%d\n",
           (long long)L0->ffn_gate_exps->ne[0], (long long)L0->ffn_gate_exps->ne[1],
           (long long)L0->ffn_gate_exps->ne[2], L0->ffn_gate_exps->type);
    printf("ffn_down_exps ne=%lld,%lld,%lld type=%d\n",
           (long long)L0->ffn_down_exps->ne[0], (long long)L0->ffn_down_exps->ne[1],
           (long long)L0->ffn_down_exps->ne[2], L0->ffn_down_exps->type);
    printf("attn_qkv ne=%lld,%lld type=%d nbytes=%lld\n",
           (long long)L0->attn_qkv->ne[0], (long long)L0->attn_qkv->ne[1],
           L0->attn_qkv->type, (long long)L0->attn_qkv->nbytes);
    free(buf);
    return 0;
}

