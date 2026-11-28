/* model.c -- metadata -> hparams + tensor index. CPU fp32 reference, stage 1.
 * ASCII only. */
#include "ornith.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARCH "qwen35moe"

static uint64_t mu64(ornith_gguf *g, const char *suffix)
{
    char key[160];
    snprintf(key, sizeof key, "%s.%s", ARCH, suffix);
    return ornith_gguf_get_u64(g, key);
}

static const ornith_tensor *find(ornith_gguf *g, const char *fmt, int il, const char *suffix)
{
    char name[192];
    snprintf(name, sizeof name, fmt, il, suffix);
    const ornith_tensor *t = ornith_gguf_find(g, name);
    if (!t) fprintf(stderr, "ornith: missing tensor %s\n", name);
    return t;
}

static const ornith_tensor *findb(ornith_gguf *g, const char *fmt, int il)
{
    char name[192];
    snprintf(name, sizeof name, fmt, il);
    const ornith_tensor *t = ornith_gguf_find(g, name);
    if (!t) fprintf(stderr, "ornith: missing tensor %s\n", name);
    return t;
}

ornith_model *ornith_model_load(const char *gguf_path)
{
    ornith_gguf *g = ornith_gguf_open(gguf_path);
    if (!g) return NULL;

    ornith_model *m = (ornith_model *)calloc(1, sizeof(ornith_model));
    if (!m) { ornith_gguf_close(g); return NULL; }
    m->gguf = g;

    ornith_hparams *hp = &m->hp;
    int32_t block_count = (int32_t)mu64(g, "block_count");
    int32_t nextn       = (int32_t)mu64(g, "nextn_predict_layers");

    hp->n_embd   = (int32_t)mu64(g, "embedding_length");
    hp->n_head   = (int32_t)mu64(g, "attention.head_count");
    hp->n_head_kv= (int32_t)mu64(g, "attention.head_count_kv");
    hp->rope_dim = (int32_t)mu64(g, "rope.dimension_count");
    hp->rope_freq_base = ornith_gguf_get_f64(g, ARCH ".rope.freq_base");
    hp->n_expert = (int32_t)mu64(g, "expert_count");
    hp->n_expert_used = (int32_t)mu64(g, "expert_used_count");
    hp->n_ff_exp = (int32_t)mu64(g, "expert_feed_forward_length");
    hp->n_ff_shexp = (int32_t)mu64(g, "expert_shared_feed_forward_length");
    hp->rms_eps  = ornith_gguf_get_f64(g, ARCH ".attention.layer_norm_rms_epsilon");
    hp->ssm_inner = (int32_t)mu64(g, "ssm.inner_size");
    hp->ssm_state = (int32_t)mu64(g, "ssm.state_size");
    hp->ssm_groups = (int32_t)mu64(g, "ssm.group_count");
    hp->ssm_dt_rank = (int32_t)mu64(g, "ssm.time_step_rank");
    hp->ssm_conv_kernel = (int32_t)mu64(g, "ssm.conv_kernel");
    if (hp->n_ff_shexp == 0) hp->n_ff_shexp = 512;
    if (hp->ssm_dt_rank == 0) hp->ssm_dt_rank = 32;
    if (hp->ssm_groups == 0) hp->ssm_groups = 16;
    if (hp->ssm_state == 0) hp->ssm_state = 128;
    if (hp->ssm_conv_kernel == 0) hp->ssm_conv_kernel = 4;
    if (hp->rope_freq_base <= 0.0) hp->rope_freq_base = 1e7;
    if (hp->rms_eps <= 0.0) hp->rms_eps = 1e-6;

    /* derived */
    hp->n_layer   = block_count - (nextn > 0 ? nextn : 0);
    hp->head_dim  = (int32_t)((hp->n_embd * 0) + 0); /* set from attn_q shape below */
    hp->ssm_k_heads = hp->ssm_groups;                 /* 16 */
    hp->ssm_v_heads = hp->ssm_dt_rank;                /* 32 */
    hp->ssm_head_dim = hp->ssm_state;                 /* 128 */

    /* vocab from token_embd */
    m->token_embd   = ornith_gguf_find(g, "token_embd.weight");
    m->output_norm  = ornith_gguf_find(g, "output_norm.weight");
    m->output       = ornith_gguf_find(g, "output.weight");
    if (!m->token_embd || !m->output_norm || !m->output) {
        fprintf(stderr, "ornith: missing global tensors\n");
        free(m); ornith_gguf_close(g); return NULL;
    }
    hp->n_vocab = (int32_t)m->token_embd->ne[1];

    /* rope sections */
    hp->rope_sections[0] = 11; hp->rope_sections[1] = 11;
    hp->rope_sections[2] = 10; hp->rope_sections[3] = 0;

    for (int il = 0; il < hp->n_layer; il++) {
        ornith_layer *L = &m->layers[il];
        L->is_full_attention = ((il + 1) % 4 == 0) ? 1 : 0;

        L->attn_norm = findb(g, "blk.%d.attn_norm.weight", il);
        L->post_attention_norm = findb(g, "blk.%d.post_attention_norm.weight", il);
        L->ffn_gate_inp = findb(g, "blk.%d.ffn_gate_inp.weight", il);
        L->ffn_gate_inp_shexp = findb(g, "blk.%d.ffn_gate_inp_shexp.weight", il);
        L->ffn_gate_exps = findb(g, "blk.%d.ffn_gate_exps.weight", il);
        L->ffn_up_exps = findb(g, "blk.%d.ffn_up_exps.weight", il);
        L->ffn_down_exps = findb(g, "blk.%d.ffn_down_exps.weight", il);
        L->ffn_gate_shexp = findb(g, "blk.%d.ffn_gate_shexp.weight", il);
        L->ffn_up_shexp = findb(g, "blk.%d.ffn_up_shexp.weight", il);
        L->ffn_down_shexp = findb(g, "blk.%d.ffn_down_shexp.weight", il);

        if (L->is_full_attention) {
            L->attn_q = findb(g, "blk.%d.attn_q.weight", il);
            L->attn_k = findb(g, "blk.%d.attn_k.weight", il);
            L->attn_v = findb(g, "blk.%d.attn_v.weight", il);
            L->attn_output = findb(g, "blk.%d.attn_output.weight", il);
            L->attn_q_norm = findb(g, "blk.%d.attn_q_norm.weight", il);
            L->attn_k_norm = findb(g, "blk.%d.attn_k_norm.weight", il);
            if (L->attn_q) hp->head_dim = (int32_t)(L->attn_q->ne[1] / (2 * hp->n_head));
        } else {
            L->attn_qkv = findb(g, "blk.%d.attn_qkv.weight", il);
            L->attn_gate = findb(g, "blk.%d.attn_gate.weight", il);
            L->ssm_conv1d = findb(g, "blk.%d.ssm_conv1d.weight", il);
            L->ssm_a = find(g, "blk.%d.%s", il, "ssm_a");
            L->ssm_dt_bias = find(g, "blk.%d.%s", il, "ssm_dt.bias");
            L->ssm_alpha = findb(g, "blk.%d.ssm_alpha.weight", il);
            L->ssm_beta = findb(g, "blk.%d.ssm_beta.weight", il);
            L->ssm_norm = findb(g, "blk.%d.ssm_norm.weight", il);
            L->ssm_out = findb(g, "blk.%d.ssm_out.weight", il);
        }
    }
    if (hp->head_dim == 0) hp->head_dim = 256;

    fprintf(stderr,
            "ornith: loaded %s  layers=%d embd=%d vocab=%d heads=%d/%d hd=%d "
            "rope=%d base=%.0f experts=%d/%d ff=%d shexp=%d ssm=%d/%d\n",
            gguf_path, hp->n_layer, hp->n_embd, hp->n_vocab, hp->n_head,
            hp->n_head_kv, hp->head_dim, hp->rope_dim, hp->rope_freq_base,
            hp->n_expert_used, hp->n_expert, hp->n_ff_exp, hp->n_ff_shexp,
            hp->ssm_inner, hp->ssm_state);
    return m;
}

void ornith_model_free(ornith_model *m)
{
    if (!m) return;
    if (m->impl) { extern void ornith__impl_free(void *); ornith__impl_free(m->impl); }
    if (m->gguf) ornith_gguf_close(m->gguf);
    free(m);
}

