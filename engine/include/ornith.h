/* ornith.h -- public interface for the self-hosted Ornith-1.5-35B-A3B engine.
 *
 * ASCII ONLY. This file is transferred through a pipe that drops non-ASCII.
 *
 * Design notes:
 *  - Stage 1 (this milestone) is a CPU fp32 reference implementation. It exists
 *    to be CORRECT and comparable to llama.cpp, not fast. GPU kernels come later.
 *  - Model is qwen35moe: 40 layers where 30 are delta-net (gated linear attention,
 *    tensors ssm_*) and 10 are full attention (layer index 3,7,11,...,39).
 *    blk.40 is an MTP/nextn head, unused for plain generation.
 *  - Every layer has a 256-expert MoE (top-8) plus a shared expert.
 *  - See docs/design/arch-inventory.txt for the authoritative tensor inventory
 *    and docs/design/01-compute-graph.md for the per-operator contract.
 */
#ifndef ORNITH_H
#define ORNITH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ GGUF */

typedef struct ornith_gguf ornith_gguf;

typedef struct ornith_tensor {
    const char *name;
    int32_t     type;      /* ggml_type id: 0=F32 1=F16 12=Q4_K 14=Q6_K ... */
    int32_t     n_dims;
    int64_t     ne[4];     /* ne[0] is the contiguous dimension */
    int64_t     n_elements;
    const void *data;      /* pointer into the mmap'ed file */
    int64_t     nbytes;
} ornith_tensor;

/* Opens and mmaps the file. Returns NULL on error (message printed to stderr). */
ornith_gguf *ornith_gguf_open(const char *path);
void         ornith_gguf_close(ornith_gguf *g);

/* Metadata access. Scalar getters return 0 / 0.0 / NULL when absent. */
uint64_t     ornith_gguf_get_u64(ornith_gguf *g, const char *key);
int64_t      ornith_gguf_get_i64(ornith_gguf *g, const char *key);
double       ornith_gguf_get_f64(ornith_gguf *g, const char *key);
const char  *ornith_gguf_get_str(ornith_gguf *g, const char *key);

/* Number of string items in a string array metadata entry (e.g. tokenizer.ggml.tokens). */
int64_t      ornith_gguf_array_len(ornith_gguf *g, const char *key);
const char  *ornith_gguf_array_str(ornith_gguf *g, const char *key, int64_t i);
/* Raw int32 array item (e.g. tokenizer.ggml.token_type). Returns 0 when absent. */
int32_t      ornith_gguf_array_i32(ornith_gguf *g, const char *key, int64_t i);

ornith_tensor *ornith_gguf_find(ornith_gguf *g, const char *name);

/* ------------------------------------------------------------- dequantize */
/* Converts n_elements of the given tensor (or a slice of its rows) to fp32.
 * Stage 1 only needs F32, F16, Q4_K and Q6_K. Others may return -1. */
int ornith_dequant_row(int32_t type, const void *row_data, int64_t n_elements, float *dst);

/* ------------------------------------------------------------------ model */

#define ORNITH_MAX_LAYERS 48

typedef struct ornith_layer {
    int is_full_attention;      /* 1 = full attention, 0 = delta-net */

    /* both templates */
    const ornith_tensor *attn_norm;
    const ornith_tensor *post_attention_norm;
    const ornith_tensor *ffn_gate_inp;       /* [2048, 256] router */
    const ornith_tensor *ffn_gate_inp_shexp; /* [2048]    shared-expert gate */
    const ornith_tensor *ffn_gate_exps;      /* [2048, 512, 256] */
    const ornith_tensor *ffn_up_exps;        /* [2048, 512, 256] */
    const ornith_tensor *ffn_down_exps;      /* [512, 2048, 256] */
    const ornith_tensor *ffn_gate_shexp;
    const ornith_tensor *ffn_up_shexp;
    const ornith_tensor *ffn_down_shexp;

    /* full attention only */
    const ornith_tensor *attn_q;      /* [2048, 8192] = q + output gate, head-interleaved */
    const ornith_tensor *attn_k;      /* [2048, 512]  */
    const ornith_tensor *attn_v;      /* [2048, 512]  */
    const ornith_tensor *attn_output; /* [4096, 2048] */
    const ornith_tensor *attn_q_norm; /* [256] per-head */
    const ornith_tensor *attn_k_norm; /* [256] per-head */

    /* delta-net only */
    const ornith_tensor *attn_qkv;      /* [2048, 8192] = q(2048) k(2048) v(4096) */
    const ornith_tensor *attn_gate;     /* [2048, 4096] = z, SiLU gate on ssm_norm */
    const ornith_tensor *ssm_conv1d;    /* [4, 8192] F32 */
    const ornith_tensor *ssm_a;         /* [32] F32 */
    const ornith_tensor *ssm_dt_bias;   /* [32] F32 */
    const ornith_tensor *ssm_alpha;     /* [2048, 32] */
    const ornith_tensor *ssm_beta;      /* [2048, 32] */
    const ornith_tensor *ssm_norm;      /* [128] F32 */
    const ornith_tensor *ssm_out;       /* [4096, 2048] */
} ornith_layer;

typedef struct ornith_hparams {
    int32_t n_layer;            /* 40 usable layers (blk.40 excluded) */
    int32_t n_embd;             /* 2048 */
    int32_t n_vocab;            /* 248320 */
    int32_t n_head;             /* 16 */
    int32_t n_head_kv;          /* 2 */
    int32_t head_dim;           /* 256 */
    int32_t rope_dim;           /* 64 (only the first 64 of each head rotate) */
    int32_t rope_sections[4];   /* {11,11,10,0} mrope */
    double  rope_freq_base;     /* 1e7 */
    int32_t n_expert;           /* 256 */
    int32_t n_expert_used;      /* 8 */
    int32_t n_ff_exp;           /* 512 */
    int32_t n_ff_shexp;         /* 512 */
    double  rms_eps;            /* 1e-6 */

    /* delta-net (ssm) */
    int32_t ssm_inner;          /* 4096 */
    int32_t ssm_state;          /* 128 */
    int32_t ssm_groups;         /* 16 */
    int32_t ssm_dt_rank;        /* 32 */
    int32_t ssm_conv_kernel;    /* 4 */
    int32_t ssm_k_heads;        /* 16 (q/k head count of the linear template) */
    int32_t ssm_v_heads;        /* 32 (v head count of the linear template) */
    int32_t ssm_head_dim;       /* 128 */
} ornith_hparams;

typedef struct ornith_model {
    ornith_gguf        *gguf;
    ornith_hparams      hp;
    const ornith_tensor *token_embd;   /* [2048, 248320] */
    const ornith_tensor *output_norm;  /* [2048] F32 */
    const ornith_tensor *output;       /* [2048, 248320] Q6_K */
    ornith_layer        layers[ORNITH_MAX_LAYERS];

    /* per-sequence runtime state, allocated by ornith_state_new */
    void               *impl;
} ornith_model;

/* Loads metadata + tensor index. Does NOT dequantize the whole file (mmap only). */
ornith_model *ornith_model_load(const char *gguf_path);
void          ornith_model_free(ornith_model *m);

/* -------------------------------------------------------------- tokenizer */

typedef struct ornith_tokenizer ornith_tokenizer;

ornith_tokenizer *ornith_tokenizer_new(ornith_gguf *g);
void              ornith_tokenizer_free(ornith_tokenizer *t);
/* Returns token count written to out (>=0), or -1 on error. */
int32_t           ornith_tokenize(ornith_tokenizer *t, const char *text, int add_bos,
                                  int32_t *out, int32_t out_cap);
/* Piece-wise detokenization: appends the text of one token to buf. */
const char       *ornith_token_text(ornith_tokenizer *t, int32_t id);
int32_t           ornith_token_eos(ornith_tokenizer *t);
int32_t           ornith_token_bos(ornith_tokenizer *t);

/* ---------------------------------------------------------- inference state */

typedef struct ornith_state ornith_state;

/* n_ctx = context length in tokens; kv/ssm state sized from it. */
ornith_state *ornith_state_new(ornith_model *m, int32_t n_ctx);
void          ornith_state_free(ornith_state *s);

/* Runs the prompt through the model and fills logits for the LAST token.
 * Returns 0 on success. logits must hold n_vocab floats. */
int ornith_eval_prompt(ornith_state *s, const int32_t *tokens, int32_t n_tokens, float *logits);

/* Evaluates one more token and fills logits. */
int ornith_eval_token(ornith_state *s, int32_t token, float *logits);

/* Greedy generation. Stops at eos / n_predict / n_ctx. Writes generated token
 * ids (excluding the prompt) into out. Returns count, or -1 on error. */
int32_t ornith_generate(ornith_model *m, ornith_tokenizer *t,
                        const int32_t *prompt, int32_t n_prompt,
                        int32_t n_predict, float temperature, int32_t *out, int32_t out_cap);

#ifdef __cplusplus
}
#endif
#endif /* ORNITH_H */
