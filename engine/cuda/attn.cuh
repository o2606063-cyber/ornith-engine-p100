/* attn.cuh -- G2 API: full-attention layer (decode, q_len = 1) + KV cache.
 *
 * ASCII only.  Deliberately kept out of common.cuh so that the G1 file stays
 * byte-identical to the 19/19-verified version and the G3/G4 workers do not
 * have to touch this header to add their own kernels.
 *
 * Contract this API implements (docs/design/01-compute-graph.md s2.2 / s2.5):
 *   B1  attn_norm      RMSNorm(2048), F32 weight, fp32 compute
 *   B2  attn_q GEMV    [2048, 8192] -> 8192 = q(16 head x 256) + gate(16 x 256)
 *   B3  split          HEAD-INTERLEAVED: head h owns rows [h*512, h*512+512),
 *                      first 256 = q_h, next 256 = gate_h.  A contiguous
 *                      4096/4096 block split is silently wrong.
 *   B4  attn_q_norm    per-head RMSNorm(256) with a [256] F32 weight, BEFORE RoPE
 *   B5  attn_k GEMV    [2048, 512] -> 2 KV heads x 256
 *   B6  attn_k_norm    per-head RMSNorm(256), BEFORE RoPE
 *   B7  attn_v GEMV    [2048, 512], no norm
 *   B8  IMRoPE(q), IMRoPE(k)   first 64 dims of every 256-dim head only
 *   B9  GQA            q head h <-> kv head h / (n_head/n_head_kv) (8:1),
 *                      scale = 1/sqrt(256) = 1/16 for full attention
 *                      (delta-net uses 1/sqrt(128); the two must not be mixed)
 *   B10 gate           att[h*256+d] *= sigmoid(gate[h*256+d])   (sigmoid, not SiLU)
 *   B11 attn_output    [4096, 2048] GEMV -> 2048
 *   B12 the result is the sublayer output BEFORE the residual add:
 *         x += attn_out;  r = x;  x += moe(post_norm(x))
 *       so orn_attn_layer_decode writes attn_out and never touches x.
 */

#ifndef ORNITH_ATTN_CUH
#define ORNITH_ATTN_CUH

#include <cstdint>

/* ggml type ids (same numbering as ornith.h) */
#define ORN_T_F32   0
#define ORN_T_F16   1
#define ORN_T_Q4K  12
#define ORN_T_Q6K  14

/* KV storage element type.  fp16 first (0.5625 B/weight equivalent halves the
 * cache); q8_0 / int8 is left for later, see docs/design/04-longctx-verify.md s1 */
#define ORN_KV_F32  0
#define ORN_KV_F16  1

struct orn_attn_ws;

/* Per-layer weight bundle.  type_* is the ggml type of the matching pointer. */
typedef struct orn_attn_w {
    const void  *wq;      int type_q;   /* [n_embd, 2*n_head*head_dim]  */
    const void  *wk;      int type_k;   /* [n_embd, n_head_kv*head_dim] */
    const void  *wv;      int type_v;   /* [n_embd, n_head_kv*head_dim] */
    const void  *wo;      int type_o;   /* [n_head*head_dim, n_embd]    */
    const float *attn_norm;             /* [n_embd] F32 */
    const float *q_norm;                /* [head_dim] F32 */
    const float *k_norm;                /* [head_dim] F32 */
} orn_attn_w;

extern "C" {

/* ------------------------------------------------------------- kvcache.cu --
 * One object holds every layer.  Layout [n_layer][n_ctx][n_head_kv*head_dim],
 * K and V in separate blocks, stored in `type` (ORN_KV_F16 / ORN_KV_F32).
 * Writes are addressed by (layer, pos), so a slot can be rewritten in place
 * (G5 speculation / prefix reuse). */
void *orn_kv_new(int n_layer, int n_ctx, int n_head_kv, int head_dim, int type);
void  orn_kv_free(void *kv);
/* k / v: [n_head_kv*head_dim] fp32 on the device.  Returns 0, or -1 on a bad
 * layer/pos/argument. */
int   orn_kv_append(void *kv, int layer, int pos, const float *k, const float *v);
int   orn_kv_type(const void *kv);
int   orn_kv_n_ctx(const void *kv);
int   orn_kv_row_elems(const void *kv);      /* n_head_kv * head_dim */
/* device base of layer `layer`; row `pos` is base + pos*row_elems */
void *orn_kv_kptr(void *kv, int layer);
/* Debug only: one stored row back to the host as fp32 (which: 0 = K, 1 = V). */
int   orn_kv_row_to_host(const void *kv, int layer, int pos, int which, float *dst,
                         int cap);
void *orn_kv_vptr(void *kv, int layer);

/* ----------------------------------------------------------------- attn.cu --
 * qg -> (q, gate) head-interleaved split.  qg: [n_head*2*head_dim],
 * q/z: [n_head*head_dim].  Exposed so the selftest can pin the interleave
 * contract on its own; the layer path calls it internally. */
void orn_attn_split_qgate(const float *qg, float *q, float *z, int n_head,
                          int head_dim);

/* Scratch buffers, all device memory. */
struct orn_attn_ws *orn_attn_ws_new(int n_ctx, int n_head, int n_head_kv,
                                    int head_dim, int n_embd);
void orn_attn_ws_free(struct orn_attn_ws *ws);
/* Upload inv_freq[n_rot/2] (host) once; orn_imrope_table needs it on device. */
int  orn_attn_ws_set_inv_freq(struct orn_attn_ws *ws, const float *inv_freq,
                              int n_rot);

/* Debug: snapshot / read back intermediates of the last decode call.
 * stage ids are documented next to the implementation in attn.cu.  Intended for
 * the selftest only; the snapshot costs one D2D copy of 16 KB per call and only
 * happens when orn_attn_ws_set_debug(ws, 1) has been called. */
int  orn_attn_ws_set_debug(struct orn_attn_ws *ws, int on);
int  orn_attn_ws_peek(struct orn_attn_ws *ws, int stage, float *host_dst, int cap);

/* One full-attention layer for exactly one token (decode, q_len = 1).
 *
 *   x           [n_embd] DEVICE input = hidden state at layer entry.  Must be
 *               16-byte aligned (2048 floats = 8192 B, so a row of a device
 *               activation block always is).  Passing HOST memory here is the
 *               classic way to lose a window: the first G2 run did exactly that
 *               and all 10 layers failed at pos 0 with a bare -1.
 *   pre_normalized  1 => x is already the attn_norm output (B1 skipped, x used
 *                   in place); the selftest uses this with the dumped
 *                   L%02d_norm row
 *   attn_out    [n_embd] device output, the sublayer result BEFORE the
 *                   residual add
 *   kv/layer/pos    the token is written to KV slot `pos`; attention runs over
 *                   positions 0..pos (causal, q_len = 1)
 *   inv_freq    [n_rot/2] device table (see orn_attn_ws_set_inv_freq)
 *
 * Return value: 0 on success, or a distinct negative code that names the step
 * that failed (-11 null arg, -12 geometry, -13 ws geometry, -14 pos vs ws,
 * -15 pos vs KV capacity, -16 inv_freq, -17 GEMV dispatch, -18 pos upload,
 * -19 KV append, -20 KV pointer), each accompanied by one
 * ATTN_ERR|code=..|step=..|detail=.. line on stderr.  All validation runs
 * before the first kernel launch, so a non-zero return never leaves a
 * half-written KV row behind.
 */
int orn_attn_layer_decode(const orn_attn_w *w,
                          const float *x, int pre_normalized, float *attn_out,
                          void *kv, int layer, int pos, struct orn_attn_ws *ws,
                          int n_embd, int n_head, int n_head_kv, int head_dim,
                          int n_rot, const float *inv_freq, float eps);

/* G59: the same layer as three independently callable steps.  The monolithic
 * entry above stays the default (ORNITH_ATTN_SPLIT=0) and is not routed
 * through these; =1 makes it compose them instead, which is how the split is
 * proven behaviour neutral.  `hn` is the workspace row the norm output goes to
 * (ws->h); qg/q/z/kb/vb are the projection destinations (ws->*).  Stage C will
 * pass row pointers of an M-row matrix here instead. */
int orn_attn_proj_qkv(const orn_attn_w *w, const float *x, int pre_normalized,
                      float *hn, float *qg, float *q, float *z, float *kb,
                      float *vb, int n_embd, int n_head, int n_head_kv,
                      int head_dim, float eps);
int orn_attn_core(void *kv, int layer, int pos, struct orn_attn_ws *ws,
                  int n_head, int n_head_kv, int head_dim, int n_rot);
/* G75: point the workspace at one row of an M-row batch.  A null NEW pointer
 * leaves that field alone; a null OUT pointer is not written, so the same
 * call both saves (all-new null) and restores (out null).  Mutates the
 * workspace decode uses, so a caller must restore before it returns. */
int orn_attn_ws_swap_rows(struct orn_attn_ws *ws, float *q, float *z,
                          float *kb, float *vb, float *att,
                          float **oq, float **oz, float **okb,
                          float **ovb, float **oat);

int orn_attn_proj_wo(const orn_attn_w *w, const float *att, float *attn_out,
                     int n_embd, int n_head, int head_dim);

} /* extern "C" */

#endif /* ORNITH_ATTN_CUH */

