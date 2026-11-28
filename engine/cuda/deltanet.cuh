/* deltanet.cuh -- G3 API: Gated DeltaNet (linear attention) layer, one token.
 *
 * Declared in its own header instead of common.cuh so that G3 does not have to
 * touch the shared G1 header (G2/G4 are editing their files in parallel).
 *
 * The semantics are those of engine/src/forward.c:layer_linear_attn(), which is
 * our W2-verified oracle.  Every non-obvious detail below was taken from that
 * file, not from prose:
 *
 *   - conv weight index k multiplies time (t - ck + 1 + k), so with conv_state
 *     rows ordered oldest..newest the current sample pairs with w[ck-1].
 *     Reversing this yields garbage tokens (proved by A/B on the CPU side).
 *   - GDN q/k normalisation is  v /= sqrt(sum(v^2) + eps)  (eps added to the
 *     SUM, not the mean), and then ONLY q is scaled by 1/sqrt(head_dim).
 *   - k head -> v head is a TILING: v head j reads k head (j % n_k_heads).
 *   - s is [v_heads][head_dim][head_dim] fp32, s[i][j] with i = the k/q axis and
 *     j = the v axis.  sk and o BOTH contract along i (axis 0).
 *   - ssm_norm is a plain RMSNorm(head_dim, eps) with weight, then * silu(z).
 *
 * ASCII only.
 */

#ifndef ORNITH_CUDA_DELTANET_CUH
#define ORNITH_CUDA_DELTANET_CUH

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ggml type ids accepted by orn_deltanet_token (see common.cuh / ornith.h) */
#define ORN_DN_F32  0
#define ORN_DN_F16  1
#define ORN_DN_Q4K  12
#define ORN_DN_Q6K  14

typedef struct {
    int   n_embd;    /* 2048                                  */
    int   k_heads;   /* 16   (ssm.group_count)                */
    int   v_heads;   /* 32   (ssm.time_step_rank)             */
    int   head_dim;  /* 128  (ssm.state_size) == Sd both axes */
    int   conv_k;    /* 4    (ssm.conv_kernel)                */
    float eps;       /* attention.layer_norm_rms_epsilon      */
} orn_dn_cfg;

typedef struct {
    int type_qkv, type_gate, type_beta, type_alpha, type_out;  /* ORN_DN_* */

    const void  *w_qkv;    /* [conv_dim, n_embd]  conv_dim = 2*kd + vd */
    const void  *w_gate;   /* [val_dim,  n_embd]  this is z             */
    const void  *w_beta;   /* [v_heads,  n_embd]                        */
    const void  *w_alpha;  /* [v_heads,  n_embd]                        */
    const void  *w_out;    /* [n_embd,   val_dim]                       */

    const float *w_attn_norm;  /* [n_embd]          F32 */
    const float *w_conv;       /* [conv_dim * conv_k] F32, index c*conv_k+k */
    const float *w_ssm_a;      /* [v_heads]         F32 */
    const float *w_dt_bias;    /* [v_heads]         F32 */
    const float *w_ssm_norm;   /* [head_dim]        F32 */
} orn_dn_weights;

typedef struct {
    /* conv_state: [conv_k-1][conv_dim] fp32, row 0 = OLDEST, zero at start */
    float *conv_state;
    /* state: [v_heads][head_dim][head_dim] fp32, zero at start */
    float *state;
} orn_dn_cache;

/* Scratch floats needed by orn_deltanet_token (device buffer). */
size_t orn_deltanet_scratch_floats(const orn_dn_cfg *c);

/* One-token delta-net sublayer.
 * x: [n_embd] device fp32, the residual stream BEFORE attn_norm.
 * y: [n_embd] device fp32, the sublayer output BEFORE the residual add
 *    (this is the L%02d_attn dump point).
 */
void orn_deltanet_token(const float *x, float *y, const orn_dn_weights *w,
                        orn_dn_cache *cache, const orn_dn_cfg *c,
                        float *scratch);

/* ---- individual stages, exported so the selftest can isolate each one ---- */

/* g[j] = softplus(alpha[j] + dt_bias[j]) * ssm_a[j]   (ssm_a is multiplied as
 * stored: the GGUF value is already -exp(A_log), no extra -exp)
 * beta[j] = sigmoid(beta_raw[j]) */
void orn_dn_gate(const float *alpha, const float *beta_raw, const float *dt_bias,
                 const float *ssm_a, float *g, float *beta, int n);

/* Causal depthwise conv, kernel conv_k, no bias, then SiLU.
 * cstate:  [conv_k-1][channels] previous samples, OLDEST FIRST
 * xcur:    [channels]            the current sample (qkv projection output)
 * w:       [channels][conv_k]    element (c, k) at w[c*conv_k + k]
 * y:       [channels]            conv_out = silu(sum_k x[k]*w[..k])
 * cstate_out may alias cstate (the shift is done per column, in place) and
 * receives the last conv_k-1 samples of the extended window. */
void orn_dn_conv(const float *cstate, const float *xcur, const float *w,
                 float *y, float *cstate_out, int channels, int conv_k);

/* Per-head normalisation of q and k:
 *   v /= sqrt(sum(v^2) + eps)   for every head of q and of k
 *   q *= 1/sqrt(head_dim)       for q only
 * q: [k_heads*head_dim], k: same, both in place. */
void orn_dn_qknorm(float *q, float *k, int k_heads, int head_dim, float eps);

/* One decode step of the delta-net state (fp32 throughout):
 *   S[i][j] *= exp(g)          ; sk[j] = sum_i S[i][j] k[i]
 *   d[j] = (v[j] - sk[j]) * beta
 *   S[i][j] += k[i] * d[j]     ; o[j] = sum_i S[i][j] q[i]
 * S: [v_heads][Sd][Sd] fp32, o: [v_heads][Sd] fp32, q/k are [k_heads][Sd]. */
void orn_dn_state(const float *q, const float *k, const float *v, const float *g,
                  const float *beta, float *S, float *o, int k_heads,
                  int v_heads, int Sd);

/* G15: the same state step with an explicit kernel variant, so the selftest can
 * compare every variant against the original on the SAME input.
 *   mode 0 = original three-pass kernel (the reference)
 *   mode 1 = two passes, rank-1 + o fused (bit-identical by construction)
 *   mode 2 = mode 1 with four adjacent columns per thread, float4 (bit-identical)
 *   mode 3 = shared-memory slab, one warp (32 columns) per block, bit-identical
 *   mode 4 = shared-memory slab, two warps (64 columns) per block, bit-identical
 *   mode 5 = G19 slab, one latency pass: no decay store (pass 2 recomputes the
 *            same product), write-out fused into pass 2, 16 staged loads in
 *            flight (bit-identical)
 *   mode 6 = mode 5 with 4 staged loads in flight (the conservative cut)
 *   mode 7 = mode 5 with FOUR warps sharing the staged copy (a copy has no
 *            summation order, so this is bit-identical too); warp 0 keeps the
 *            accumulation
 * orn_dn_state() itself dispatches on ORNITH_DN_STATE2 (default 3, 0 = revert).
 * A slab mode that does not fit sm_60 shared memory silently falls back to
 * mode 1 -- same arithmetic, so the fallback cannot change a number.
 */
void orn_dn_state_var(const float *q, const float *k, const float *v,
                      const float *g, const float *beta, float *S, float *o,
                      int k_heads, int v_heads, int Sd, int mode);

/* human-readable mode name, for the selftest and the window logs */
const char *orn_dn_state_mode_name(int mode);

/* G19: ssm_beta and ssm_alpha GEMV plus the gate scalar in ONE launch.
 *   braw[j]  = row j of w_beta  . x   (Q4_K, [nv, ne])
 *   alpha[j] = row j of w_alpha . x   (Q4_K, [nv, ne])
 *   beta[j]  = sigmoid(braw[j])
 *   g[j]     = softplus(alpha[j] + dt_bias[j]) * ssm_a[j]
 * Bit-identical to three launches (orn_matvec_q4k + orn_matvec_q4k + orn_dn_gate):
 * the row arithmetic is a verbatim copy of q4k_matvec_r<1,8> and the two scalar
 * formulas are the same ones dn_gate_kernel uses.
 * Returns 0 when the launch was issued, -1 for a shape it does not serve (the
 * caller must then run the original three launches).  Enabled by the caller via
 * ORNITH_DN_BA1=1, never on by default. */
int orn_dn_beta_alpha_gate(const void *w_beta, const void *w_alpha,
                           int type_beta, int type_alpha,
                           const float *x, float *braw, float *alpha,
                           const float *dt_bias, const float *ssm_a,
                           float *g, float *beta, int nv, int ne);

/* o[h] = rmsnorm(o[h], ssm_norm, eps) * silu(z[h]) for every v head.
 * tmp: [v_heads*head_dim] scratch. */
void orn_dn_norm_gated(float *o, const float *z, const float *w, int v_heads,
                       int head_dim, float eps, float *tmp);

/* G59: the same layer as three independently callable steps.  orn_deltanet_token
 * stays the default (ORNITH_ATTN_SPLIT=0); =1 composes these three, which is how
 * the split is proven behaviour neutral.  Stage C hands these row pointers of an
 * M-row matrix instead of a single scratch row. */
void orn_dn_proj_qkv(const float *x, const orn_dn_weights *w,
                     const orn_dn_cfg *c, float *scratch);
void orn_dn_core(const orn_dn_weights *w, orn_dn_cache *cache,
                 const orn_dn_cfg *c, float *scratch);
void orn_dn_proj_out(const float *oo, float *y, const orn_dn_weights *w,
                     const orn_dn_cfg *c);
#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_DELTANET_CUH */

