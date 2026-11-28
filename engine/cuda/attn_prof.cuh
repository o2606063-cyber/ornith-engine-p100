/* attn_prof.cuh -- G15: sub-segment timeline INSIDE the attn sub-layer.
 *
 * WHY.  G11's TA_ATTN is one 7.5 ms bucket covering two frozen sub-layers
 * (30x deltanet + 10x full attention).  A single number cannot say whether the
 * GEMVs, the linear-attention state, or the conv are the cost, and every
 * optimisation attempt made on a guess in this project has been wrong twice.
 * So: one cudaEvent pair per named sub-segment, recorded on the card's stream at
 * the exact place the launch goes, resolved and merged once per token.
 *
 * DESIGN CONSTRAINTS
 *   - attn.cu and deltanet.cu each include this header only; no other file has
 *     to know it exists, and nothing here touches ta_* or the tracked kernels.
 *   - when off, a hook is one load + branch (the caller's `if (orn_ap_on)`
 *     inline wrapper), so the fast path is unchanged.
 *   - events belong to the device that was current when they were created, so
 *     there is one pool PER DEVICE (same reason as g8_prof_* and ta_*).
 *   - cudaEventElapsedTime is NOT called at the marker: it forces a query and
 *     can drain the queue.  Events are resolved in one batch per token, after
 *     the last end event of that card has completed (one sync per card).
 *   - measurement cost: 2 records per sub-segment.  That is instrumentation,
 *     never a fast path -- do not read tok/s from an ORNITH_ATTN_PROF run.
 *
 * ASCII only.
 */

#ifndef ORNITH_CUDA_ATTN_PROF_CUH
#define ORNITH_CUDA_ATTN_PROF_CUH

#ifdef __cplusplus
extern "C" {
#endif

/* Sub-segments.  Flat and non-overlapping inside TA_ATTN: the sum of the
 * children must reconcile with the parent (checked in orn_ap_flush). */
enum {
    AP_NONE = 0,
    /* ---- delta-net (linear attention) layers, 30 per token --------------- */
    AP_DN_NORM,   /* A1  rmsnorm(x, attn_norm)                              */
    AP_DN_QKV,    /* A2  attn_qkv GEMV (conv1d is AP_DN_CONV, reported apart)*/
    AP_DN_CONV,   /* A7  causal conv1d k=4 depthwise + SiLU, all channels   */
    AP_DN_GATEZ,  /* A3/A4/A5/A6  gate(z) + beta + alpha GEMV + g/beta kern */
    AP_DN_QKN,    /* A10 l2norm on q and k (+ q scale)                      */
    AP_DN_STATE,  /* A12 decay + sk + rank-1 + o over s[128][128]           */
    AP_DN_NGATE,  /* A14 ssm_norm(o) * silu(z)  (rmsnorm + silu + mul)       */
    AP_DN_OUT,    /* A15 ssm_out GEMV                                       */
    /* ---- full attention layers, 10 per token ----------------------------- */
    AP_FN_NORM,   /* B1  rmsnorm(x, attn_norm)                              */
    AP_FN_QKV,    /* B2..B7  q GEMV+split+qnorm, k GEMV, v GEMV+knorm       */
    AP_FN_ROPE,   /* B8  pos4 + imrope table + apply on q and k             */
    AP_FN_KVW,    /* KV append at slot pos                                  */
    AP_FN_SC,     /* B9a scores q.K over 0..pos                             */
    AP_FN_SM,     /* B9b softmax over nt                                    */
    AP_FN_PV,     /* B9c PV accumulation                                    */
    AP_FN_GATE,   /* B10 sigmoid gate * z                                   */
    AP_FN_WO,     /* B11 attn_output GEMV                                   */
    AP_NSEG_
};

/* 1 when ORNITH_ATTN_PROF is 1 (per-token table) or 2 (averages only). */
extern int orn_ap_on;

void orn_ap_init(void);      /* reads the env var, allocates; no-op when off */
void orn_ap_free(void);      /* destroys events, call before the model close  */
void orn_ap_begin_(int seg); /* caller has already made the card current      */
void orn_ap_end_(int seg);
void orn_ap_flush(int pos);  /* once per token, after the last kernel         */
void orn_ap_summary(void);   /* averaged over every token, printed in close   */

static __inline__ void orn_ap_begin(int seg) { if (orn_ap_on) orn_ap_begin_(seg); }
static __inline__ void orn_ap_end(int seg)   { if (orn_ap_on) orn_ap_end_(seg); }

#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_ATTN_PROF_CUH */
