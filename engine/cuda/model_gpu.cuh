/* model_gpu.cuh -- G5: the whole-model driver that chains the four verified
 * GPU sub-layers (G1 basic kernels, G2 full attention, G3 delta-net, G4 MoE)
 * into one decode step.  ASCII only.
 *
 * What this layer is and is not
 * -----------------------------
 * G5 adds NO math.  It is the scheduler that
 *   - owns the activation buffers, the KV cache, the delta-net state and the
 *     per-layer weight staging area on the device,
 *   - calls the sub-layers in exactly the order of
 *     docs/design/01-compute-graph.md, and
 *   - produces the G0 activation dump (docs/design/07-gpu-plan.md s1) so a run
 *     can be compared tag by tag against the W2-verified CPU oracle.
 *
 * The residual structure (01-compute-graph.md s2.5) is post-norm + a SECOND
 * residual, and the driver must reproduce it literally:
 *
 *   x = embd
 *   for L:
 *       h  = rmsnorm(x, attn_norm[L])
 *       a  = attn_or_deltanet(h)          <- L%02d_attn dump point
 *       x  = x + a                        <- residual 1 (before post-norm)
 *       pn = rmsnorm(x, post_attention_norm[L])
 *       f  = moe(pn)                      <- L%02d_moe dump point
 *       x  = x + f                        <- residual 2
 *   fn = rmsnorm(x, output_norm)
 *   logits = output_weight . fn
 *
 * `a` and `f` are the values BEFORE their residual add; the CPU side pins this
 * with the identity assertion  L%02d_h == L%(02d-1)_h + L%02d_attn + L%02d_moe
 * (error 0.000e+00).  This driver recomputes the same check on the host and
 * prints it in the dump summary, so a misplaced dump point cannot hide.
 *
 * Layer types (01-compute-graph.md s1)
 * -----------------------------------
 *   full attention : 3,7,11,15,19,23,27,31,35,39   (10 layers)
 *   delta-net      : every other layer in 0..39    (30 layers)
 * The set is written out explicitly in model_gpu.cu (g5_is_full_attn) AND
 * cross-checked against (L+1)%4==0 at open time; see the note there.  Do not
 * summarise it as "one in four" without keeping the L=0/1/2 and L=39 edges.
 *
 * Weight residency (why nothing is fully resident)
 * ------------------------------------------------
 * The model is 21.7 GB of mmap'ed weights and a P100 has 16 GB, so the driver
 * keeps only the LM head resident and streams one layer's weights into a
 * single reused staging arena (about 0.5 GB, dominated by the three 256-expert
 * Q4_K slabs at 144 MiB each = 432 MiB).  That is the deliberate G5 design:
 * G6 does the real TP2 split (docs/design/03-memory-split.md).
 * Two upload granularities exist:
 *   opt.sparse_moe == 0 : copy all 256 expert slabs of the layer (safe default)
 *   opt.sparse_moe == 1 : route first, then copy only the top-k slabs the MoE
 *                         is going to read (about 30x less PCIe traffic).  The
 *                         routing is recomputed identically inside
 *                         orn_moe_forward, so the selection matches.
 *
 * Return codes of orn_gpu_eval_token (all negative, one line on stderr each)
 *   -1 bad argument / context exhausted
 *   -2 CUDA runtime failure outside a sub-layer
 *   -3 weight staging (upload) failure
 *   -4 attn.cu  (orn_attn_layer_decode) returned non-zero -- its own ATTN_ERR|
 *      line names the step
 *   -5 deltanet.cu: orn_deltanet_token is void, so the driver checks
 *      cudaGetLastError() right after it and reports the first device error
 *   -6 moe.cu: orn_moe_forward is void as well, same technique
 *   -7 a G1 matvec/norm/gating call failed (MATVEC_ERR|.. on stderr)
 *   -8 LM head matvec failure
 *   -9 activation dump failure
 *  -10 the residual identity self-check failed (dump point misplaced)
 */

#ifndef ORNITH_CUDA_MODEL_GPU_CUH
#define ORNITH_CUDA_MODEL_GPU_CUH

#include <stdint.h>
#include <stddef.h>

#include "ornith.h"      /* ornith_model, ornith_hparams, ornith_tensor */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct orn_gpu_model orn_gpu_model;

/* Options.  Zero-initialise with orn_gpu_opt_init() then override. */
typedef struct orn_gpu_opt {
    int32_t n_ctx;        /* KV / delta-net state capacity in tokens         */
    int     sparse_moe;   /* 1 = copy only the top-k expert slabs per layer  */
    int     rpw;          /* rows per warp for the G1 GEMVs (0 -> 8)         */
    int     kv_f16;       /* 0 = fp32 KV (parity default), 1 = fp16 KV       */
    int     verbose;      /* 1 = one INFO line per layer stage               */
    const char *dump_dir; /* NULL = no dump; else G0 tag format in this dir  */
} orn_gpu_opt;

void orn_gpu_opt_init(orn_gpu_opt *o);

/* Device guard, same rule as selftest.cu: a Tesla P100 (compute 6.0) must be
 * visible, and it is pinned as the current device.  Returns 0 on success, -1
 * otherwise (reason on stdout).  A CLI must exit 3 when this fails, before it
 * allocates anything. */
int orn_gpu_device_guard(void);

/* Builds the device side.  `m` stays owned by the caller (mmap + tensor index);
 * every weight pointer handed to CUDA is a pointer into that mapping, copied
 * on demand.  Returns NULL on failure, with the reason on stderr. */
orn_gpu_model *orn_gpu_open(const ornith_model *m, const orn_gpu_opt *o);
void           orn_gpu_close(orn_gpu_model *g);

/* Runs one token at position `pos` (pos must equal the number of tokens already
 * evaluated) and copies the logits row (n_vocab floats) to `logits`.
 * 0 = ok, negative = failure (see the codes above). */
int orn_gpu_eval_token(orn_gpu_model *g, int32_t token, int32_t pos,
                       float *logits, int32_t logits_cap);

/* Bookkeeping / reporting. */
int     orn_gpu_n_used(const orn_gpu_model *g);      /* positions consumed   */
int     orn_gpu_n_ctx(const orn_gpu_model *g);
size_t  orn_gpu_vram_bytes(const orn_gpu_model *g);  /* bytes we allocated   */
const char *orn_gpu_last_error(const orn_gpu_model *g);
/* PCIe accounting for the whole run: how many weight bytes were pushed, in how
 * many cudaMemcpy calls.  Divided by the verbose line's cumulative upload_ms
 * this gives the EFFECTIVE bandwidth of the upload phase -- the number that says
 * whether the copy path is the problem or the byte count is. */
unsigned long long orn_gpu_upload_bytes(const orn_gpu_model *g);
unsigned long long orn_gpu_upload_calls(const orn_gpu_model *g);

#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_MODEL_GPU_CUH */

