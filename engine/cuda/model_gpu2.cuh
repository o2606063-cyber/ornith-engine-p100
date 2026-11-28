/* model_gpu2.cuh -- G6: two-P100 resident driver (EP2 experts + TP2 dense).
 * ASCII only.
 *
 * Why this file exists
 * --------------------
 * G5 (model_gpu.cu) is correct but cannot be fast: 20.2 GB of weights do not
 * fit in one 16 GB P100, so G5 streams one layer at a time and pushes ~18 GB
 * through PCIe per token (measured 7.06 s/token, 6.2 s of it upload).  G6 stops
 * streaming: every weight is resident, split over two P100s, and the per-token
 * working set becomes ~1 GB of reads instead of 18 GB of copies.
 *
 * The split (docs/design/03-memory-split.md, do not redesign):
 *   routed experts    EP2  expert e lives on card (e & 1), 128 whole experts
 *                          per card, NEVER split by row
 *   everything dense  TP2  output rows (attn heads / ssm heads / vocab) split
 *                          in half, input stays the full 2048-wide hidden
 *   router            replicated  (F32 copy on both cards: removes 41 extra
 *                          exchanges AND any chance of a routing disagreement)
 *   token_embd        NOT resident -- one 1152 B row is read from the mmap per
 *                          token (cheaper than 155 MB/card we never re-read)
 *   3050              unused (sm_86 cannot even be compiled into this binary)
 *
 * The same frozen sub-layer TUs G5 uses are reused unchanged: attn.cu,
 * deltanet.cu, moe.cu's primitives, norm/rope/gating/matvec.  Everything they
 * need is derived from their own parameters, which is what makes TP2 possible
 * without touching them:
 *   orn_attn_layer_decode(..., n_embd=2048, n_head=8, n_head_kv=1, hd=256)
 *   orn_deltanet_token(..., cfg{k_heads=8, v_heads=16, hd=128})
 * and the weights handed to them are REPACKED at load time into the layout
 * those halved shapes imply (see the split table in README-g6.md).
 *
 * orn_moe_forward is NOT called: it gathers expert e at base + e*rows*row_bytes
 * with the absolute id, so it cannot address a compacted 128-expert card.  The
 * driver therefore chains the same primitives itself (orn_moe_route, the
 * GEMVs, orn_swiglu, and a byte-identical copy of moe.cu's weighted-accumulate
 * and sigmoid-gate kernels) and dispatches each of the 8 routed ids to the card
 * that owns it.  Arithmetic order inside one expert is identical to moe.cu;
 * only the final sum's association changes (documented in README-g6.md s6).
 *
 * Per-token cross-card traffic: 2 reductions per layer of 2048 fp32 = 8 KiB
 * each way (32 KiB wire), 80 reductions + 1 routing exchange = << the 2 ms
 * budget.  See README-g6.md s3 for the table.
 *
 * Return codes of orn_gpu2_eval_token (negative, one line on stderr each)
 *   -1 bad argument / position / geometry
 *   -2 CUDA runtime failure outside a sub-layer
 *   -3 weight residency (load) failure
 *   -4 attn.cu (orn_attn_layer_decode) returned non-zero
 *   -5 deltanet.cu: orn_deltanet_token is void -> cudaGetLastError() probe
 *   -6 a MoE GEMV / stage did not launch (orn_matvec_* returned -1)
 *   -7 a G1 matvec/norm/gating call failed
 *   -8 LM head matvec failure
 *   -9 cross-card reduction / staging failure
 */

#ifndef ORNITH_CUDA_MODEL_GPU2_CUH
#define ORNITH_CUDA_MODEL_GPU2_CUH

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>          /* FILE, for orn_gpu2_dry_run                      */

#include "ornith.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct orn_gpu2_model orn_gpu2_model;

typedef struct orn_gpu2_opt {
    int32_t n_ctx;      /* KV / delta-net state capacity in tokens            */
    int     rpw;        /* rows per warp for the G1 GEMVs (0 -> 8)           */
    int     kv_f16;     /* 0 = fp32 KV (parity default), 1 = fp16 KV         */
    int     verbose;    /* 1 = one INFO line per layer                      */
    int     moe_fused;  /* G8: 1 = batched multi-expert MoE GEMVs (bit-identical
                         * to the per-expert path; default 0 = legacy).       */
    int     moe_profile;/* G8: 1 = cudaEvent breakdown of the MoE window
                         * (--moe-profile: 6 buckets, dev + host issue time)  */
    int     time_account; /* G11: 0 = off (default: ZERO extra CUDA calls), 1 =
                           * coarse, 2 = fine.  When on, EVERY launch is bracketed
                           * by a cudaEvent pair on its own card's stream, so a
                           * per-card TIMELINE exists and the token can be
                           * reconciled:  sum(named segments) + gpu_idle + pre +
                           * post == wall, residual printed.  It records events
                           * only -- no launch is added, no arithmetic changes --
                           * but the flush costs a few ms, so tok/s from a
                           * --time-account run is NOT a benchmark number.     */
    int     launch_inventory; /* G16: 1 = per-token LAUNCH_INV| report -- every
                           * COUNTED launch site (the same sites that make up the
                           * `launch=` counter) with its per-token count and the
                           * HOST time of the window it issues in, top 20 by host
                           * time.  Default 0 (ZERO extra CUDA calls when off;
                           * no event is recorded, one clock read per site).
                           * The report FAILs if the per-site counts do not add up
                           * to `launch=`, so "did I cover all of them" is a
                           * printed verdict, not an assumption.  --launch-inventory
                           * or ORNITH_LAUNCH_INV=1. */
    int     moe_nslab_log; /* G10: 1 = one MOE_NSLAB| line per layer per card:
                         * the number of expert slabs THAT card actually serves
                         * (EP2 splits on e & 1, so the top-8 is not
                         * parity-balanced and this is 0..8, NOT k/2) plus the
                         * top-8 ids.  Printed in BOTH the legacy and the fused
                         * path, so a per-layer diff of two dumps can be read
                         * against the slab count that produced it.
                         * --moe-nslab-log.  Debug only: in the fused/device
                         * route path it costs one k-int D2H readback per layer
                         * per card (which the production fused path does not
                         * otherwise do), so it must never be on by default. */
    const char *dump_dir; /* NULL = no dump; else write the G0 tag set into this
                           * directory.  EVERY evaluated token APPENDS one row per
                           * tag, so row N = position N and the file lines up with
                           * `ornith-run --dump-dir D --dump-all-tokens`.  This is
                           * what makes "right at pos 0, wrong at pos 1" bisectable
                           * (the delta-net state is zero at pos 0, so row 0 alone
                           * proves nothing about the recurrent path).
                           * Costs 1 extra rmsnorm launch per layer per card --
                           * debug only. */
} orn_gpu2_opt;

void orn_gpu2_opt_init(orn_gpu2_opt *o);

/* Device guard: BOTH cards must be Tesla P100 (compute 6.0), otherwise -1 and
 * the reason on stdout.  A CLI must exit 3 on failure, before allocating. */
int orn_gpu2_device_guard(void);

/* Loads every weight onto the two cards (one-time, ~10.7 GB per card).  `m`
 * stays owned by the caller; pointers into its mmap are read, then copied. */
orn_gpu2_model *orn_gpu2_open(const ornith_model *m, const orn_gpu2_opt *o);
void            orn_gpu2_close(orn_gpu2_model *g);

/* Walks the WHOLE split plan (both cards, every layer, every window) and prints
 * the audit, touching NO GPU AT ALL: no device query, no cudaMalloc, no kernel,
 * no memcpy.  This is the check that runs outside a service window:
 *
 *     bin/ornith-gpu2 <gguf> --dry-run        (exit 0 = plan is consistent)
 *
 * Returns 0 on success, -1 on a geometry / missing-tensor / asymmetry failure
 * (each printed as a G6_ERR|... line naming the tensor and the layer). */
int orn_gpu2_dry_run(const ornith_model *m, const orn_gpu2_opt *o, FILE *out);

/* `--pack N`: runs the REAL packer for the first N layers.
 *   - always: replays the same windows into a malloc'ed host mirror (memcpy) and
 *     spot-checks the two index formulas that carry risk (expert e -> card e&1 /
 *     slot e>>1, and card c's local q block == GGUF rows [c*1024,+1024)).
 *     This part needs NO GPU.
 *   - if two P100s are visible: also cudaMalloc's N layers of arena per card,
 *     packs them, reads them back and demands byte identity with the mirror --
 *     the check that catches a host memcpy into device memory (the crash class
 *     of 2026-11-27 #2) and any mis-landed H2D.
 * VRAM: one layer is ~276 MiB/card, freed again.  Returns 0 / -1. */
int orn_gpu2_pack_probe(const ornith_model *m, const orn_gpu2_opt *o, int n_layers,
                        FILE *out);

/* One token at position `pos`; logits[n_vocab] (host) is written.
 * 0 = ok, negative = failure (codes above). */
int orn_gpu2_eval_token(orn_gpu2_model *g, int32_t token, int32_t pos,
                        float *logits, int32_t logits_cap);

/* ---------------------------------------------------------------- G55 ----
 * PREFILL ENTRY POINT.  Runs the whole prompt through the same 40 layers as
 * orn_gpu2_eval_token, ONE call, and does not produce logits for the prompt
 * positions: only the LAST position of the run fills `logits`.  That is not a
 * shortcut around the model, it is the definition of prefill -- the LM head is
 * a 248320-row Q6_K GEMV per card per position and its result for position i is
 * never read by anything.
 *
 * Returns 0, or the same negative codes as orn_gpu2_eval_token.  `ids` is
 * consumed at positions [n_used, n_used+n) and `g->n_used` advances by n, so a
 * decode loop can follow immediately.
 *
 * `out` may be NULL; when non-NULL every field of it is filled (all times ms).
 */
typedef struct orn_gpu2_prefill {
    double wall_ms;      /* the whole call, host clock                        */
    double tok_wall_ms;  /* sum of the per-token walls (excludes entry checks) */
    double dense_ms;     /* attn/deltanet sublayer issue span, both cards      */
    double moe_ms;       /* MoE window: routing, dispatch, GEMVs, wacc, reduce */
    double sync_ms;      /* the reduce launches' own issue spans               */
    double head_ms;      /* output_norm + LM head + logits D2H (last token)    */
    double align_ms;     /* the per-token two-card rendezvous this file adds   */
    double reduce_kib;   /* wire bytes of the reductions                       */
    long   n_reduce;
    long   n_launch;
    int32_t n_tokens;
} orn_gpu2_prefill_t;

int orn_gpu2_prefill(orn_gpu2_model *g, const int32_t *ids, int32_t n,
                     float *logits, int32_t logits_cap, orn_gpu2_prefill_t *out);

/* Raw bytes of the KV cache for the FULL-ATTENTION layers, rows [0,n_tokens),
 * both cards, K then V, in the cache's own element type.  Written to `path`
 * (binary).  Two runs over the same ids must produce byte-identical files --
 * that is the check that a prefill path did not perturb the cache. */
int orn_gpu2_kv_dump(orn_gpu2_model *g, int32_t n_tokens, const char *path);

/* Timing / bookkeeping of the LAST token, in milliseconds. */
typedef struct orn_gpu2_timing {
    double wall_ms;      /* whole step                                        */
    double dense_ms;     /* both cards' attn/deltanet issue+compute window     */
    double moe_ms;       /* MoE window (routing, dispatch, GEMVs, wacc)        */
    double sync_ms;      /* cross-card reductions + routing readback           */
    double head_ms;      /* output_norm + LM head + logits D2H                 */
    long   n_reduce;     /* cross-card reductions in this step                  */
    long   n_gemv;       /* GEMV dispatches issued                               */
    long   n_launch;     /* G8b: ALL launches issued in the step (both paths)   */
    double reduce_kib;   /* wire bytes moved by the reductions, KiB             */
} orn_gpu2_timing;

void   orn_gpu2_last_timing(const orn_gpu2_model *g, orn_gpu2_timing *t);
int    orn_gpu2_n_used(const orn_gpu2_model *g);
size_t orn_gpu2_vram_bytes(const orn_gpu2_model *g, int card);
/* cudaMemGetInfo on `card` (0/1); returns 0 on success. */
int    orn_gpu2_meminfo(int card, size_t *free_b, size_t *total_b);
/* Weight bytes each card is asked to hold (from the planner, no CUDA call). */
size_t orn_gpu2_weight_bytes(const orn_gpu2_model *g, int card);
const char *orn_gpu2_last_error(const orn_gpu2_model *g);

#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_MODEL_GPU2_CUH */



