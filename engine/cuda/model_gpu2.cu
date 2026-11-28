/* model_gpu2.cu -- G6: two-P100 whole-model decode driver, all weights resident.
 * ASCII only.  See model_gpu2.cuh for the contract and README-g6.md for the
 * split table, the communication budget and the measured method.
 *
 *   embd gather -> 40 x { TP2 sublayer, reduce, residual, post_norm,
 *                         EP2 MoE, reduce, residual } -> output_norm -> TP2 head
 *
 * Three things this file does NOT do, on purpose:
 *   - it never calls orn_moe_forward: that API gathers expert e at
 *     base + e*rows*row_bytes with the ABSOLUTE id, so it cannot address a card
 *     that holds experts {c, c+2, c+4, ...} in a compact 128-expert layout.  The
 *     driver chains the same primitives (orn_moe_route / orn_matvec_* /
 *     orn_swiglu) itself and keeps moe.cu's exact per-expert arithmetic order.
 *   - it never enables P2P or peer copies: every byte that crosses goes through
 *     pinned host staging (red line s7.3: P2P measured 10.7x slower here).
 *   - it never streams weights per token: the only per-token H2D is the 1152 B
 *     embedding row plus the reductions themselves.
 *
 * Traps carried over from G5 (all three are guarded here):
 *   1. ffn_down_exps changes TYPE per layer (Q4_K on 20 layers, Q6_K on 21), so
 *      every row stride is recomputed from that tensor's own type + ne[] at load
 *      time (g6_row_bytes) and cross-checked against t->nbytes (g6_chk_mat);
 *      a mismatch refuses to open instead of computing garbage.
 *   2. orn_matvec_q4k/q6k RETURN int (0 launched / -1 not launched, y untouched).
 *      Every call goes through g6_gemv(), which fails loudly.
 *   3. moe.cu's expert_cap_bytes trap is structural here: each of gate/up/down
 *      gets its OWN slab size computed from its own type, and the per-card
 *      buffer is exactly 128 slabs of that tensor -- there is no shared cap.
 */

#include <stdarg.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#include <cuda_runtime.h>

#include "ornith.h"
#include "common.cuh"          /* G1 API + block layouts                     */
#include "attn.cuh"            /* G2 API + kvcache                           */
#include "deltanet.cuh"        /* G3 API                                     */
#include "model_gpu2.cuh"      /* G6 API                                     */
#include "moe_fused.cuh"       /* G8: batched multi-expert MoE GEMVs         */
#include "attn_prof.cuh"       /* G15: sub-segment timeline inside TA_ATTN   */
/* G71: the two TUs this unit wires in.  gemm_q4k.cu is the tile GEMM with the
 * token-gathered, expert-batched entry points (grid.z = all 128 local
 * experts); moe_batch.cu is the counting sort that feeds it.  Neither has any
 * state, so linking them changes nothing until g6_moe_batch() calls them. */
#include "gemm_q4k.cuh"
#include "moe_batch.cuh"
/* G64: YaRN context extrapolation, implemented in rope.cu.  By default
 * (ORNITH_ROPE_YARN unset/0) orn_rope_yarn_init returns 0, this file takes the
 * pre-G64 inv_freq loop and the table kernel's mscale is 1.0f. */
extern "C" int   orn_rope_yarn_init(int n_rot, double freq_base);
extern "C" void  orn_rope_yarn_inv_freq(float *out, int nhalf, double freq_base);
extern "C" void  orn_rope_yarn_report(char *buf, int n);

/* moe.cu exports these two and has no header of its own (copied verbatim, like
 * G5 does -- if the signature moves, this copy must move with it). */
extern "C" void orn_moe_route(const float *x, const float *gate_inp, int ne,
                              int n_embd, int k, float *logits, int32_t *idx,
                              float *wsel);
/* G14: the router's two halves, so the time account can window them apart.
 * orn_moe_route() above is still the composite and is what everything else
 * calls. */
extern "C" void orn_moe_route_mv(const float *x, const float *gate_inp, int ne,
                                 int n_embd, float *logits);
extern "C" void orn_moe_route_topk(const float *logits, int ne, int k,
                                   int32_t *idx, float *wsel);
/* G48: M1+M2 in ONE launch (ORNITH_ROUTE_FUSE=1 one block / =2 last-block).  It
 * returns 0 when the shape or an env flag says the two-launch path must be
 * used, so the call site below is an if/else and never a silent fallback. */
extern "C" int  orn_moe_route_fused(const float *x, const float *gate_inp, int ne,
                                    int n_embd, int k, float *logits,
                                    int32_t *idx, float *wsel);
extern "C" int  orn_route_fuse_mode(void);
/* G14: 1 unless ORNITH_SMALLGEMV=0 (matvec.cu).  Printed once so a log says
 * which GEMV shape the run used. */
extern "C" int  orn_smallgemv_on(void);
extern "C" int  orn_cuda_guard_p100(void);

/* --------------------------------------------------------------- utilities */

/* Room for one device name = sizeof(cudaDeviceProp::name).  A `%s` into a
 * smaller buffer is what -Wformat-truncation flags, and a truncated device name
 * is a worthless diagnostic (the guard's whole job is to prove WHICH card). */
#define G6_NAME_LEN 256

static double g6_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static size_t g6_align16(size_t n) { return (n + 15u) & ~(size_t)15u; }

/* Bytes of one 256-weight block of the given ggml type.  Everything this driver
 * packs is a multiple of 256 columns wide, so block math is exact for every
 * tensor we touch (Q4_K/Q6_K/F32/F16 all have 256-weight blocks). */
static size_t g6_blk_bytes(int type)
{
    switch (type) {
        case 12: return 144u;    /* Q4_K */
        case 14: return 210u;    /* Q6_K */
        case 1:  return 512u;    /* F16  = 256 * 2 */
        case 0:  return 1024u;   /* F32  = 256 * 4 */
        default: return 0;
    }
}

/* Row stride of a quantized matrix `ncols` weights wide, computed from the type
 * and the width ALONE (truncating division, identical to moe.cu).  Never taken
 * from a sibling tensor: ffn_down_exps is Q4_K on 20 layers and Q6_K on 21. */
static size_t g6_row_bytes(int type, int64_t ncols)
{
    const size_t bs = g6_blk_bytes(type);
    if (!bs || ncols <= 0) return 0;
    return (size_t)(ncols / QK_K) * bs;
}

/* --------------------------------------------------------- layer type table
 * 01-compute-graph.md s1, identical to G5: full attention on 3,7,...,39. */
static int g6_is_full_attn(int il)
{
    switch (il) {
        case  3: case  7: case 11: case 15: case 19:
        case 23: case 27: case 31: case 35: case 39:
            return 1;
        default:
            return 0;
    }
}

/* G37: the KV cache (kvcache.cu) compacts its slots to the full-attention
 * layers only and must ASK which layers those are.  One exported accessor
 * over the table above, so that table stays the single copy of the layer
 * types -- kvcache.cu references it weakly and never re-derives the rule. */
extern "C" int orn_g6_is_full_attn(int il) { return g6_is_full_attn(il); }

/* ------------------------------------------------------------- plan slots --
 * One slot per tensor the two-card driver needs, per layer, per card. */
enum {
    T_ANORM, T_PNORM,                       /* F32 [n_embd], replicated        */
    T_GINP, T_GINP_SH,                      /* router, replicated (F32)        */
    T_GE, T_UE, T_DE,                       /* 128 compacted experts per card  */
    T_GSH, T_USH, T_DSH,                    /* shared expert, TP2              */
    T_WQ, T_WK, T_WV, T_WO, T_QN, T_KN,     /* full attention, TP2             */
    T_QKV, T_GZ, T_BETA, T_ALPHA, T_OUT,    /* delta-net projections, TP2      */
    T_CONV, T_SSM_A, T_DT_BIAS, T_SSM_NORM, /* delta-net vectors               */
    T_NT
};

static const char *const g6_slot_name[T_NT] = {
    "attn_norm", "post_attention_norm",
    "ffn_gate_inp", "ffn_gate_inp_shexp",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
    "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out",
    "ssm_conv1d", "ssm_a", "ssm_dt_bias", "ssm_norm"
};

typedef struct {
    size_t off;    /* byte offset inside the card arena                        */
    size_t bytes;  /* bytes reserved on the card                               */
    size_t slab;   /* bytes of ONE expert slab (0 when not an expert tensor)    */
    int    type;   /* ggml type of the LOCAL (already split) copy              */
    int    rows;   /* rows of the local copy (per expert when slab != 0)       */
    int    ncols;  /* input width of the local copy                            */
} g6_slot;

/* ----------------------------------------------------------------- packer --
 * A two-pass arena filler: dry == 1 only computes offsets, dry == 0 also does
 * the cudaMemcpy.  Every pack names a (row range, column-block range) window of
 * the SOURCE tensor; the destination is the append point of the local copy, so
 * the local layout is the concatenation of the windows in call order.  That is
 * the whole TP2 repacking mechanism. */
typedef struct {
    char  *base;   /* card arena: a DEVICE pointer, or a host mirror (see host) */
    size_t off;    /* running append offset       */
    int    dry;    /* 1 = offsets only, no copy                                 */
    int    host;   /* 1 = `base` is HOST memory (dress-rehearsal mirror) -> the
                    *     writes are plain memcpy; 0 = `base` is a DEVICE
                    *     pointer -> EVERY write must be a cudaMemcpy.
                    *     Read the note below before adding a write site. */
    long   n_pack; /* windows copied     -- diagnostics only, never dereferenced */
    long   n_rows; /* source rows copied -- diagnostics only                    */
} g6_cur;

/* TWO CRASHES, ONE RULE (2026-11-27).
 *
 * (a) g6_cur is a STACK struct: it must always come from g6_cur_make(), never be
 *     filled field by field, or a newly added member silently starts out as
 *     garbage -- that is what segfaulted the plan pass (a stale
 *     `g6_audit_s *cur` was dereferenced on the first window of L00).
 *
 * (b) A P100's cudaMalloc'ed memory CANNOT be written from the host on x86 (no
 *     BAR1 window), so `memcpy(arena + off, src, n)` is an instant SIGSEGV
 *     inside libc's memcpy -- the core dump shows dest in the 0x7f5... range and
 *     src inside the GGUF mmap, n = 16 B.  Two sites did exactly that: the
 *     ssm_conv1d channel gather (4 floats = 16 B per channel, THE crash the
 *     window hit) and the ssm_a/ssm_dt_bias gather (float stores, same class,
 *     would have hit second).  Rule: **every** byte that enters `base` goes
 *     through g6_put(), which picks memcpy vs cudaMemcpy from `host`.  Nothing
 *     else may dereference `base`. */
static g6_cur g6_cur_make(char *base, int dry, int host)
{
    g6_cur c;
    c.base = base; c.off = 0; c.dry = dry; c.host = host;
    c.n_pack = 0; c.n_rows = 0;
    return c;
}

static size_t g6_resv(g6_cur *c, size_t nbytes)
{
    const size_t off = g6_align16(c->off);
    c->off = off + g6_align16(nbytes);
    return off;
}

/* The ONLY way bytes enter the arena. */
static void g6_put(g6_cur *c, size_t dst, const void *src, size_t n)
{
    if (!c->base || !src || n == 0) return;
    if (c->host) {
        memcpy(c->base + dst, src, n);
        return;
    }
    cudaMemcpy(c->base + dst, src, n, cudaMemcpyHostToDevice);
}

/* --------------------------------------------------------- G52: fast path --
 * WHY THIS EXISTS.  G51 measured the residency copy at 242 s for 9.56 GiB per
 * card, i.e. 87 MB/s against the ~2.7 GB/s a P100 sustains on one big H2D.  The
 * limiter is not bandwidth, it is the NUMBER of transfers: the reference loop
 * below issues ONE blocking cudaMemcpy per ROW -- 32,432,584 of them, 99% of
 * them 288..1152 B, 7.47 us apiece of which ~90% is driver latency.  llama.cpp
 * moves the same 9.5 GiB in ~4 s because it issues 753 copies averaging 28.8 MB.
 *
 * g6_pack_at() is a pure BYTE MOVER: it never rewrites a byte, it only puts a
 * window of the source at another address (that IS the TP2/EP2 repack).  So when
 * the window is a full-width run of rows with no column skip, the row loop is a
 * single contiguous copy:
 *
 *   skip == 0 && chunk == rb_full  =>  dst + r*chunk   <- src + (r0+r)*rb_full
 *                                      with chunk == rb_full, so the
 *                                      destinations are adjacent:
 *                                      dst[0 .. nrows*chunk) <- src[r0*rb_full ..)
 *
 * The condition is tested on rb_full and chunk -- the two byte counts the loop
 * itself uses -- because "ntake == ncols_full" only implies it after the same
 * /QK_K block rounding.  Windows that DO carry a column block (attn_output,
 * ffn_down_shexp, and ssm_out in g6_pack_cols) keep the reference path: this
 * change is not allowed to trade correctness for speed.
 *
 * ORNITH_PACK_VERIFY=1 runs BOTH paths into the arena, reads the window back off
 * the card after each one and memcmp()s the two, so the claim above is MEASURED
 * on every window of every layer of both cards instead of argued.  Default off;
 * it costs one extra row-loop plus two D2H per window. */
typedef struct {
    long long win;         /* g6_pack_at() windows in the residency pass       */
    long long fast_win;    /* ... of which took the one-shot path              */
    long long bytes;       /* bytes moved by g6_pack_at(), both paths          */
    long long fast_bytes;  /* ... of which through the one-shot path           */
    long long cmp_win;     /* verify: windows actually memcmp'd                */
    long long cmp_bytes;   /* verify: bytes actually memcmp'd                  */
    long long bad_win;     /* verify: windows with >= 1 differing byte         */
    long long bad_bytes;   /* verify: differing bytes                          */
    long long unverified;  /* verify: windows it could not compare             */
} g6_pack_stats;

static g6_pack_stats g6_pst;          /* zero-init, one instance per process   */
static char  *g6_pv_buf[2];           /* [0] one-shot bytes, [1] row-loop bytes */
static size_t g6_pv_cap[2];

static int g6_pack_verify_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("ORNITH_PACK_VERIFY");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

/* A window-sized HOST buffer; NULL when it cannot be had (reported, not fatal). */
static char *g6_pv_get(int which, size_t nbytes)
{
    if (nbytes == 0) return NULL;
    if (g6_pv_cap[which] < nbytes) {
        char *p = (char *)realloc(g6_pv_buf[which], nbytes);
        if (!p) {
            free(g6_pv_buf[which]);
            g6_pv_buf[which] = NULL; g6_pv_cap[which] = 0;
            return NULL;
        }
        g6_pv_buf[which] = p; g6_pv_cap[which] = nbytes;
    }
    return g6_pv_buf[which];
}

/* Read one window back off the card (or straight out of the host mirror). */
static int g6_pv_read(g6_cur *c, size_t dst, char *buf, size_t nbytes)
{
    if (!c->base) return -1;
    if (c->host) { memcpy(buf, c->base + dst, nbytes); return 0; }
    return (cudaMemcpy(buf, c->base + dst, nbytes, cudaMemcpyDeviceToHost)
            == cudaSuccess) ? 0 : -1;
}

static void g6_pack_stats_report(void)
{
    if (!g6_pack_verify_on()) return;
    const int pass = (g6_pst.bad_win == 0 && g6_pst.unverified == 0 &&
                      g6_pst.cmp_win > 0);
    fprintf(stderr,
            "G52_PACK|windows=%lld|one_shot=%lld|slow_windows=%lld|bytes=%lld"
            "|one_shot_pct=%.2f|slow_bytes=%lld\n",
            g6_pst.win, g6_pst.fast_win, g6_pst.win - g6_pst.fast_win,
            g6_pst.bytes,
            g6_pst.bytes > 0 ? 100.0 * (double)g6_pst.fast_bytes / (double)g6_pst.bytes
                             : 0.0,
            g6_pst.bytes - g6_pst.fast_bytes);
    fprintf(stderr,
            "G52_PACK_VERIFY|memcmp_windows=%lld|memcmp_bytes=%lld|mismatch_windows=%lld"
            "|mismatch_bytes=%lld|unverified_windows=%lld|status=%s\n",
            g6_pst.cmp_win, g6_pst.cmp_bytes, g6_pst.bad_win, g6_pst.bad_bytes,
            g6_pst.unverified, pass ? "PASS" : "FAIL");
    if (!pass)
        fprintf(stderr, "G52_PACK_VERIFY|note=byte equivalence NOT established; "
                        "the one-shot path must not be enabled\n");
    fflush(stderr);
}

/* Copy whole rows [r0, r0+nrows) and column blocks [c0/256, +(ntake/256)) of a
 * matrix into the arena at dst.  Any window is legal as long as c0 and ntake are
 * multiples of 256, which block-quantized layouts make free: 1024 columns of a
 * 4096-wide row is 4 blocks, 128 columns of a 4096-wide Q4_K row would NOT be
 * (which is why the delta-net v heads are taken in 8-head groups). */
static void g6_pack_at(g6_cur *c, size_t dst, const void *src, int type,
                       int64_t ncols_full, int64_t r0, int64_t nrows,
                       int64_t c0, int64_t ntake)
{
    const size_t bs      = g6_blk_bytes(type);
    const size_t rb_full = (size_t)(ncols_full / QK_K) * bs;
    const size_t chunk   = (size_t)(ntake / QK_K) * bs;
    const size_t skip    = (size_t)(c0 / QK_K) * bs;
    c->n_pack++;
    c->n_rows += nrows;
    if (c->dry) return;

    /* G52: is this window one contiguous run?  (see the block comment above) */
    const int one_shot = (skip == 0 && chunk == rb_full && nrows > 0);
    g6_pst.win++;
    if (!one_shot) {
        if (nrows > 0) g6_pst.bytes += (long long)((size_t)nrows * chunk);
        for (int64_t r = 0; r < nrows; r++) {
            const char *s = (const char *)src + (size_t)(r0 + r) * rb_full + skip;
            g6_put(c, dst + (size_t)r * chunk, s, chunk);
        }
        return;
    }

    const size_t nbytes = (size_t)nrows * chunk;
    g6_pst.fast_win++;
    g6_pst.fast_bytes += (long long)nbytes;
    g6_pst.bytes      += (long long)nbytes;

    if (!g6_pack_verify_on()) {
        g6_put(c, dst, (const char *)src + (size_t)r0 * rb_full, nbytes);
        return;
    }

    /* VERIFY: the row loop writes the window, it is read back, the one-shot path
     * overwrites it, it is read back again, and the two must agree byte for
     * byte.  The arena ends up holding the one-shot bytes exactly as a normal
     * run would leave it. */
    {
        char *got = g6_pv_get(0, nbytes);
        char *ref = g6_pv_get(1, nbytes);
        if (!got || !ref || !c->base) {
            g6_pst.unverified++;
            g6_put(c, dst, (const char *)src + (size_t)r0 * rb_full, nbytes);
            return;
        }
        for (int64_t r = 0; r < nrows; r++) {
            const char *s = (const char *)src + (size_t)(r0 + r) * rb_full;
            g6_put(c, dst + (size_t)r * chunk, s, chunk);
        }
        if (g6_pv_read(c, dst, ref, nbytes) != 0) {
            g6_pst.unverified++;
            g6_put(c, dst, (const char *)src + (size_t)r0 * rb_full, nbytes);
            return;
        }
        g6_put(c, dst, (const char *)src + (size_t)r0 * rb_full, nbytes);
        if (g6_pv_read(c, dst, got, nbytes) != 0) { g6_pst.unverified++; return; }

        g6_pst.cmp_win++;
        g6_pst.cmp_bytes += (long long)nbytes;
        {
            size_t bad = 0, first = (size_t)-1;
            for (size_t i = 0; i < nbytes; i++)
                if (got[i] != ref[i]) { bad++; if (first == (size_t)-1) first = i; }
            if (bad) {
                g6_pst.bad_win++;
                g6_pst.bad_bytes += (long long)bad;
                fprintf(stderr,
                        "G52_PACK_DIFF|dst=%zu|nbytes=%zu|type=%d|r0=%lld|nrows=%lld"
                        "|rb_full=%zu|chunk=%zu|bad_bytes=%zu|first=%zu\n",
                        dst, nbytes, type, (long long)r0, (long long)nrows,
                        rb_full, chunk, bad, first);
            }
        }
    }
}

static size_t g6_pack(g6_cur *c, const void *src, int type, int64_t ncols_full,
                      int64_t r0, int64_t nrows, int64_t c0, int64_t ntake)
{
    const size_t bs = g6_blk_bytes(type);
    const size_t dst = g6_resv(c, (size_t)nrows * (size_t)(ntake / QK_K) * bs);
    g6_pack_at(c, dst, src, type, ncols_full, r0, nrows, c0, ntake);
    return dst;
}

/* Several tensors are assembled from TWO OR MORE windows into ONE slot.  There
 * are two shapes and they are NOT interchangeable:
 *
 *   g6_pack_rows : the slot is a stack of whole rows (delta-net qkv =
 *                  q|k|v-run-a|v-run-b, z = two v-head runs, beta/alpha).
 *                  Each window appends nrows complete local rows, so the cursor
 *                  advances by nrows*chunk.
 *   g6_pack_cols : the slot is a whole matrix whose COLUMNS come from two runs
 *                  (ssm_out = 4096 columns split as 1024+1024 per card).  The
 *                  runs interleave INSIDE every row, so the destination stride
 *                  is the local row size and the cursor advances by one run's
 *                  width only.
 *
 * Getting this wrong is invisible to the byte accounting (both shapes reserve
 * exactly the same number of bytes) and simply produces a garbled matrix -- the
 * bug that shipped in the first version of this file: ssm_out's two runs were
 * appended instead of interleaved, i.e. every row got the wrong columns.  That
 * is what --pack's source spot check now pins down. */
static void g6_pack_rows(g6_cur *c, size_t slot, size_t *cursor, const void *src,
                         int type, int64_t ncols_full, int64_t r0, int64_t nrows,
                         int64_t c0, int64_t ntake)
{
    const size_t bs    = g6_blk_bytes(type);
    const size_t chunk = (size_t)(ntake / QK_K) * bs;
    g6_pack_at(c, slot + *cursor, src, type, ncols_full, r0, nrows, c0, ntake);
    *cursor += (size_t)nrows * chunk;
}

static void g6_pack_cols(g6_cur *c, size_t slot, size_t *col_off, size_t stride,
                         const void *src, int type, int64_t ncols_full, int64_t r0,
                         int64_t nrows, int64_t c0, int64_t ntake)
{
    const size_t bs      = g6_blk_bytes(type);
    const size_t rb_full = (size_t)(ncols_full / QK_K) * bs;
    const size_t chunk   = (size_t)(ntake / QK_K) * bs;
    const size_t skip    = (size_t)(c0 / QK_K) * bs;
    c->n_pack++;
    c->n_rows += nrows;
    if (!c->dry) {
        for (int64_t r = 0; r < nrows; r++)
            g6_put(c, slot + *col_off + (size_t)r * stride,
                   (const char *)src + (size_t)(r0 + r) * rb_full + skip, chunk);
    }
    *col_off += chunk;
}

/* Whole-tensor copy (norms, router, biases: everything with ncols < 256). */
static size_t g6_pack_raw(g6_cur *c, const void *src, size_t nbytes)
{
    const size_t dst = g6_resv(c, nbytes);
    g6_put(c, dst, src, nbytes);
    return dst;
}

/* ------------------------------------------------------- geometry auditing
 * The check that makes trap 1 (per-layer down type) and any silent ne[]/type
 * mismatch impossible: the byte count implied by (type, ne[0], ne[1], ne[2])
 * must equal the tensor's own nbytes, otherwise the loader refuses to open. */
static int g6_chk_mat(const ornith_tensor *t, int64_t ncols, int64_t rows,
                      int64_t nex, const char *what, int il)
{
    if (!t) {
        fprintf(stderr, "G6_ERR|code=-3|missing=%s|L=%02d|reason=null\n", what, il);
        return -1;
    }
    if (!t->data || t->nbytes <= 0) {
        fprintf(stderr, "G6_ERR|code=-3|missing=%s|L=%02d|reason=no-data nbytes=%lld\n",
                what, il, (long long)t->nbytes);
        return -1;
    }
    const size_t rb = g6_row_bytes((int)t->type, ncols);
    const long long want = (long long)rows * (nex > 0 ? nex : 1) * (long long)rb;
    if (rb == 0 || t->ne[0] != ncols || t->ne[1] != rows ||
        (nex > 0 && t->ne[2] != nex) || (long long)t->nbytes != want) {
        fprintf(stderr,
                "G6_ERR|code=-3|geometry=%s|L=%02d|type=%d|ne=[%lld,%lld,%lld]"
                "|nbytes=%lld|want=%lld|row_bytes=%zu\n",
                what, il, (int)t->type, (long long)t->ne[0], (long long)t->ne[1],
                (long long)t->ne[2], (long long)t->nbytes, want, rb);
        return -1;
    }
    return 0;
}

static int g6_chk_vec(const ornith_tensor *t, int64_t n, const char *what, int il)
{
    if (!t) {
        fprintf(stderr, "G6_ERR|code=-3|missing=%s|L=%02d|reason=null\n", what, il);
        return -1;
    }
    if (!t->data || t->nbytes <= 0) {
        fprintf(stderr, "G6_ERR|code=-3|missing=%s|L=%02d|reason=no-data nbytes=%lld\n",
                what, il, (long long)t->nbytes);
        return -1;
    }
    const size_t esz = ((int)t->type == 0) ? 4u : (((int)t->type == 1) ? 2u : 0u);
    if (esz == 0 || (long long)t->nbytes != (long long)n * (long long)esz) {
        fprintf(stderr, "G6_ERR|code=-3|geometry=%s|L=%02d|type=%d|nbytes=%lld"
                        "|want=%lld\n", what, il, (int)t->type,
                (long long)t->nbytes, (long long)n * (long long)esz);
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------- the model */

#define G6_MAX_TOPK 32

/* G8 --moe-profile buckets.  The point of the split is that "moe = 15 ms" is
 * NOT a measurement of MoE arithmetic: the per-layer routing readback is a
 * blocking cudaMemcpy, so whatever the two cards still had queued is charged to
 * the MoE window as well (the same misattribution that made `sync` look like
 * 15.9 ms until G7 moved the exchange onto the device).  Device time per bucket
 * comes from cudaEvent pairs recorded on the same stream as the launches; host
 * time is the issue cost of the same bucket, so launch overhead is the
 * difference and the readback stall is its own row. */
enum {
    G8B_MISC = 0,   /* memset of the partial sum                               */
    G8B_ROUTE,      /* router GEMV (256 logits) + top-8 selection, card 0      */
    G8B_RB,         /* routing readback: blocking D2H, HOST time only          */
    G8B_GU,         /* experts: gate + up (+ SwiGLU)                           */
    G8B_DOWN,       /* experts: down projection                                */
    G8B_WACC,       /* experts: weighted accumulate (0 launches when fused)     */
    G8B_DISPATCH,   /* G8b: top-8 -> this card's slab list (1 thread, device)  */
    G8B_SHEXP,      /* shared expert: sigmoid gate, gate/up, swiglu, down, wacc */
    G8B_REDUCE,     /* cross-card reduction that merges the MoE partials       */
    G8B_N
};

/* G11 --time-account segments.  EVERY launch of a token happens inside exactly
 * one of these windows (g6_embed, g6_dense, g6_reduce, g8_prof-less orn_add,
 * g6_postnorm_both, orn_moe_route + the legacy readback, g6_moe's memset /
 * dispatch / per-expert gate+up / swiglu / down / wacc / shared expert,
 * output_norm, the LM head GEMV, the logits D2H).  There is no "other" row: a
 * launch that falls outside a window would show up as gpu_idle, which is the
 * bug this measurement exists to expose, not to hide. */
enum {
    TA_EMB = 0,     /* token embedding row H2D + dequant                       */
    TA_NORM_PRE,    /* attn_norm -- only when dumping; see ta_flush note      */
    TA_ATTN,        /* frozen attn.cu / deltanet.cu sub-layer                  */
    TA_NORM_POST,   /* post_attention_norm                                    */
    TA_ROUTE,       /* router GEMV + top-k (+ legacy blocking readback)       */
    TA_ROUTE_MV,    /* G14: router F32 GEMV (256 x 2048) on its own          */
    TA_ROUTE_TOPK,  /* G14: route_topk_kernel (ONE warp) on its own           */
    TA_ZERO,        /* cudaMemsetAsync of this card's MoE partial             */
    TA_DISP,        /* G8b device-side expert dispatch (fused+devroute only)  */
    TA_GU,          /* experts: gate GEMV + up GEMV                          */
    TA_ACT,         /* experts: SwiGLU launch                                */
    TA_DOWN,        /* experts: down GEMV                                    */
    TA_WACC,        /* experts: weighted accumulate kernel                    */
    TA_SHEXP,       /* shared expert: sigmoid gate, gate/up, swiglu, down, wacc */
    TA_SH_GATE,     /* G14: shared-expert gate GEMV (256 x 2048) on its own   */
    TA_SH_UP,       /* G14: shared-expert up GEMV (256 x 2048) on its own     */
    TA_SH_DN,       /* G14: shared-expert down GEMV (2048 x 256) on its own   */
    TA_REDUCE,      /* the 2 (NOT 4) cross-card reductions per layer          */
    TA_RESID,       /* the 2 residual adds per layer (was billed to reduce)   */
    TA_FNORM,       /* output_norm                                           */
    TA_LMHEAD,      /* 248320x2048 Q6_K LM head GEMV, half vocab per card     */
    TA_SAMPLE,      /* logits D2H (the host argmax runs in the CLI, see ta_flush) */
    /* ---- G25: the six launches of the `leg_ind` MoE expert block ----------
     * WHY THIS EXISTS.  G23's gap table had ONE row of 10.834 ms/token -- 55%
     * of the whole token -- named `moe_zero -> moe_shexp`.  That was not idle
     * time and not a hole: it was the entire legacy `_ind` expert block
     * (dispatch, gate, up, swiglu, down, wacc), which had never opened a ta
     * window.  So `busy` did not contain it and `idle = span - busy` booked
     * real device work as idle.  These six segments are that block, one per
     * launch, and they are the ONLY change: no arithmetic, no grid size, no
     * default value is touched (every window is behind `if (g->ta_on)`, and
     * ta_on is 0 unless --time-account / ORNITH_TIME_ACCOUNT is given).
     *
     * `moe_x_zero` IS DELIBERATELY NOT ONE OF THEM.  The partial-sum memset
     * already has a name (`moe_zero` = TA_ZERO) in code that both branches
     * share, and it is already inside `busy`.  A second window over the same
     * interval would double-book it and break `sum(segments) == busy`, which is
     * the identity the whole account rests on.  What G25 adds is the six
     * windows that were MISSING. */
    TA_X_DISPATCH, /* _ind: expert dispatch -> device slab table (1-thread k) */
    TA_X_GATE,     /* _ind: gate GEMV, nslab slabs  (512 x 2048 Q4_K)        */
    TA_X_UP,       /* _ind: up   GEMV, nslab slabs  (512 x 2048 Q4_K)        */
    TA_X_ACT,      /* _ind: orn_swiglu over the worst-case slab buffer      */
    TA_X_DOWN,     /* _ind: down GEMV, nslab slabs  (2048 x 512)            */
    TA_X_WACC,     /* _ind: weighted accumulate over the slabs              */
    /* ---- G31-A: the token-boundary two-card alignment, made explicit -----
     * This is NOT a new launch and NOT a new wait: it is the per-token
     * rendezvous that used to exist only as a side effect of two blocking
     * copies (see g6_token_align).  It gets a segment of its own so the cost
     * of the explicit form can be read off the account instead of argued
     * about -- step A's whole gate is "this row must stay ~0". */
    TA_ALIGN,      /* G31-A: drain both cards = the token-boundary alignment */
    TA_NSEG
};

typedef struct {
    int     id;                            /* CUDA device index                */
    char    name[G6_NAME_LEN];
    void   *arena;                         /* every resident weight            */
    size_t  arena_bytes;
    g6_slot sl[ORNITH_MAX_LAYERS][T_NT];

    void   *d_lmhead;                      /* Q6_K, half the vocabulary        */
    float  *d_lmout;                       /* [nv/2]                           */
    void   *d_emb_row;                     /* one quantized token_embd row     */
    void   *h_emb_pin;                   /* G29: pinned host copy of one row */
    size_t  h_emb_pin_cap;               /* bytes, 0 = pinned path disabled  */
    float  *d_outnorm;                     /* [n_embd] F32, replicated         */

    float  *x;        /* residual stream, REPLICATED (identical after reduce)   */
    float  *hn;       /* attn_norm output (unused: sub-layers norm themselves)  */
    float  *att;      /* TP2 sublayer partial sum -> reduce -> residual add     */
    float  *pn;       /* post_attention_norm output = MoE input                 */
    float  *part;     /* MoE partial sum (experts + shared expert)              */
    float  *fn;       /* output_norm output                                     */

    float  *ma, *mb;  /* MoE scratch a/b: max(n_embd, n_ff, ...) floats         */
    float  *mc;       /* MoE scratch c: n_embd floats                           */
    float  *msg;      /* shared-expert sigmoid scalar                           */
    int32_t *midx;    /* top-k ids (received from card 0)                       */
    float  *mwsel;    /* top-k weights (received from card 0)                   */
    float  *mlogits;  /* router logits scratch                                  */
    /* G8b: this card's selected experts, derived ON THE DEVICE from idx/wsel.
     * d_lo[s] = slab index in the arena (e>>1), d_w[s] = its top-k weight,
     * d_cnt[0] = how many (4 for EP2 top-8).  Filled by orn_moe_dispatch, so
     * addressing a slab needs no host round trip. */
    int     *d_lo;
    float   *d_w;
    int     *d_cnt;
    float   *dslot;    /* G13: down output per slot, MFL_MAX_SLAB * n_embd  */
    float   *p2;       /* G13 A/B: the _ind path's result                   */

    void               *kv;   /* this card's KV heads (n_head_kv = 1)            */
    struct orn_attn_ws *ws;   /* n_head = 8, n_head_kv = 1                       */

    float     *dn_state;      /* [n_dn][16][128][128] fp32                       */
    float     *dn_conv;       /* [n_dn][3][4096]     fp32                        */
    float     *dn_scratch;
    orn_dn_cfg dn_cfg;
    int        dn_slot[ORNITH_MAX_LAYERS];

    size_t  vram;
} g6_card;

struct orn_gpu2_model {
    const ornith_model *m;
    ornith_hparams     hp;
    orn_gpu2_opt       opt;
    g6_card            d[2];

    int      n_head_c;    /* 8   per-card q heads                          */
    int      n_kv_c;      /* 1   per-card kv head                          */
    int      hd;          /* 256                                           */
    int      nk_c;        /* 8   per-card delta-net k heads                */
    int      nv_c;        /* 16  per-card delta-net v heads                */
    int      ssm_hd;      /* 128                                           */
    int      nex_c;       /* 128 experts per card                          */
    int      nv_half;     /* n_vocab / 2                                   */

    float    inv_freq[64];
    float   *pin0, *pin1, *pinS;   /* pinned staging: 2048 floats each         */
    int32_t *pin_idx;
    float   *pin_wsel;

    /* G31-B: the asynchronous logits D2H.  `h_logits_pin` is the pinned landing
     * pad the two copies DMA into (2 x nv_half floats = one float per vocabulary
     * entry); `sample_ev[c]` is the completion event of card c's copy.  The pad
     * is allocated ONLY when the async path is on, so the default-off branch
     * leaves no extra allocation behind (G30's rule).  Ordering is NOT left to
     * the events: the per-token alignment (g6_token_align, G31-A) is the thing
     * that makes the copies safe to read, and the events exist so that this can
     * be CHECKED instead of assumed before the host touches the pad. */
    float   *h_logits_pin;
    cudaEvent_t sample_ev[2];
    int      sample_async;
    int      sample_ev_n;

    /* G7: device-side cross-card reduction (docs/design/03 s3.4).  `mapbuf` is
     * ONE cudaHostAlloc(Mapped) block: 2 x n_embd floats.  Card c publishes its
     * partial into slice c and spins on the peer's flag, so the host never
     * blocks -- no cudaMemcpy, no cudaDeviceSynchronize, no cudaSetDevice flip
     * per reduction.  `mapdev[c]` is the device-side view on card c. */
    int      rmode;                /* 1 = host bounce (G6 path), 2 = zero-copy  */
    int      rseq;                 /* monotonic reduction sequence number       */
    int      rtrace;               /* 1 = print one line per reduction          */

    /* G31-A: the explicit per-token two-card alignment (g6_token_align).  On
     * by default; ORNITH_TOKEN_ALIGN=0 turns it off for an A/B window ONLY --
     * with the blocking logits D2H still in place the two copies of that copy
     * (one per card) drain the same pipelines, so 0 is bit-safe today and is
     * NOT safe once step B makes the D2H asynchronous. */
    int      align_on;
    long     n_align;              /* alignments performed this run             */

    /* G31-C: PURE-HOST tail timing.  Every number below comes from
     * clock_gettime(CLOCK_MONOTONIC); no CUDA call is added, no kernel is
     * changed, and nothing is even read unless ORNITH_HOST_TAIL=1.  The point
     * is to split the ~6.3 ms that `sample`/`token_align` spends with the GPUs
     * idle into "which host call is inside that window", because the CUDA
     * event timeline cannot see host-only work at all. */
    int      ht_on;
    /* ---- G31-D: bounded host spin on a mapped completion flag -------------
     * WHY.  G31-C measured the whole per-token tail: `cudaDeviceSynchronize()`
     * on card 0 = 6.1-6.4 ms while the device is idle (`dev span 0.012 ms`) and
     * an immediate `cudaEventQuery()` says the copy has already retired.  The
     * internal control is the second D2H in the same token: SAME 496 KB, and it
     * costs 0.214 ms.  So the 6.2 ms is neither the bytes nor device work --
     * the working hypothesis is that it is the driver's completion-notification
     * latency that the host pays exactly once per token.
     *
     * WHAT THIS DOES ABOUT IT.  Nothing about the data path changes: the copy is
     * still asynchronous into the pinned pad, the host still gathers 993 KB into
     * the caller's buffer and still runs the same argmax.  The ONLY change is
     * how the host waits: a stream-ordered 1-thread kernel publishes a sequence
     * number into cudaHostAlloc(Mapped) memory after the copy retires (same
     * mechanism G7 uses: `__threadfence_system()` then a volatile flag), and the
     * host spins on that flag with a plain volatile load -- no CUDA call at all
     * on the wait path.
     *
     * THE SPIN IS BOUNDED AND ITS FALLBACK IS CORRECT.  This is the condition of
     * the change, not a detail: G28 already showed what an unbounded wait costs.
     * 200 ms, then WARN, then the old `cudaDeviceSynchronize()` -- slower, but
     * the result is the same, and `spin_warn` counts every time it happened so a
     * run can prove the spin itself did the work. */
    int      spin_on;
    int      aseq;                 /* monotonic per-token publish sequence     */
    int     *hseq;                 /* pinned+mapped: [0]=card0, [32]=card1      */
    int     *hseqdev[2];           /* device view on each card                 */
    long     spin_warn;            /* spins that hit the bound and fell back   */
    /* G31-E: wait on card 1 before card 0.  Measurement only -- it exists to
     * answer one question and is never meant to be a shipped default: if the
     * 6.2 ms moves to card 1, it belongs to "whoever is waited on first"; if it
     * stays on card 0, it belongs to card 0. */
    int      align_rev;
    /* G31-F: 4-byte copy-engine ping issued right after the embedding.
     * G31-E measured where the ~6.2 ms lives: reversing the wait order moved it
     * from card 0 to card 1 (spin1_us = 6.1-6.4, spin0_us = 0.0), so it belongs
     * to "whoever is waited on first" -- not to a card, not to the bytes, not to
     * the API (blocking memcpy, cudaDeviceSynchronize and a mapped-memory host
     * spin all pay it), and the device side of that same wait is only 0.170 ms.
     * The remaining explanation is that the first device->host completion of a
     * token costs ~6.2 ms to become host-visible because the copy engine has
     * been idle for the whole ~12 ms of compute and the second one, issued
     * microseconds later, is warm and instant.
     * If that is right, doing a 4-byte D2H EARLY -- while 16 ms of layers are
     * still queued, so its latency hides under real work -- should make the
     * tail wait collapse to the thermal noise of a warm engine. */
    int      ping_on;
    float   *h_ping;               /* pinned, 8 floats                          */

    /* ---- G31-G: the host launch-issue wall, and whether card 0's share of it
     * is BACK-PRESSURE or a genuinely slow issue path. --------------------
     * WHY.  attn's 330 launches cost card 0 4.584 ms of host time (13.9 us each)
     * and card 1 only 0.835 ms (2.5 us each): a 5.5x asymmetry.  960 launches per
     * token at card 0's rate would be ~13.4 ms/token, while 110 tok/s needs
     * 9.1 ms -- so before any more device-side work we have to know whether the
     * host is the wall.  The two possible causes have opposite fixes:
     *   (a) card 0's issue path really is slow  -> fix the call path / cut
     *       launches; the cost is paid even on an empty queue.
     *   (b) card 0's queue is full, so the launch call BLOCKS (back-pressure)
     *       -> the host is not the problem, the device is; do not "fix" the host.
     * `issue_probe` separates them: at the start of a token both devices have
     * just been drained by the previous token's alignment, so the queue is EMPTY;
     * N no-op launches are timed one by one and the FIRST 10 are reported next to
     * the LAST 10.  If the first 10 are already 13 us on card 0 it is (a); if the
     * first 10 are ~2 us and the last 10 are ~13 us it is (b).
     * The no-op kernel never stores (its guard is never true), so it cannot
     * change any result. */
    int      issue_probe;
    double   ht_issue_total;       /* entry -> last launch issued, us           */
    double   ht_spin[2];           /* host spin time per card, us              */
    double   ht_setdev[2];         /* cudaSetDevice, per card, us              */
    double   ht_drain[2];          /* cudaDeviceSynchronize, per card, us      */
    double   ht_issue;             /* the two copy issues, us                  */
    double   ht_query;             /* cudaEventQuery loop, us                  */
    double   ht_gather;            /* pinned pad -> CLI logits, us             */
    float   *mapbuf;               /* pinned + mapped, 2 * n_embd floats        */
    void    *mapdev[2];            /* device view of mapbuf on each card        */
    int     *mapflag;              /* pinned + mapped, [2] publish seq          */
    int     *mapflagdev[2];
    int     *maptmo;               /* pinned + mapped, [2] spin-timeout latch   */
    int     *maptmodev[2];

    /* G0 activation dump (docs/design/07-gpu-plan.md s1).  One row per tag per
     * evaluated token, appended in evaluation order, so row N == position N. */
    char     dump_dir[480];
    int      dump_on;
    int64_t  dump_rows;                    /* tokens already dumped            */
    double   dump_max_err;
    float   *h_scr;                        /* [n_embd]  D2H landing buffer     */
    float   *h_prev, *h_att, *h_moe;       /* residual-identity self-check     */

    int32_t  n_used;
    char     last_err[512];
    orn_gpu2_timing tm;

    /* G8 (--moe-fused / --moe-profile).  mfl_*_r is the rows-per-warp knob of
     * the batched GEMVs: a row's arithmetic does not depend on it, so it is a
     * pure occupancy dial and may be swept without changing gen_ids. */
    int      mfl_gu_r;                 /* fused gate+up, default 2          */
    int      mfl_down_r;               /* fused down,    default 1          */
    /* One event pool PER CARD: a cuda event belongs to the device that was
     * current when it was created, so a single shared pool would be recorded
     * across two devices.  Pool slots are handed out per card, per token. */
    int      prof_on;
    int      pp_cap;
    int      pp_cur[2];
    cudaEvent_t *pp_ev[2];             /* [pp_cap][2] each                   */
    int     *pp_bs[2];                 /* bucket of each slot                */
    double   prof_dev[2][G8B_N];
    double   prof_host[G8B_N];
    long     prof_n[G8B_N];
    int      devroute;                 /* G8b: 1 = select experts on the device */
    int      legacy_ind;               /* G13: legacy math, device-side slots   */
    int      ab_on;                    /* G13: --moe-ab, host vs _ind per layer */
    int      devcheck;                 /* G8b: ORNITH_MOE_DEVROUTE_CHECK=1     */

    /* ---- G11 --time-account: one cudaEvent TIMELINE per card -------------
     * ta_hs/ta_ts/ta_te are HOST and DEVICE timestamps of the same marker.  A
     * marker is one named segment instance; start and end are recorded on that
     * card's stream, so [ts,te] is the interval the card was actually working
     * for it, while te_host-ts_host is how long the host took to issue it.  The
     * difference of the two is the starvation estimate (a segment whose host
     * span EXCEEDS its device span cannot have kept the card busy). */
    int      ta_on;                    /* 0 off, 1 coarse, 2 fine (per expert) */
    int      ta_cap;                   /* markers per card per token           */
    int      ta_n[2];                  /* markers recorded this token, per card */
    int      ta_nmk[2];                /* markers with a resolved end          */
    int      ta_open[2];               /* slot of the marker still open, or -1 */
    int      ta_drop[2];               /* markers lost to ta_cap (must be 0)   */
    cudaEvent_t ta_base[2];
    cudaEvent_t *ta_s[2], *ta_e[2];    /* [ta_cap] start / end, per card       */
    int     *ta_seg[2];                /* [ta_cap] segment id                  */
    double  *ta_hs[2];                 /* [ta_cap] host clock at start         */
    double  *ta_ts[2], *ta_te[2];      /* [ta_cap] resolved device ms from base*/
    double   ta_h0[2], ta_h1[2];       /* host clock at base / at the last end */
    double   ta_pre[2], ta_post[2];    /* host time outside the timeline       */
    double   ta_span[2], ta_busy[2], ta_idle[2];
    double   ta_dev[2][TA_NSEG];       /* [card][seg] merged busy (device ms)  */
    double   ta_host[2][TA_NSEG];      /* [card][seg] host issue (ms)          */
    long     ta_cnt[2][TA_NSEG];       /* [card][seg] markers issued           */

    /* ---- G31-H: SEGMENTED SAMPLING, so the ruler stops being the measured ---
     * G31-G measured the cost of the ruler itself: instrumented 19.0 ms/token
     * against a clean 11.9 ms is 7.1 ms of observation over ~2100 events, i.e.
     * ~3.4 us per cudaEventRecord.  Every段 table this project built was taken
     * through that, so every `dev` in them is an UPPER BOUND and every
     * cross-config comparison is suspect.
     * The fix is not a better instrument, it is FEWER EVENTS PER RUN:
     *   ta_mask   -- only the named segments record events at all
     *   ta_every  -- plus a layer stride, because `moe_x` alone is 240 markers
     *                per card and grouping alone cannot get under 0.5 ms.
     * Filtering is safe without touching ta_flush: markers are stored in issue
     * order, timestamps are resolved as absolute offsets from each card's base
     * event, and the merge is an interval union -- a subsequence keeps all three
     * properties.  A filtered-out begin leaves ta_open at -1 and the matching
     * ta_end already no-ops on that.
     * WHAT MUST BE RELABELLED, and this is the whole point: with a subset,
     * `idle = span - busy` is NOT idle, it is "everything not measured".  It is
     * printed as `unmeasured` and the gap table (which would pair markers across
     * unmeasured segments) is suppressed. */
    unsigned ta_mask;              /* bit s set = segment s records events     */
    int      ta_every;             /* layer stride; 1 = every layer             */
    int      ta_off;               /* start offset inside the stride            */
    int      ta_il;                /* current layer index, set by the layer loop*/
    int      ta_group_on;          /* 1 when a subset is selected (relabel)     */
    double   ta_clean_wall;        /* reference clean wall for the overhead line*/
    double   ta_smp[2][TA_NSEG][128]; /* per-marker samples, for min/med/max     */
    int      ta_smp_n[2][TA_NSEG];
    /* G31-I: cost decomposition of the ruler itself.
     * `ta_nosync` drops the two per-token cudaEventSynchronize calls: at flush
     * time the token has ALREADY drained (G31-G: wall - span = 0.074 ms, and
     * token_align's own host time is the 10 ms catch-up), so the sync is a second
     * unnecessary visit to the driver.  `ta_noresolve` drops the
     * cudaEventElapsedTime loop, which is a HOST-side timestamp resolution and
     * enqueues nothing; comparing the two runs says how much of the ruler's cost
     * is host resolve and how much is the on-stream record.  Timestamps that come
     * back lost are counted in `ta_zero_ts`, never silently zeroed. */
    int      ta_nosync;
    int      ta_noresolve;
    long     ta_zero_ts;
    double   ta_gap[TA_NSEG][TA_NSEG]; /* idle attributed to (prev -> next)    */
    long     ta_gap_n[TA_NSEG][TA_NSEG];/* how many such gaps                   */
    /* accumulated over every token, printed once in orn_gpu2_close */
    long     ta_tok;
    double   taA_wall;
    double   taA_pre[2], taA_post[2], taA_span[2], taA_busy[2], taA_idle[2];
    double   taA_dev[2][TA_NSEG], taA_host[2][TA_NSEG];
    long     taA_cnt[2][TA_NSEG];
    double   taA_gap[TA_NSEG][TA_NSEG];
    long     taA_gap_n[TA_NSEG][TA_NSEG];
    long     taA_launch;
};

void orn_gpu2_opt_init(orn_gpu2_opt *o)
{
    if (!o) return;
    memset(o, 0, sizeof(*o));
    o->n_ctx = 0;
    o->rpw = 8;
    o->kv_f16 = 0;
    o->verbose = 0;
    /* G8: the batched MoE path is OPT-IN until it passes g8-selftest.  A wrong
     * fast path is worse than a slow right one, so nothing here may turn it on
     * by accident: only --moe-fused / ORNITH_MOE_FUSED=1 does. */
    o->moe_fused = 0;
    o->moe_profile = 0;
    o->moe_nslab_log = 0;   /* G10: --moe-nslab-log only; costs a D2H per layer */
    /* G16: the launch inventory is a MEASUREMENT.  Off by default, and when off
     * it costs a single `if` per launch site (no CUDA call at all). */
    o->launch_inventory = 0;
    /* G11: off by default and it MUST stay that way -- the timeline costs
     * ~1.2 k event records per token, i.e. a measurement, not a fast path. */
    o->time_account = 0;
}

static void g6_err(orn_gpu2_model *g, int code, const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    snprintf(g->last_err, sizeof(g->last_err), "[%d] %s", code, buf);
    fprintf(stderr, "G6_ERR|code=%d|%s\n", code, buf);
    fflush(stderr);
}

/* ------------------------------------------------------------------- guard */

/* The chosen device pair, so meminfo() and the CLI can address a card without
 * holding the model.  (G6_NAME_LEN is defined near the top of the file: it is
 * the room a device name gets, 256 = sizeof(cudaDeviceProp::name), so nvcc's
 * -Wformat-truncation has nothing to complain about and a device name is never
 * silently cut in a diagnostic.)
 */
static int g6_pair[2] = { -1, -1 };

static int g6_pick_p100(int ids[2], char names[2][G6_NAME_LEN])
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("DEVGUARD2: REFUSED -- no CUDA device visible (%d).\n", ndev);
        return -1;
    }
    int found = 0;
    for (int i = 0; i < ndev && found < 2; i++) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        if (strstr(p.name, "P100") != 0 && p.major == 6 && p.minor == 0) {
            ids[found] = i;
            snprintf(names[found], G6_NAME_LEN, "%s", p.name);
            found++;
        }
    }
    if (found < 2) {
        printf("DEVGUARD2: REFUSED -- need TWO Tesla P100 (compute 6.0), found %d "
               "among %d device(s):\n", found, ndev);
        for (int i = 0; i < ndev; i++) {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess)
                printf("DEVGUARD2:   dev %d = '%s' (compute %d.%d)\n",
                       i, p.name, p.major, p.minor);
        }
        return -1;
    }
    g6_pair[0] = ids[0];
    g6_pair[1] = ids[1];
    return 0;
}

int orn_gpu2_device_guard(void)
{
    int ids[2];
    char names[2][G6_NAME_LEN];
    if (g6_pick_p100(ids, names) != 0) return -1;
    for (int c = 0; c < 2; c++) {
        size_t fb = 0, tb = 0;
        cudaSetDevice(ids[c]);
        cudaMemGetInfo(&fb, &tb);
        printf("DEVGUARD2|card=%d|device=%d|name=%s|sm=6.0|free=%.1f MiB|"
               "total=%.1f MiB|status=PASS\n",
               c, ids[c], names[c], (double)fb / 1048576.0,
               (double)tb / 1048576.0);
    }
    cudaSetDevice(ids[0]);
    /* Flush immediately: these lines are the only proof that the guard ran, and
     * stdout is fully buffered when redirected.  A later crash must not be able
     * to swallow them (that is exactly how the 2026-11-27 SIGSEGV looked like a
     * guard failure). */
    fflush(stdout);
    return 0;
}

/* ================================================================= loaders ==
 * One function per layer, per card.  Called twice: dry (offset pass) and real.
 * Every window below is a line of the split table in README-g6.md s2. */

static int g6_load_layer(const ornith_model *m, int card, int il, g6_cur *c,
                         g6_slot *sl)
{
    const ornith_hparams *hp = &m->hp;
    const ornith_layer *L = &m->layers[il];
    const int ne = hp->n_embd;              /* 2048, never split (TP2 keeps it) */
    const int nf = hp->n_ff_exp;            /* 512                              */
    const int nfs = hp->n_ff_shexp;         /* 512                              */
    const int nex = hp->n_expert;           /* 256                              */
    const int kd = hp->ssm_k_heads * hp->ssm_head_dim;   /* 2048 (global)       */
    const int vd = hp->ssm_v_heads * hp->ssm_head_dim;   /* 4096 (global)       */
    const int shd = hp->ssm_head_dim;                    /* 128                 */

    /* per-card halves (a TP2 split of the OUTPUT dimension by head / vocab) */
    const int hd  = hp->head_dim;                       /* 256                 */
    const int kd2 = kd / 2;                             /* 1024 per card       */
    const int vd2 = vd / 2;                             /* 2048 per card       */
    const int nex_c = nex / 2;                          /* 128 per card        */

    memset(sl, 0, sizeof(g6_slot) * (size_t)T_NT);

    /* ---- replicated F32 norms and router ------------------------------- */
    if (g6_chk_vec(L->attn_norm, ne, "attn_norm", il) != 0) return -1;
    sl[T_ANORM].off  = g6_pack_raw(c, L->attn_norm->data, (size_t)L->attn_norm->nbytes);
    sl[T_ANORM].type = (int)L->attn_norm->type;
    sl[T_ANORM].ncols = ne; sl[T_ANORM].rows = 1;

    if (g6_chk_vec(L->post_attention_norm, ne, "post_attention_norm", il) != 0) return -1;
    sl[T_PNORM].off  = g6_pack_raw(c, L->post_attention_norm->data,
                                   (size_t)L->post_attention_norm->nbytes);
    sl[T_PNORM].type = (int)L->post_attention_norm->type;
    sl[T_PNORM].ncols = ne; sl[T_PNORM].rows = 1;

    /* The router is REPLICATED on both cards (2 MiB each): both then compute
     * all 256 logits from the same bytes with the same kernel, so the top-8 is
     * identical by construction and no logits ever cross the link.  03-memory-
     * split s3.1 #3 chose replication over a 512 B exchange per layer. */
    if (g6_chk_mat(L->ffn_gate_inp, ne, nex, 0, "ffn_gate_inp", il) != 0) return -1;
    sl[T_GINP].off  = g6_pack(c, L->ffn_gate_inp->data, (int)L->ffn_gate_inp->type,
                              ne, 0, nex, 0, ne);
    sl[T_GINP].type = (int)L->ffn_gate_inp->type;
    sl[T_GINP].rows = nex; sl[T_GINP].ncols = ne;

    if (g6_chk_vec(L->ffn_gate_inp_shexp, ne, "ffn_gate_inp_shexp", il) != 0) return -1;
    sl[T_GINP_SH].off = g6_pack_raw(c, L->ffn_gate_inp_shexp->data,
                                    (size_t)L->ffn_gate_inp_shexp->nbytes);

    /* ---- EP2: 128 WHOLE experts per card, e -> card (e&1), slot (e>>1) --
     * Expert weights are never split by row (03-memory-split s1.2): a whole
     * expert is a contiguous 640 KB block in each of the three tensors, so the
     * gather the MoE does is a plain slab offset and stays inside one card. */
    {
        const ornith_tensor *ex[3] = { L->ffn_gate_exps, L->ffn_up_exps, L->ffn_down_exps };
        const int slot_id[3]  = { T_GE, T_UE, T_DE };
        const int64_t tcols[3] = { ne, ne, nf };        /* ne0 = input width  */
        const int64_t trows[3] = { nf, nf, ne };        /* ne1 = rows/expert  */
        for (int i = 0; i < 3; i++) {
            const ornith_tensor *t = ex[i];
            if (g6_chk_mat(t, tcols[i], trows[i], nex, g6_slot_name[slot_id[i]], il) != 0)
                return -1;
            const size_t rb    = g6_row_bytes((int)t->type, tcols[i]);
            const size_t slab  = (size_t)trows[i] * rb;
            const size_t base  = g6_resv(c, slab * (size_t)nex_c);
            sl[slot_id[i]].off  = base;
            sl[slot_id[i]].bytes = slab * (size_t)nex_c;
            sl[slot_id[i]].slab = slab;
            sl[slot_id[i]].type = (int)t->type;
            sl[slot_id[i]].rows = (int)trows[i];
            sl[slot_id[i]].ncols = (int)tcols[i];
            for (int k = 0; k < nex_c; k++) {
                const int64_t e = (int64_t)2 * k + card;   /* e % 2 == card */
                g6_pack_at(c, base + (size_t)k * slab, t->data, (int)t->type,
                           tcols[i], e * trows[i], trows[i], 0, tcols[i]);
            }
        }
    }

    /* ---- shared expert: TP2, gate/up by ROWS, down by COLUMNS -----------
     * Column-parallel gate/up produce each card's half of the 512-wide
     * intermediate; row-parallel down then needs the full intermediate, which
     * it does not have -- so down is split by its INPUT (ne0 = 512 -> 256) and
     * produces a full 2048-wide partial sum.  Both halves are added by the
     * same cross-card reduction that merges the EP2 expert partials. */
    if (g6_chk_mat(L->ffn_gate_shexp, ne, nfs, 0, "ffn_gate_shexp", il) != 0) return -1;
    sl[T_GSH].off = g6_pack(c, L->ffn_gate_shexp->data, (int)L->ffn_gate_shexp->type,
                            ne, (int64_t)card * (nfs / 2), nfs / 2, 0, ne);
    sl[T_GSH].type = (int)L->ffn_gate_shexp->type;
    sl[T_GSH].rows = nfs / 2; sl[T_GSH].ncols = ne;

    if (g6_chk_mat(L->ffn_up_shexp, ne, nfs, 0, "ffn_up_shexp", il) != 0) return -1;
    sl[T_USH].off = g6_pack(c, L->ffn_up_shexp->data, (int)L->ffn_up_shexp->type,
                            ne, (int64_t)card * (nfs / 2), nfs / 2, 0, ne);
    sl[T_USH].type = (int)L->ffn_up_shexp->type;
    sl[T_USH].rows = nfs / 2; sl[T_USH].ncols = ne;

    if (g6_chk_mat(L->ffn_down_shexp, nfs, ne, 0, "ffn_down_shexp", il) != 0) return -1;
    sl[T_DSH].off = g6_pack(c, L->ffn_down_shexp->data, (int)L->ffn_down_shexp->type,
                            nfs, 0, ne, (int64_t)card * (nfs / 2), nfs / 2);
    sl[T_DSH].type = (int)L->ffn_down_shexp->type;
    sl[T_DSH].rows = ne; sl[T_DSH].ncols = nfs / 2;

    if (L->is_full_attention) {
        /* 10 full-attention layers, per card: 8 q heads + 1 kv head.
         * attn_q is [2048, 8192] with head-interleaved rows (head h owns
         * rows h*512..h*512+511), so "8 heads" == one contiguous 4096-row
         * window -- no per-head gathers needed. */
        if (g6_chk_mat(L->attn_q, ne, 2 * hp->n_head * hd, 0, "attn_q", il) != 0) return -1;
        sl[T_WQ].off = g6_pack(c, L->attn_q->data, (int)L->attn_q->type, ne,
                               (int64_t)card * 8 * 2 * hd, 8 * 2 * hd, 0, ne);
        sl[T_WQ].type = (int)L->attn_q->type; sl[T_WQ].rows = 8 * 2 * hd; sl[T_WQ].ncols = ne;

        if (g6_chk_mat(L->attn_k, ne, hp->n_head_kv * hd, 0, "attn_k", il) != 0) return -1;
        sl[T_WK].off = g6_pack(c, L->attn_k->data, (int)L->attn_k->type, ne,
                               (int64_t)card * hd, hd, 0, ne);
        sl[T_WK].type = (int)L->attn_k->type; sl[T_WK].rows = hd; sl[T_WK].ncols = ne;

        if (g6_chk_mat(L->attn_v, ne, hp->n_head_kv * hd, 0, "attn_v", il) != 0) return -1;
        sl[T_WV].off = g6_pack(c, L->attn_v->data, (int)L->attn_v->type, ne,
                               (int64_t)card * hd, hd, 0, ne);
        sl[T_WV].type = (int)L->attn_v->type; sl[T_WV].rows = hd; sl[T_WV].ncols = ne;

        /* attn_output is [4096 cols, 2048 rows] = column-parallel: this card
         * keeps the 2048 columns that belong to ITS 8 heads and produces a
         * PARTIAL 2048-wide sum -> that is the reduction point of the layer. */
        if (g6_chk_mat(L->attn_output, hp->n_head * hd, ne, 0, "attn_output", il) != 0) return -1;
        sl[T_WO].off = g6_pack(c, L->attn_output->data, (int)L->attn_output->type,
                               hp->n_head * hd, 0, ne, (int64_t)card * (hp->n_head / 2) * hd,
                               (hp->n_head / 2) * hd);
        sl[T_WO].type = (int)L->attn_output->type; sl[T_WO].rows = ne;
        sl[T_WO].ncols = (hp->n_head / 2) * hd;

        if (g6_chk_vec(L->attn_q_norm, hd, "attn_q_norm", il) != 0) return -1;
        sl[T_QN].off = g6_pack_raw(c, L->attn_q_norm->data, (size_t)L->attn_q_norm->nbytes);
        if (g6_chk_vec(L->attn_k_norm, hd, "attn_k_norm", il) != 0) return -1;
        sl[T_KN].off = g6_pack_raw(c, L->attn_k_norm->data, (size_t)L->attn_k_norm->nbytes);
    } else {
        /* 30 delta-net layers, per card: 8 k heads + 16 v heads.
         *
         * The v heads are NOT a contiguous half: the state kernel tiles
         * v head j onto k head (j % n_k_heads) (deltanet.cu:179), and the
         * original model has 16 k heads / 32 v heads, so k heads 0..7 must be
         * paired with v heads {0..7, 16..23}.  Those are two contiguous 1024-row
         * windows, and taking them in that order makes the local layout
         * exactly what a k_heads=8 / v_heads=16 kernel expects. */
        const int q_r0 = card * kd2;
        const int k_r0 = kd + card * kd2;
        const int v_r0a = 2 * kd + card * (vd2 / 2);            /* global v heads c*8..   */
        const int v_r0b = 2 * kd + vd / 2 + card * (vd2 / 2);   /* global v heads 16+c*8.. */

        if (g6_chk_mat(L->attn_qkv, ne, 2 * kd + vd, 0, "attn_qkv", il) != 0) return -1;
        {
            const int ty = (int)L->attn_qkv->type;
            const size_t b0 = g6_resv(c, (size_t)(2 * kd2 + vd2) *
                                          g6_row_bytes(ty, ne));
            sl[T_QKV].off = b0; sl[T_QKV].type = ty;
            sl[T_QKV].rows = 2 * kd2 + vd2; sl[T_QKV].ncols = ne;
            sl[T_QKV].bytes = (size_t)sl[T_QKV].rows * g6_row_bytes(ty, ne);
            size_t cur_off = 0;
            g6_pack_rows(c, b0, &cur_off, L->attn_qkv->data, ty, ne, q_r0, kd2, 0, ne);
            g6_pack_rows(c, b0, &cur_off, L->attn_qkv->data, ty, ne, k_r0, kd2, 0, ne);
            g6_pack_rows(c, b0, &cur_off, L->attn_qkv->data, ty, ne, v_r0a, vd2 / 2, 0, ne);
            g6_pack_rows(c, b0, &cur_off, L->attn_qkv->data, ty, ne, v_r0b, vd2 / 2, 0, ne);
        }

        /* z (SiLU gate on ssm_norm): val_dim rows, v-head-major -> same windows */
        if (g6_chk_mat(L->attn_gate, ne, vd, 0, "attn_gate", il) != 0) return -1;
        {
            const int ty = (int)L->attn_gate->type;
            const size_t b0 = g6_resv(c, (size_t)vd2 * g6_row_bytes(ty, ne));
            sl[T_GZ].off = b0; sl[T_GZ].type = ty; sl[T_GZ].rows = vd2; sl[T_GZ].ncols = ne;
            sl[T_GZ].bytes = (size_t)vd2 * g6_row_bytes(ty, ne);
            size_t cur_off = 0;
            g6_pack_rows(c, b0, &cur_off, L->attn_gate->data, ty, ne,
                          card * (vd2 / 2), vd2 / 2, 0, ne);
            g6_pack_rows(c, b0, &cur_off, L->attn_gate->data, ty, ne,
                          vd / 2 + card * (vd2 / 2), vd2 / 2, 0, ne);
        }

        /* beta / alpha: one row per v head (32 rows), take this card's 16 in the
         * SAME two head runs as every other v-head tensor: rows [c*8, +8) and
         * [16 + c*8, +8).
         *
         * THIS WAS BUG 2026-11-27 #4, and it was the worst kind.  Both runs were
         * given `ssm_v_heads/2` (= 16) rows EACH instead of 8, so the packer wrote
         * 32 rows into a 16-row slot and the second run overflowed into the NEXT
         * slot of the arena.  For all 30 linear layers, on both cards:
         *   beta's 2nd run overwrote the whole alpha slot,
         *   alpha's 2nd run overwrote the first 16 rows of ssm_out,
         * i.e. alpha (the delta-rule decay) was pure beta data and 16 of
         * ssm_out's 2048 output rows were corrupt.  Invisible to --dry-run (the
         * reservation, not the write, is what the byte audit counts) and it still
         * produced plausible tokens for several steps -- which is exactly how it
         * presented: "right for 5 tokens, wrong at step 5".  Caught by the
         * per-head-map spot check in --pack, which is why that check exists. */
        {
            const ornith_tensor *bt[2] = { L->ssm_beta, L->ssm_alpha };
            const int sid[2] = { T_BETA, T_ALPHA };
            const int nh  = hp->ssm_v_heads / 2;   /* 16 rows per card    */
            const int nhr = nh / 2;                /* 8 rows per head run */
            for (int i = 0; i < 2; i++) {
                if (g6_chk_mat(bt[i], ne, hp->ssm_v_heads, 0, g6_slot_name[sid[i]], il) != 0)
                    return -1;
                const int ty = (int)bt[i]->type;
                const size_t b0 = g6_resv(c, (size_t)nh * g6_row_bytes(ty, ne));
                sl[sid[i]].off = b0; sl[sid[i]].type = ty;
                sl[sid[i]].rows = nh; sl[sid[i]].ncols = ne;
                sl[sid[i]].bytes = (size_t)nh * g6_row_bytes(ty, ne);
                size_t cur_off = 0;
                g6_pack_rows(c, b0, &cur_off, bt[i]->data, ty, ne,
                             card * nhr, nhr, 0, ne);
                g6_pack_rows(c, b0, &cur_off, bt[i]->data, ty, ne,
                             hp->ssm_v_heads / 2 + card * nhr, nhr, 0, ne);
            }
        }

        /* ssm_out: [val_dim cols, n_embd rows] -> column split, same windows */
        if (g6_chk_mat(L->ssm_out, vd, ne, 0, "ssm_out", il) != 0) return -1;
        {
            const int ty = (int)L->ssm_out->type;
            const size_t b0 = g6_resv(c, (size_t)ne * g6_row_bytes(ty, vd2));
            sl[T_OUT].off = b0; sl[T_OUT].type = ty; sl[T_OUT].rows = ne; sl[T_OUT].ncols = vd2;
            sl[T_OUT].bytes = (size_t)ne * g6_row_bytes(ty, vd2);
            const size_t lstride = g6_row_bytes(ty, vd2);   /* local row size */
            size_t col_off = 0;
            g6_pack_cols(c, b0, &col_off, lstride, L->ssm_out->data, ty, vd, 0, ne,
                         card * (vd2 / 2), vd2 / 2);
            g6_pack_cols(c, b0, &col_off, lstride, L->ssm_out->data, ty, vd, 0, ne,
                         vd / 2 + card * (vd2 / 2), vd2 / 2);
        }

        /* ssm_conv1d is [conv_k cols, conv_dim rows] F32: a per-CHANNEL gather of
         * conv_k floats, in the same channel order as the local qkv above.
         *
         * THIS IS WHERE THE WINDOW CRASHED (2026-11-27): the gather used to be
         * `memcpy((float *)(c->base + b0) + w*ck, src + ch*ck, ck*4)` -- a
         * 16-byte plain memcpy into DEVICE memory -> SIGSEGV in libc, core dump
         * dest 0x7f5204718000 / src in the GGUF mmap / n = 0x10.  Gather into a
         * host buffer first, then ONE cudaMemcpy through g6_put(). */
        {
            const ornith_tensor *t = L->ssm_conv1d;
            const int ck = hp->ssm_conv_kernel;
            if (!t || !t->data || t->nbytes <= 0 || t->ne[0] != ck ||
                t->ne[1] != 2 * kd + vd) {
                fprintf(stderr, "G6_ERR|code=-3|geometry=ssm_conv1d|L=%02d|ne=[%lld,%lld]"
                                "|nbytes=%lld|want_rows=%d\n", il,
                        (long long)(t ? t->ne[0] : -1), (long long)(t ? t->ne[1] : -1),
                        (long long)(t ? t->nbytes : -1), 2 * kd + vd);
                return -1;
            }
            const int nch = 2 * kd2 + vd2;
            const size_t nbytes = (size_t)nch * (size_t)ck * sizeof(float);
            const size_t b0 = g6_resv(c, nbytes);
            sl[T_CONV].off = b0; sl[T_CONV].type = 0;
            sl[T_CONV].rows = nch; sl[T_CONV].ncols = ck;
            sl[T_CONV].bytes = nbytes;
            if (!c->dry && c->base) {
                const float *src = (const float *)t->data;
                float *stg = (float *)malloc(nbytes);
                if (!stg) {
                    fprintf(stderr, "G6_ERR|code=-3|oom|ssm_conv1d staging %zu B\n", nbytes);
                    return -1;
                }
                int w = 0;
                for (int i = 0; i < kd2; i++)                       /* q channels */
                    memcpy(stg + (size_t)(w++) * ck, src + (size_t)(q_r0 + i) * ck,
                           (size_t)ck * sizeof(float));
                for (int i = 0; i < kd2; i++)                       /* k channels */
                    memcpy(stg + (size_t)(w++) * ck, src + (size_t)(k_r0 + i) * ck,
                           (size_t)ck * sizeof(float));
                for (int i = 0; i < vd2 / 2; i++)                   /* v channels, run a */
                    memcpy(stg + (size_t)(w++) * ck, src + (size_t)(v_r0a + i) * ck,
                           (size_t)ck * sizeof(float));
                for (int i = 0; i < vd2 / 2; i++)                   /* v channels, run b */
                    memcpy(stg + (size_t)(w++) * ck, src + (size_t)(v_r0b + i) * ck,
                           (size_t)ck * sizeof(float));
                g6_put(c, b0, stg, nbytes);                         /* host -> arena */
                free(stg);
            }
        }

        /* ssm_a / ssm_dt_bias: [v_heads] F32, take this card's 16 v heads, in the
         * SAME v-head order as the qkv/gate/ssm_out windows:
         *   local v heads 0..7   = global v heads  c*8 .. c*8+7
         *   local v heads 8..15  = global v heads 16+c*8 .. 16+c*8+7
         * ssm_norm is [head_dim] F32 (per-head, identical for every head) ->
         * replicated, splitting it would buy nothing.
         *
         * THE BUG OF 2026-11-27 #3 WAS HERE.  The gather used to write
         *   stg[0 .. nh-1]  = src[card*nh + 0 .. nh-1]        (global 0..15 / 16..31)
         *   stg[nh .. 2nh-1]= src[16 + card*nh + 0 .. nh-1]   (never transferred!)
         * while reserving and copying only nh floats.  So the second run was dead
         * code and half of each card's v heads got another head's ssm_a/dt_bias
         * -- i.e. the WRONG DECAY RATE on 8 of 16 heads in all 30 linear layers.
         * Silent: the slot size (64 B) was exactly right, the plan audit was
         * happy, pos=0 was unaffected (the delta-net output is identically zero
         * at pos 0 because the state is zero), and the logits were only shifted
         * enough to flip the argmax on the SECOND generated token.  Found by
         * inspection from that signature; --pack now spot-checks these two
         * tensors so it can never come back silently. */
        {
            const ornith_tensor *va[2] = { L->ssm_a, L->ssm_dt_bias };
            const int sid[2] = { T_SSM_A, T_DT_BIAS };
            const int nh  = hp->ssm_v_heads / 2;   /* 16 local v heads  */
            const int nhr = nh / 2;                /* 8 in each run     */
            if (2 * nh > 64) {
                fprintf(stderr, "G6_ERR|code=-3|geometry=ssm_a|L=%02d|v_heads=%d\n",
                        il, hp->ssm_v_heads);
                return -1;
            }
            float stg[64];
            for (int i = 0; i < 2; i++) {
                if (g6_chk_vec(va[i], hp->ssm_v_heads, g6_slot_name[sid[i]], il) != 0)
                    return -1;
                const size_t nbytes = (size_t)nh * sizeof(float);
                const size_t b0 = g6_resv(c, nbytes);
                sl[sid[i]].off = b0; sl[sid[i]].type = 0;
                sl[sid[i]].rows = 1; sl[sid[i]].ncols = nh;
                sl[sid[i]].bytes = nbytes;
                if (!c->dry && c->base) {
                    const float *src = (const float *)va[i]->data;
                    for (int j = 0; j < nhr; j++) stg[j] = src[card * nhr + j];
                    for (int j = 0; j < nhr; j++)
                        stg[nhr + j] = src[hp->ssm_v_heads / 2 + card * nhr + j];
                    g6_put(c, b0, stg, nbytes);
                }
            }
        }
        if (g6_chk_vec(L->ssm_norm, shd, "ssm_norm", il) != 0) return -1;
        sl[T_SSM_NORM].off = g6_pack_raw(c, L->ssm_norm->data,
                                         (size_t)L->ssm_norm->nbytes);
    }
    return 0;
}

/* --------------------------------------------------------------- kernels ---
 * Two kernels are copied from moe.cu so the MoE arithmetic does not drift.
 * moe.cu is frozen and its kernels are static, so the only way to run the same
 * per-expert weighted accumulate across two cards is to restate them here,
 * verbatim, including the sigmoid's two-branch form. */

__device__ __forceinline__ float g6_sigmoid(float x)
{
    if (x >= 0.f) { const float e = expf(-x); return 1.f / (1.f + e); }
    const float e = expf(x);
    return e / (1.f + e);
}

/* out[i] += w * add[i]   (w read from device memory: wsel+i or the shexp scalar) */
__global__ void g6_wacc_kernel(float *__restrict__ out, const float *__restrict__ add,
                               const float *__restrict__ wptr, int n)
{
    const float w = wptr[0];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        out[i] = fmaf(w, add[i], out[i]);
}

/* sg = sigmoid(x . g) -- block reduction identical to moe.cu's. */
__global__ void g6_dot_sigmoid_kernel(const float *__restrict__ x,
                                      const float *__restrict__ g,
                                      int n, float *__restrict__ out)
{
    __shared__ float red[32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float a = 0.f;
    for (int i = tid; i < n; i += blockDim.x) a = fmaf(x[i], g[i], a);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (lane == 0) red[warp] = a;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        a = (lane < nw) ? red[lane] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) out[0] = g6_sigmoid(a);
    }
}

static int g6_grid(int n)
{
    int g = (n + 255) / 256;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return g;
}

/* ================================================================== open === */

#define G6_SL(g, card, il, slot) \
    ((char *)(g)->d[card].arena + (g)->d[card].sl[il][slot].off)

/* ================================================== G0 activation dump =====
 * Same tag set and same file names as engine/src/forward.c (G5's --dump-cuda),
 * with one difference that matters for G6: EVERY evaluated token appends one
 * row per tag, so row N is position N.  The CPU side must be run with
 * --dump-all-tokens for the rows to line up.
 *
 * Why the driver has to compute attn_norm itself: the frozen sub-layers norm
 * their input internally and never hand it back, so L%02d_norm would otherwise
 * have no source.  The extra rmsnorm is issued only when dumping is on, and it
 * is the same kernel on the same operand, so it matches what the layer consumed
 * bit for bit. */

static int g6_dump_raw(orn_gpu2_model *g, const char *tag, const float *host,
                       int64_t rows, int64_t cols)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.f32", g->dump_dir, tag);
    /* first token truncates (fresh row set), later tokens append */
    FILE *f = fopen(path, g->dump_rows > 0 ? "ab" : "wb");
    if (!f) { g6_err(g, -9, "cannot open %s", path); return -1; }
    const size_t n = (size_t)(rows * cols);
    if (fwrite(host, sizeof(float), n, f) != n) {
        g6_err(g, -9, "short write on %s", path);
        fclose(f);
        return -1;
    }
    if (fclose(f) != 0) { g6_err(g, -9, "close failed on %s", path); return -1; }
    return 0;
}

/* device (card 0: post-reduction, so it IS the summed activation) -> one row */
static int g6_dump_dev(orn_gpu2_model *g, const char *tag, const float *dev, int n)
{
    if (!g->dump_on) return 0;
    if (cudaSetDevice(g->d[0].id) != cudaSuccess) { g6_err(g, -9, "dump setdev"); return -1; }
    const cudaError_t e = cudaMemcpy(g->h_scr, dev, sizeof(float) * (size_t)n,
                                     cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        g6_err(g, -9, "dump fetch %s: %s", tag, cudaGetErrorString(e));
        return -1;
    }
    return g6_dump_raw(g, tag, g->h_scr, 1, n);
}

static void g6_dump_manifest(orn_gpu2_model *g)
{
    if (!g->dump_on) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/manifest.jsonl", g->dump_dir);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "g6: dump: cannot open %s\n", path); return; }
    const int64_t nt = g->dump_rows > 0 ? g->dump_rows : 1;
    const int nl = g->hp.n_layer, nv = g->hp.n_vocab, ne = g->hp.n_embd;
    fprintf(f, "{\"tag\":\"embd\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
               "\"note\":\"token embedding, rows=token positions\"}\n",
            (long long)nt, ne);
    for (int il = 0; il < nl; il++) {
        fprintf(f, "{\"tag\":\"L%02d_norm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn_norm output\"}\n", il, (long long)nt, ne);
        fprintf(f, "{\"tag\":\"L%02d_attn\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"attn/delta-net sublayer output, BEFORE residual add\"}\n",
                il, (long long)nt, ne);
        fprintf(f, "{\"tag\":\"L%02d_postnorm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"post_attention_norm output (MoE input)\"}\n",
                il, (long long)nt, ne);
        fprintf(f, "{\"tag\":\"L%02d_moe\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"MoE output, BEFORE residual add\"}\n", il, (long long)nt, ne);
        fprintf(f, "{\"tag\":\"L%02d_h\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
                   "\"note\":\"layer hidden state, AFTER residual add\"}\n",
                il, (long long)nt, ne);
    }
    fprintf(f, "{\"tag\":\"final_norm\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
               "\"note\":\"output_norm output\"}\n", (long long)nt, ne);
    fprintf(f, "{\"tag\":\"logits\",\"shape\":[%lld,%d],\"dtype\":\"f32\","
               "\"note\":\"lm_head output, last token row only\"}\n",
            (long long)nt, nv);
    fclose(f);
}

/* The CPU oracle's G0 identity, recomputed from the host copies:
 *   L%02d_h == (h_prev + L%02d_attn) + L%02d_moe
 * Anything above 1e-5 means a dump point (or the residual order) is misplaced --
 * which otherwise looks exactly like a numerical divergence in the next layer. */
static int g6_dump_identity(orn_gpu2_model *g, int il)
{
    if (!g->dump_on) return 0;
    const int ne = g->hp.n_embd;
    double maxerr = 0.0;
    int worst = -1;
    for (int i = 0; i < ne; i++) {
        const float chk = (g->h_prev[i] + g->h_att[i]) + g->h_moe[i];
        const double e = fabs((double)chk - (double)g->h_scr[i]);
        if (e > maxerr) { maxerr = e; worst = i; }
    }
    if (maxerr > g->dump_max_err) g->dump_max_err = maxerr;
    if (maxerr >= 1e-5) {
        fprintf(stderr, "G6_ERR|code=-10|dump-identity|L=%02d|max_err=%.3e|i=%d\n",
                il, maxerr, worst);
        snprintf(g->last_err, sizeof(g->last_err),
                 "[-10] residual identity L%02d err=%.3e", il, maxerr);
        return -1;
    }
    return 0;
}

static int g6_use(orn_gpu2_model *g, int card)
{
    if (cudaSetDevice(g->d[card].id) != cudaSuccess) {
        g6_err(g, -2, "cudaSetDevice(%d) failed", g->d[card].id);
        return -1;
    }
    return 0;
}

/* ----------------------------------------------------------- geometry gate */
static int g6_chk_hparams(const ornith_hparams *hp)
{
    if (hp->n_layer <= 0 || hp->n_layer > ORNITH_MAX_LAYERS ||
        hp->n_embd != 2048 || hp->n_head != 16 || hp->n_head_kv != 2 ||
        hp->head_dim != 256 || hp->rope_dim != 64 ||
        hp->n_expert != 256 || hp->n_expert_used != 8 ||
        hp->n_ff_exp != 512 || hp->n_ff_shexp != 512 ||
        hp->ssm_k_heads != 16 || hp->ssm_v_heads != 32 ||
        hp->ssm_head_dim != 128 || hp->ssm_conv_kernel != 4 ||
        (hp->n_vocab % 2) != 0) {
        fprintf(stderr,
                "G6_ERR|code=-1|geometry=hparams|n_layer=%d|n_embd=%d|heads=%d/%d"
                "|hd=%d|n_rot=%d|nex=%d|k=%d|nff=%d/%d|ssm=%d/%d/%d|conv=%d"
                "|n_vocab=%d|note=this driver is written for the ornith-35B-A3B q4"
                " build and refuses to guess\n",
                hp->n_layer, hp->n_embd, hp->n_head, hp->n_head_kv, hp->head_dim,
                hp->rope_dim, hp->n_expert, hp->n_expert_used, hp->n_ff_exp,
                hp->n_ff_shexp, hp->ssm_k_heads, hp->ssm_v_heads, hp->ssm_head_dim,
                hp->ssm_conv_kernel, hp->n_vocab);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------- dry run -----
 * Walks the ENTIRE split plan (both cards, every layer, every window) with:
 *   - no CUDA device query,
 *   - no cudaMalloc,
 *   - no kernel launch, no cudaMemcpy.
 * The plan pass is pure host byte arithmetic, so this runs anywhere -- that is
 * the point: it is the check that can be done OUTSIDE a service window, and the
 * one that would have caught the uninitialised-pointer crash of 2026-11-27
 * without spending production minutes.
 *
 * It also cross-checks the two cards against each other: EP2/TP2 make the two
 * halves exactly equal in bytes, so any asymmetry is a packer bug. */
int orn_gpu2_dry_run(const ornith_model *m, const orn_gpu2_opt *o, FILE *out)
{
    (void)o;
    if (!m || !out) return -1;
    if (g6_chk_hparams(&m->hp) != 0) return -1;
    const ornith_hparams *hp = &m->hp;
    const int nl = hp->n_layer;

    static g6_slot sl[2][ORNITH_MAX_LAYERS][T_NT];
    size_t arena[2] = { 0, 0 };
    long n_pack[2] = { 0, 0 }, n_rows[2] = { 0, 0 };
    size_t lbytes[2][ORNITH_MAX_LAYERS];
    memset(lbytes, 0, sizeof(lbytes));

    for (int c = 0; c < 2; c++) {
        g6_cur cur = g6_cur_make(NULL, 1, 0);   /* dry: offsets only, no copy */
        for (int il = 0; il < nl; il++) {
            const size_t before = cur.off;
            if (g6_load_layer(m, c, il, &cur, sl[c][il]) != 0) {
                fprintf(out, "G6_ERR|code=-3|plan-failed|L=%02d|card=%d\n", il, c);
                return -1;
            }
            lbytes[c][il] = cur.off - before;
        }
        arena[c]  = cur.off;
        n_pack[c] = cur.n_pack;
        n_rows[c] = cur.n_rows;
    }

    fprintf(out, "G6 DRY_RUN|layers=%d|n_embd=%d|n_vocab=%d|experts=%d(top-%d)"
                 "|split=EP2+TP2\n",
            nl, hp->n_embd, hp->n_vocab, hp->n_expert, hp->n_expert_used);
    for (int il = 0; il < nl; il++) {
        fprintf(out,
                "INFO|g6_plan|L=%02d|type=%-9s|card0=%-9zu|card1=%-9zu"
                "|gate_t=%d up_t=%d down_t=%d|sh_down_t=%d|qkv_t=%d|q_t=%d"
                "|v_t=%d|out_t=%d\n",
                il, g6_is_full_attn(il) ? "full_attn" : "deltanet",
                lbytes[0][il], lbytes[1][il],
                sl[0][il][T_GE].type, sl[0][il][T_UE].type, sl[0][il][T_DE].type,
                sl[0][il][T_DSH].type,
                g6_is_full_attn(il) ? -1 : sl[0][il][T_QKV].type,
                g6_is_full_attn(il) ? sl[0][il][T_WQ].type : -1,
                g6_is_full_attn(il) ? sl[0][il][T_WV].type : -1,
                g6_is_full_attn(il) ? sl[0][il][T_WO].type : sl[0][il][T_OUT].type);
    }

    /* expert-slab self-check: 128 whole experts per card, each of its own size */
    {
        const int nex_c = hp->n_expert / 2;
        for (int il = 0; il < nl; il++) {
            for (int k = 0; k < 3; k++) {
                const int sid = (k == 0) ? T_GE : ((k == 1) ? T_UE : T_DE);
                const size_t want = sl[0][il][sid].slab * (size_t)nex_c;
                if (sl[0][il][sid].slab == 0 || sl[0][il][sid].bytes != want ||
                    sl[1][il][sid].bytes != want) {
                    fprintf(out, "G6_ERR|code=-3|expert-slab|L=%02d|slot=%s"
                                 "|card0=%zu|card1=%zu|want=%zu\n", il,
                            g6_slot_name[sid], sl[0][il][sid].bytes,
                            sl[1][il][sid].bytes, want);
                    return -1;
                }
            }
        }
    }

    const double MiB = 1048576.0, GiB = 1073741824.0;
    for (int c = 0; c < 2; c++)
        fprintf(out, "g6: card %d arena = %zu B = %.1f MiB = %.3f GiB "
                     "(pack windows=%ld, source rows=%ld)\n",
                c, arena[c], (double)arena[c] / MiB, (double)arena[c] / GiB,
                n_pack[c], n_rows[c]);
    /* 2048*4 for output_norm (outside the arena) + half the LM head */
    const size_t lm_half = (m->output && m->output->nbytes > 0)
                           ? (size_t)m->output->nbytes / 2 : 0;
    const size_t onorm   = (m->output_norm && m->output_norm->nbytes > 0)
                           ? (size_t)m->output_norm->nbytes : 0;
    fprintf(out, "g6: outside the arena: lm_head half = %zu B (%.1f MiB), "
                 "output_norm = %zu B\n", lm_half, (double)lm_half / MiB, onorm);
    fprintf(out, "g6: card N weight TOTAL = %zu B = %.1f MiB = %.3f GiB "
                 "(arena + lm_head half + output_norm)\n",
            arena[0] + lm_half + onorm,
            (double)(arena[0] + lm_half + onorm) / MiB,
            (double)(arena[0] + lm_half + onorm) / GiB);
    fprintf(out, "g6: card0 - card1 arena delta = %lld B (must be 0)\n",
            (long long)arena[0] - (long long)arena[1]);
    if (arena[0] != arena[1] || n_pack[0] != n_pack[1]) {
        fprintf(out, "G6_ERR|code=-3|split-asymmetric|card0=%zu|card1=%zu\n",
                arena[0], arena[1]);
        return -1;
    }
    fprintf(out, "G6 DRY_RUN|status=PASS|card_bytes=%zu|card_gib=%.3f"
                 "|pack_windows=%ld|tensors_ok=1|gpu_touched=0\n",
            arena[0], (double)arena[0] / GiB, n_pack[0]);
    fflush(out);
    return 0;
}

/* ------------------------------------------------------------ pack probe ---
 * `--pack N`: the check the pre-window tooling was missing.  It runs the REAL
 * packer (not the dry pass) for the first N layers and proves three things:
 *
 *   (1) HOST MIRROR.  The same windows are replayed into a malloc'ed buffer with
 *       plain memcpy.  This runs with NO GPU AT ALL, so the offset arithmetic,
 *       the append order and the per-layer sizing are covered outside a window.
 *   (2) DEVICE PACK.  With two P100s visible, the first N layers are packed into
 *       a real cudaMalloc'ed arena and read back; the readback must be
 *       byte-identical to (1).  That is what proves every H2D landed where the
 *       offsets say -- and it is the exact path that used to do
 *       `memcpy(device_ptr, gguf_ptr, 16)` and die in libc.
 *   (3) SOURCE SPOT CHECKS on the two INDEX FORMULAS that carry risk: expert
 *       slab k of card c must equal GGUF expert (2k + c), and card c's local q
 *       block must equal GGUF rows [c*1024, +1024).
 *
 * VRAM: one layer's arena (~276 MiB/card for a deltanet layer), freed again.  A
 * full rehearsal is `--pack 40` (~9.8 GiB/card), but N=1 is enough to catch this
 * crash class in seconds. */
int orn_gpu2_pack_probe(const ornith_model *m, const orn_gpu2_opt *o, int n_layers,
                        FILE *out)
{
    (void)o;
    if (!m || !out || n_layers <= 0) return -1;
    if (g6_chk_hparams(&m->hp) != 0) return -1;
    const ornith_hparams *hp = &m->hp;
    const int nl = (n_layers > hp->n_layer) ? hp->n_layer : n_layers;
    const double MiB = 1048576.0;

    static g6_slot sl[2][ORNITH_MAX_LAYERS][T_NT];
    size_t part[2] = { 0, 0 };
    for (int c = 0; c < 2; c++) {
        g6_cur cur = g6_cur_make(NULL, 1, 0);
        for (int il = 0; il < nl; il++)
            if (g6_load_layer(m, c, il, &cur, sl[c][il]) != 0) {
                fprintf(out, "G6_ERR|code=-3|pack-plan|L=%02d|card=%d\n", il, c);
                return -1;
            }
        part[c] = cur.off;
    }

    /* ---- (1) host mirror: real pack, host memory, no CUDA ---------------- */
    unsigned char *mirror[2] = { NULL, NULL };
    for (int c = 0; c < 2; c++) {
        mirror[c] = (unsigned char *)malloc(part[c]);
        if (!mirror[c]) {
            fprintf(out, "G6_ERR|code=-3|oom|mirror %zu B\n", part[c]);
            free(mirror[0]); return -1;
        }
        memset(mirror[c], 0, part[c]);
        g6_cur cur = g6_cur_make((char *)mirror[c], 0, 1);   /* HOST mode */
        for (int il = 0; il < nl; il++)
            if (g6_load_layer(m, c, il, &cur, sl[c][il]) != 0) {
                free(mirror[0]); free(mirror[1]);
                return -1;
            }
        if (cur.off != part[c]) {
            fprintf(out, "G6_ERR|code=-3|mirror-drift|card=%d|plan=%zu|pack=%zu\n",
                    c, part[c], cur.off);
            free(mirror[0]); free(mirror[1]);
            return -1;
        }
        fprintf(out, "g6: mirror card %d = %zu B (%.1f MiB), %ld windows, host-only\n",
                c, part[c], (double)part[c] / MiB, cur.n_pack);
    }

    /* ---- (3a) source spot check: expert slab k == GGUF expert (2k + c) ---- */
    {
        int bad = 0;
        for (int il = 0; il < nl && bad == 0; il++) {
            const int sid3[3] = { T_GE, T_UE, T_DE };
            for (int s = 0; s < 3; s++) {
                const ornith_tensor *t =
                    (s == 0) ? m->layers[il].ffn_gate_exps
                             : ((s == 1) ? m->layers[il].ffn_up_exps
                                         : m->layers[il].ffn_down_exps);
                const size_t slab = sl[0][il][sid3[s]].slab;
                if (!t || slab == 0) continue;
                for (int c = 0; c < 2 && bad == 0; c++) {
                    for (int k = 0; k < hp->n_expert / 2 && bad == 0; k++) {
                        const char *src = (const char *)t->data +
                                          (size_t)(2 * k + c) * slab;
                        const char *loc = (const char *)mirror[c] +
                                          sl[c][il][sid3[s]].off + (size_t)k * slab;
                        if (memcmp(src, loc, slab) != 0) {
                            fprintf(out, "G6_ERR|code=-3|expert-map|L=%02d|slot=%s"
                                         "|card=%d|slot_k=%d|expect_expert=%d\n",
                                    il, g6_slot_name[sid3[s]], c, k, 2 * k + c);
                            bad = 1;
                        }
                    }
                }
            }
        }
        if (bad) { free(mirror[0]); free(mirror[1]); return -1; }
        fprintf(out, "g6: expert map OK: 128 whole experts/card, e -> (card e&1, slot e>>1)\n");
    }

    /* ---- (3b) source spot check: every qkv window and both ssm_out columns */
    {
        int checked = 0;
        for (int il = 0; il < nl; il++) {
            if (g6_is_full_attn(il)) continue;
            const int ty  = sl[0][il][T_QKV].type;
            const size_t rb = g6_row_bytes(ty, hp->n_embd);
            const int kd  = hp->ssm_k_heads * hp->ssm_head_dim;        /* 2048 */
            const int vd  = hp->ssm_v_heads * hp->ssm_head_dim;        /* 4096 */
            const int kd2 = kd / 2;                                   /* 1024 */
            const int vd2 = vd / 2;                                   /* 2048 */
            const int vr  = vd2 / 2;                                  /* 1024 */
            for (int c = 0; c < 2; c++) {
                const char *src0 = (const char *)m->layers[il].attn_qkv->data;
                const char *loc0 = (const char *)mirror[c] + sl[c][il][T_QKV].off;
                /* GGUF attn_qkv is [2048, 8192] = q(0..2047) k(2048..4095)
                 * v(4096..8191), v head j = rows [4096 + j*128, +128).  The local
                 * layout is q-run | k-run | v-run-a | v-run-b. */
                struct { int64_t srow; int64_t lrow; int64_t nrows; } w[4] = {
                    { (int64_t)c * kd2,                   0,                    kd2 },
                    { (int64_t)kd + c * kd2,              kd2,                  kd2 },
                    { (int64_t)2 * kd + c * vr,           2 * (int64_t)kd2,     vr  },
                    { (int64_t)2 * kd + vd / 2 + c * vr,  2 * (int64_t)kd2 + vr, vr  }
                };
                for (int i = 0; i < 4; i++) {
                    const char *s = src0 + (size_t)w[i].srow * rb;
                    const char *l = loc0 + (size_t)w[i].lrow * rb;
                    if (memcmp(s, l, (size_t)w[i].nrows * rb) != 0) {
                        fprintf(out, "G6_ERR|code=-3|qkv-window|L=%02d|card=%d|block=%d"
                                     "|src_row=%lld|local_row=%lld|rows=%lld\n",
                                il, c, i, (long long)w[i].srow, (long long)w[i].lrow,
                                (long long)w[i].nrows);
                        free(mirror[0]); free(mirror[1]);
                        return -1;
                    }
                    checked++;
                }
                /* ssm_out: local row = cols [c*1024,+1024) then [2048+c*1024,+1024).
                 * In bytes: the source row is 16 blocks of 144, the local row is
                 * 8; the two 4-block runs start at block c*4 and block 8+c*4, so
                 * their byte offsets are c*half and 2*half + c*half. */
                {
                    const int oty = sl[0][il][T_OUT].type;
                    const size_t orb_src = g6_row_bytes(oty, vd2 * 2);   /* 4096 wide */
                    const size_t orb_loc = g6_row_bytes(oty, vd2);       /* 2048 wide */
                    const size_t half    = g6_row_bytes(oty, vr);        /* 1024 wide */
                    const size_t off1 = (size_t)c * half;
                    const size_t off2 = 2 * half + (size_t)c * half;
                    const char *osrc = (const char *)m->layers[il].ssm_out->data;
                    const char *oloc = (const char *)mirror[c] + sl[c][il][T_OUT].off;
                    for (int r = 0; r < hp->n_embd; r++) {
                        const char *srow = osrc + (size_t)r * orb_src;
                        const char *lrow = oloc + (size_t)r * orb_loc;
                        if (memcmp(srow + off1, lrow, half) != 0 ||
                            memcmp(srow + off2, lrow + half, half) != 0) {
                            fprintf(out, "G6_ERR|code=-3|ssm_out-window|L=%02d|card=%d"
                                         "|row=%d\n", il, c, r);
                            free(mirror[0]); free(mirror[1]);
                            return -1;
                        }
                    }
                    checked++;
                }
            }
        }
        fprintf(out, "g6: qkv windows (q,k,v-run-a,v-run-b) and ssm_out columns OK"
                     " (%d checks)\n", checked);
    }

    /* ---- (3c) per-head scalars: ssm_a / ssm_dt_bias / beta / alpha ------
     * These four are the only tensors indexed by *local v head*, and getting the
     * head order wrong here is invisible to every size check (a 16-float slot is
     * 16 floats however you fill it).  This is the check for the 2026-11-27 #3
     * bug: ssm_a/dt_bias used to leave the second head-run un-copied. */
    {
        int nchk = 0;
        for (int il = 0; il < nl; il++) {
            if (g6_is_full_attn(il)) continue;
            const int nv = hp->ssm_v_heads;      /* 32 */
            const int nhr = nv / 4;              /* 8: half of a card's 16 heads */
            const int half_v = nv / 2;           /* 16 */
            for (int c = 0; c < 2; c++) {
                /* expect [ global c*8 .. +8 , global 16+c*8 .. +8 ] */
                int expect[32];
                for (int j = 0; j < nhr; j++) expect[j]       = c * nhr + j;
                for (int j = 0; j < nhr; j++) expect[nhr + j] = half_v + c * nhr + j;

                const struct { int sid; const ornith_tensor *t; int per_head; } vec[2] = {
                    { T_SSM_A,   m->layers[il].ssm_a,      1 },
                    { T_DT_BIAS, m->layers[il].ssm_dt_bias, 1 }
                };
                for (int v = 0; v < 2; v++) {
                    if (!vec[v].t || !vec[v].t->data) continue;
                    const float *src = (const float *)vec[v].t->data;
                    const float *loc = (const float *)((const char *)mirror[c] +
                                        sl[c][il][vec[v].sid].off);
                    for (int j = 0; j < 2 * nhr; j++) {
                        if (loc[j] != src[expect[j]]) {
                            fprintf(out, "G6_ERR|code=-3|head-map|L=%02d|card=%d"
                                         "|tensor=%s|local_v_head=%d|got=%.9g"
                                         "|want_global_head=%d|want=%.9g\n",
                                    il, c, g6_slot_name[vec[v].sid], j,
                                    (double)loc[j], expect[j], (double)src[expect[j]]);
                            free(mirror[0]); free(mirror[1]);
                            return -1;
                        }
                        nchk++;
                    }
                }
                /* beta / alpha are [v_heads, n_embd] rows in the same head order */
                const struct { int sid; const ornith_tensor *t; } mat[2] = {
                    { T_BETA,  m->layers[il].ssm_beta  },
                    { T_ALPHA, m->layers[il].ssm_alpha }
                };
                for (int v = 0; v < 2; v++) {
                    if (!mat[v].t || !mat[v].t->data) continue;
                    const int ty = sl[c][il][mat[v].sid].type;
                    const size_t rb = g6_row_bytes(ty, hp->n_embd);
                    const char *src = (const char *)mat[v].t->data;
                    const char *loc = (const char *)mirror[c] + sl[c][il][mat[v].sid].off;
                    for (int j = 0; j < 2 * nhr; j++) {
                        if (memcmp(src + (size_t)expect[j] * rb, loc + (size_t)j * rb, rb) != 0) {
                            fprintf(out, "G6_ERR|code=-3|head-map|L=%02d|card=%d"
                                         "|tensor=%s|local_v_head=%d|want_global_head=%d\n",
                                    il, c, g6_slot_name[mat[v].sid], j, expect[j]);
                            free(mirror[0]); free(mirror[1]);
                            return -1;
                        }
                        nchk++;
                    }
                }
            }
        }
        fprintf(out, "g6: per-head scalar map OK (ssm_a, ssm_dt_bias, beta, alpha;"
                     " %d values)\n", nchk);
    }

    /* ---- (3d) ssm_conv1d channel gather --------------------------------
     * The last tensor with a hand-written gather and no source spot check: it is
     * [conv_k cols, conv_dim rows] F32 and this card takes 4096 channels in the
     * order q | k | v-run-a | v-run-b, which must match the local qkv output row
     * order exactly (orn_dn_conv indexes channel c, and c IS the qkv row index).
     * A wrong order here corrupts the causal conv on every linear layer while
     * leaving pos 0 intact (the conv of the very first token only sees its own
     * sample yet still gates through wrong taps). */
    {
        int nchk = 0;
        for (int il = 0; il < nl; il++) {
            if (g6_is_full_attn(il)) continue;
            const int ck  = hp->ssm_conv_kernel;
            const int kd  = hp->ssm_k_heads * hp->ssm_head_dim;
            const int kd2 = kd / 2, nhr_v = hp->ssm_v_heads * hp->ssm_head_dim / 4;
            for (int c = 0; c < 2; c++) {
                const float *src = (const float *)m->layers[il].ssm_conv1d->data;
                const float *loc = (const float *)((const char *)mirror[c] +
                                    sl[c][il][T_CONV].off);
                for (int i = 0; i < kd2; i++) {          /* q channels */
                    if (memcmp(loc + (size_t)i * ck, src + (size_t)(c * kd2 + i) * ck,
                               (size_t)ck * sizeof(float)) != 0) {
                        fprintf(out, "G6_ERR|code=-3|conv-window|L=%02d|card=%d"
                                     "|run=q|local_ch=%d\n", il, c, i);
                        free(mirror[0]); free(mirror[1]);
                        return -1;
                    }
                    nchk++;
                }
                for (int i = 0; i < kd2; i++) {          /* k channels */
                    if (memcmp(loc + (size_t)(kd2 + i) * ck,
                               src + (size_t)(kd + c * kd2 + i) * ck,
                               (size_t)ck * sizeof(float)) != 0) {
                        fprintf(out, "G6_ERR|code=-3|conv-window|L=%02d|card=%d"
                                     "|run=k|local_ch=%d\n", il, c, i);
                        free(mirror[0]); free(mirror[1]);
                        return -1;
                    }
                    nchk++;
                }
                for (int i = 0; i < nhr_v; i++) {        /* v run a */
                    const int lch = 2 * kd2 + i;
                    const int sch = 2 * kd + c * (nhr_v) + i;
                    if (memcmp(loc + (size_t)lch * ck, src + (size_t)sch * ck,
                               (size_t)ck * sizeof(float)) != 0) {
                        fprintf(out, "G6_ERR|code=-3|conv-window|L=%02d|card=%d"
                                     "|run=v-a|local_ch=%d\n", il, c, lch);
                        free(mirror[0]); free(mirror[1]);
                        return -1;
                    }
                    nchk++;
                }
                for (int i = 0; i < nhr_v; i++) {        /* v run b */
                    const int lch = 2 * kd2 + nhr_v + i;
                    const int sch = 2 * kd + hp->ssm_v_heads * hp->ssm_head_dim / 2 +
                                    c * nhr_v + i;
                    if (memcmp(loc + (size_t)lch * ck, src + (size_t)sch * ck,
                               (size_t)ck * sizeof(float)) != 0) {
                        fprintf(out, "G6_ERR|code=-3|conv-window|L=%02d|card=%d"
                                     "|run=v-b|local_ch=%d\n", il, c, lch);
                        free(mirror[0]); free(mirror[1]);
                        return -1;
                    }
                    nchk++;
                }
            }
        }
        fprintf(out, "g6: ssm_conv1d channel gather OK (q|k|v-a|v-b; %d channels)\n",
                nchk);
    }

    /* ---- (2) device pack + readback, only when two P100s are visible ------ */
    {
        int ids[2];
        char names[2][G6_NAME_LEN];
        if (g6_pick_p100(ids, names) != 0) {
            free(mirror[0]); free(mirror[1]);
            fprintf(out, "G6 PACK_PROBE|status=HOST_ONLY|layers=%d"
                         "|note=no two P100s visible: mirror path verified, device"
                         " path NOT exercised\n", nl);
            return 0;
        }
        for (int c = 0; c < 2; c++) {
            if (cudaSetDevice(ids[c]) != cudaSuccess) {
                fprintf(out, "G6_ERR|code=-2|setdev%d\n", c);
                free(mirror[0]); free(mirror[1]);
                return -1;
            }
            void *dev = NULL;
            cudaError_t e = cudaMalloc(&dev, part[c]);
            if (e != cudaSuccess) {
                fprintf(out, "G6_ERR|code=-2|malloc|card=%d|bytes=%zu|%s\n",
                        c, part[c], cudaGetErrorString(e));
                free(mirror[0]); free(mirror[1]);
                return -1;
            }
            g6_cur cur = g6_cur_make((char *)dev, 0, 0);   /* DEVICE mode */
            for (int il = 0; il < nl; il++)
                if (g6_load_layer(m, c, il, &cur, sl[c][il]) != 0) {
                    cudaFree(dev); free(mirror[0]); free(mirror[1]);
                    return -1;
                }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                fprintf(out, "G6_ERR|code=-2|pack-sync|card=%d|%s\n", c,
                        cudaGetErrorString(cudaGetLastError()));
                cudaFree(dev); free(mirror[0]); free(mirror[1]);
                return -1;
            }
            unsigned char *back = (unsigned char *)malloc(part[c]);
            if (!back) { cudaFree(dev); free(mirror[0]); free(mirror[1]); return -1; }
            e = cudaMemcpy(back, dev, part[c], cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) {
                fprintf(out, "G6_ERR|code=-2|readback|card=%d|%s\n", c,
                        cudaGetErrorString(e));
                free(back); cudaFree(dev); free(mirror[0]); free(mirror[1]);
                return -1;
            }
            size_t firstbad = part[c];
            for (size_t i = 0; i < part[c]; i++)
                if (back[i] != mirror[c][i]) { firstbad = i; break; }
            fprintf(out, "g6: card %d device pack %zu B (%.1f MiB): %s%s\n",
                    c, part[c], (double)part[c] / MiB,
                    firstbad == part[c] ? "IDENTICAL to the host mirror" : "MISMATCH",
                    firstbad == part[c] ? "" : " at first differing byte below");
            if (firstbad != part[c]) {
                fprintf(out, "G6_ERR|code=-3|device-mismatch|card=%d|offset=%zu\n",
                        c, firstbad);
                free(back); cudaFree(dev); free(mirror[0]); free(mirror[1]);
                return -1;
            }
            free(back);
            cudaFree(dev);
        }
    }

    free(mirror[0]);
    free(mirror[1]);
    fprintf(out, "G6 PACK_PROBE|status=PASS|layers=%d|device_pack=verified"
                 "|expert_map=ok|qkv_window=ok\n", nl);
    fflush(out);
    return 0;
}

/* G11 --time-account: defined next to the timeline code (s8), declared here
 * because the model's event pools are created in open() and released in close(),
 * i.e. their lifetime is the model's lifetime, and open() comes first. */
static int  ta_alloc(orn_gpu2_model *g, int nl);
static void ta_free(orn_gpu2_model *g);
static void ta_summary(orn_gpu2_model *g);
static void ta_group_init(orn_gpu2_model *g);

/* G29: ORNITH_EMB_PINNED=1 stages the one token_embd row of a token in our own
 * pinned buffer before the blocking H2D copy.  It is OFF BY DEFAULT (G30):
 * measured dev 0.560 ms pinned vs 0.533 ms pageable per token (+5.1%, inside
 * the noise band) -- zero gain, so the shipping path stays the pre-G29 one, the
 * pageable mmap row copied by the same blocking cudaMemcpy (79.5 tok/s).
 * Read once and printed (G29_EMB) so the log states the path actually used. */
static int g6_emb_pin_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("ORNITH_EMB_PINNED");
        v = (s && s[0] == '1') ? 1 : 0;   /* G30: off unless asked for */
    }
    return v;
}

orn_gpu2_model *orn_gpu2_open(const ornith_model *m, const orn_gpu2_opt *o)
{
    if (!m) return NULL;
    orn_gpu2_opt opt;
    if (o) opt = *o; else orn_gpu2_opt_init(&opt);
    if (opt.rpw <= 0) opt.rpw = 8;
    if (opt.n_ctx <= 0) opt.n_ctx = 512;

    const ornith_hparams *hp = &m->hp;
    if (g6_chk_hparams(hp) != 0) return NULL;
    {
        int probe_ids[2];
        char probe_names[2][G6_NAME_LEN];
        if (g6_pick_p100(probe_ids, probe_names) != 0) {
            fprintf(stderr, "g6: two Tesla P100 are required (see DEVGUARD2 above)\n");
            return NULL;
        }
    }

    orn_gpu2_model *g = (orn_gpu2_model *)calloc(1, sizeof(orn_gpu2_model));
    if (!g) return NULL;
    g->m = m;
    g->hp = *hp;
    g->opt = opt;
    /* G11: 0 off (default), 1 coarse, 2 fine.  ORNITH_TIME_ACCOUNT=N does the
     * same from the environment so an existing command line can be reused. */
    g->ta_on = opt.time_account;
    {
        const char *s = getenv("ORNITH_TIME_ACCOUNT");
        if (s && s[0]) {
            const int v = atoi(s);
            if (v >= 0 && v <= 2 && g->ta_on == 0) g->ta_on = v;
        }
    }
    if (g->ta_on < 0 || g->ta_on > 2) g->ta_on = 0;
    g->hd = hp->head_dim;
    g->n_head_c = hp->n_head / 2;
    g->n_kv_c = hp->n_head_kv / 2;          /* 1 */
    g->nk_c = hp->ssm_k_heads / 2;          /* 8 */
    g->nv_c = hp->ssm_v_heads / 2;          /* 16 */
    g->ssm_hd = hp->ssm_head_dim;
    g->nex_c = hp->n_expert / 2;
    g->nv_half = hp->n_vocab / 2;
    if (g->n_kv_c < 1) { fprintf(stderr, "g6: n_head_kv=%d cannot split\n", hp->n_head_kv); free(g); return NULL; }

    int ids[2];
    char names[2][G6_NAME_LEN];
    if (g6_pick_p100(ids, names) != 0) { free(g); return NULL; }
    for (int c = 0; c < 2; c++) {
        g->d[c].id = ids[c];
        snprintf(g->d[c].name, sizeof(g->d[c].name), "%s", names[c]);
    }

    const int ne = hp->n_embd;
    const int nv = hp->n_vocab;
    const float eps = (float)hp->rms_eps;

    /* ---- pass 1: sizes (dry), pass 2: fill ------------------------------ */
    for (int c = 0; c < 2; c++) {
        g6_cur cur = g6_cur_make(NULL, 1, 0);   /* dry: offsets only, no copy */
        for (int il = 0; il < hp->n_layer; il++)
            if (g6_load_layer(m, c, il, &cur, g->d[c].sl[il]) != 0) {
                fprintf(stderr, "G6_ERR|code=-3|plan-failed|L=%02d|card=%d\n", il, c);
                free(g);
                return NULL;
            }
        g->d[c].arena_bytes = cur.off;
    }

    /* ---- device allocations -------------------------------------------- */
    const double t_alloc = g6_now();
    int ok = 1;
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) { free(g); return NULL; }
        if (cudaMalloc(&dc->arena, dc->arena_bytes) != cudaSuccess) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            fprintf(stderr, "g6: card %d: cudaMalloc(%.1f MiB) failed (%s), free=%.1f MiB\n",
                    c, (double)dc->arena_bytes / 1048576.0,
                    cudaGetErrorString(cudaGetLastError()), (double)fb / 1048576.0);
            ok = 0;
            break;
        }
        dc->vram += dc->arena_bytes;

        const size_t act = sizeof(float) * (size_t)ne;
        int smo = ne;
        if (hp->n_ff_exp > smo) smo = hp->n_ff_exp;
        if (hp->n_ff_shexp > smo) smo = hp->n_ff_shexp;
        if (hp->n_expert > smo) smo = hp->n_expert;
        const size_t smo_b = sizeof(float) * (size_t)smo;
        /* G8: 2x the batched-swiglu ceiling.  The experts need nslab*nrows =
         * 4*512 = 2048 floats, i.e. EXACTLY smo -- zero slack, so one extra
         * slab or an alignment rounding would scribble into the next buffer.
         * 8 KB of defence against a class of bug that has already cost a
         * window. */
        const size_t smo2_b = 2 * smo_b;
        ok &= (cudaMalloc(&dc->x, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->att, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->pn, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->part, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->fn, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->ma, smo2_b) == cudaSuccess);
        ok &= (cudaMalloc(&dc->mb, smo2_b) == cudaSuccess);
        ok &= (cudaMalloc(&dc->mc, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->msg, sizeof(float)) == cudaSuccess);
        ok &= (cudaMalloc(&dc->midx, sizeof(int32_t) * 32) == cudaSuccess);
        ok &= (cudaMalloc(&dc->mwsel, sizeof(float) * 32) == cudaSuccess);
        ok &= (cudaMalloc(&dc->mlogits, sizeof(float) * (size_t)hp->n_expert) == cudaSuccess);
        ok &= (cudaMalloc(&dc->d_lo, sizeof(int) * (size_t)MFL_MAX_SLAB) == cudaSuccess);
        ok &= (cudaMalloc(&dc->d_w, sizeof(float) * (size_t)MFL_MAX_SLAB) == cudaSuccess);
        ok &= (cudaMalloc(&dc->d_cnt, sizeof(int)) == cudaSuccess);
        ok &= (cudaMalloc(&dc->dslot, sizeof(float) * (size_t)MFL_MAX_SLAB * act / sizeof(float)) == cudaSuccess);
        ok &= (cudaMalloc(&dc->p2, act) == cudaSuccess);
        ok &= (cudaMalloc(&dc->d_lmout, sizeof(float) * (size_t)g->nv_half) == cudaSuccess);
        dc->vram += 4 * act + 2 * smo2_b + act + sizeof(float) * 2 +
                    sizeof(int32_t) * 32 + sizeof(float) * 32 +
                    sizeof(float) * (size_t)hp->n_expert +
                    sizeof(float) * (size_t)g->nv_half;

        /* LM head: this card's half of the vocabulary, Q6_K rows */
        const ornith_tensor *tout = m->output;
        if (g6_chk_mat(tout, ne, nv, 0, "output.weight", -1) != 0) { ok = 0; break; }
        const size_t lm_rb = g6_row_bytes((int)tout->type, ne);
        const size_t lm_b  = (size_t)g->nv_half * lm_rb;
        ok &= (cudaMalloc(&dc->d_lmhead, lm_b) == cudaSuccess);
        dc->vram += lm_b;

        /* one quantized embedding row (the table itself stays in the mmap) */
        const ornith_tensor *te = m->token_embd;
        const size_t erb = te ? g6_row_bytes((int)te->type, ne) : 0;
        if (erb == 0) { fprintf(stderr, "g6: unsupported token_embd type\n"); ok = 0; break; }
        ok &= (cudaMalloc(&dc->d_emb_row, erb) == cudaSuccess);
        dc->vram += erb;
        /* G29: pinned host landing pad for the one row read per token.  The
         * H2D copy itself STAYS a blocking cudaMemcpy in g6_embed - that
         * call is the per-token cross-card barrier (G28: making it async
         * deadlocks G7's rseq spin barrier).  Pinned only removes the
         * driver's pageable bounce path (pageable -> staging -> device). */
        {
            const size_t pcap = erb > sizeof(float) * (size_t)ne
                              ? erb : sizeof(float) * (size_t)ne;
            dc->h_emb_pin = NULL;
            dc->h_emb_pin_cap = 0;
            if (g6_emb_pin_on()) {
                if (cudaHostAlloc(&dc->h_emb_pin, pcap, cudaHostAllocDefault) == cudaSuccess)
                    dc->h_emb_pin_cap = pcap;
                else
                    dc->h_emb_pin = NULL;  /* fall back to pageable, not fatal */
            }
            if (c == 0)
                fprintf(stderr, "G29_EMB|pinned=%d|default=0(off)|cap=%zu|src=%s|from=%s\n",
                        g6_emb_pin_on(), dc->h_emb_pin_cap,
                        (g6_emb_pin_on() && dc->h_emb_pin) ? "pinned" : "pageable",
                        getenv("ORNITH_EMB_PINNED") ? "env" : "default");
        }

        /* output_norm: 8 KiB F32, replicated on both cards */
        if (g6_chk_vec(m->output_norm, ne, "output_norm", -1) != 0) { ok = 0; break; }
        ok &= (cudaMalloc(&dc->d_outnorm, sizeof(float) * (size_t)ne) == cudaSuccess);
        dc->vram += sizeof(float) * (size_t)ne;
        if (cudaMemcpy(dc->d_outnorm, m->output_norm->data,
                       (size_t)m->output_norm->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            fprintf(stderr, "g6: card %d output_norm upload failed\n", c);
            ok = 0;
            break;
        }

        /* delta-net recurrent state, one region per card: 16 v heads */
        int n_dn = 0;
        for (int il = 0; il < hp->n_layer; il++) {
            if (!g6_is_full_attn(il)) dc->dn_slot[il] = n_dn++;
            else                      dc->dn_slot[il] = -1;
        }
        dc->dn_cfg.n_embd   = ne;
        dc->dn_cfg.k_heads  = g->nk_c;
        dc->dn_cfg.v_heads  = g->nv_c;
        dc->dn_cfg.head_dim = g->ssm_hd;
        dc->dn_cfg.conv_k   = hp->ssm_conv_kernel;
        dc->dn_cfg.eps      = eps;

        const int conv_dim_c = 2 * g->nk_c * g->ssm_hd + g->nv_c * g->ssm_hd;
        const size_t st_b = sizeof(float) * (size_t)g->nv_c * (size_t)g->ssm_hd *
                            (size_t)g->ssm_hd * (size_t)n_dn;
        const size_t cv_b = sizeof(float) * (size_t)(hp->ssm_conv_kernel - 1) *
                            (size_t)conv_dim_c * (size_t)n_dn;
        const size_t sc_b = sizeof(float) * orn_deltanet_scratch_floats(&dc->dn_cfg);
        ok &= (cudaMalloc(&dc->dn_state, st_b) == cudaSuccess);
        ok &= (cudaMalloc(&dc->dn_conv, cv_b) == cudaSuccess);
        ok &= (cudaMalloc(&dc->dn_scratch, sc_b) == cudaSuccess);
        dc->vram += st_b + cv_b + sc_b;
        cudaMemset(dc->dn_state, 0, st_b);
        cudaMemset(dc->dn_conv, 0, cv_b);

        /* KV cache: this card owns 1 of the 2 KV heads, so K/V never cross */
        dc->kv = orn_kv_new(hp->n_layer, opt.n_ctx, g->n_kv_c, g->hd,
                            opt.kv_f16 ? ORN_KV_F16 : ORN_KV_F32);
        dc->ws = orn_attn_ws_new(opt.n_ctx, g->n_head_c, g->n_kv_c, g->hd, ne);
        if (!dc->kv || !dc->ws) { fprintf(stderr, "g6: card %d kv/ws alloc failed\n", c); ok = 0; break; }
        dc->vram += (size_t)hp->n_layer * (size_t)opt.n_ctx *
                    (size_t)(2 * g->n_kv_c * g->hd) * (opt.kv_f16 ? 2u : 4u);

        const int half = hp->rope_dim / 2;
        /* G64: with yarn off this branch is the pre-G64 loop verbatim. */
        if (orn_rope_yarn_init(hp->rope_dim, hp->rope_freq_base)) {
            orn_rope_yarn_inv_freq(g->inv_freq, half, hp->rope_freq_base);
        } else {
            for (int j = 0; j < half && j < 64; j++)
                g->inv_freq[j] = (float)pow(hp->rope_freq_base, -(double)j / (double)half);
        }
        if (c == 0) {
            char rb[256];
            orn_rope_yarn_report(rb, (int)sizeof(rb));
            fprintf(stderr, "%s\n", rb);
        }
        if (orn_attn_ws_set_inv_freq(dc->ws, g->inv_freq, hp->rope_dim) != 0) {
            fprintf(stderr, "g6: card %d inv_freq upload failed\n", c);
            ok = 0;
            break;
        }
        if (!ok) break;
    }
    if (!ok) {
        fprintf(stderr, "g6: device allocation failed\n");
        orn_gpu2_close(g);
        return NULL;
    }

    /* ---- pass 2: the residency copy (one time, ~10.7 GB per card) ------- */
    for (int c = 0; c < 2; c++) {
        if (g6_use(g, c) != 0) { orn_gpu2_close(g); return NULL; }
        g6_cur cur = g6_cur_make((char *)g->d[c].arena, 0, 0);  /* DEVICE arena */
        for (int il = 0; il < hp->n_layer; il++)
            if (g6_load_layer(m, c, il, &cur, g->d[c].sl[il]) != 0) {
                orn_gpu2_close(g);
                return NULL;
            }
        if (cur.off != g->d[c].arena_bytes) {
            fprintf(stderr, "g6: card %d plan drift: pass1=%zu pass2=%zu\n",
                    c, g->d[c].arena_bytes, cur.off);
            orn_gpu2_close(g);
            return NULL;
        }
        /* LM head half + the two reductions' staging are per card too */
        const ornith_tensor *tout = m->output;
        const size_t lm_rb = g6_row_bytes((int)tout->type, ne);
        const cudaError_t e = cudaMemcpy(g->d[c].d_lmhead,
                                         (const char *)tout->data +
                                             (size_t)c * (size_t)g->nv_half * lm_rb,
                                         (size_t)g->nv_half * lm_rb,
                                         cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            fprintf(stderr, "g6: card %d LM head copy: %s\n", c, cudaGetErrorString(e));
            orn_gpu2_close(g);
            return NULL;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            fprintf(stderr, "g6: card %d residency sync: %s\n", c,
                    cudaGetErrorString(cudaGetLastError()));
            orn_gpu2_close(g);
            return NULL;
        }
    }
    g6_pack_stats_report();   /* G52: prints only with ORNITH_PACK_VERIFY=1 */
    const double t_load = g6_now() - t_alloc;

    /* ---- pinned staging for the cross-card reductions ------------------- */
    if (cudaMallocHost((void **)&g->pin0, sizeof(float) * (size_t)ne) != cudaSuccess ||
        cudaMallocHost((void **)&g->pin1, sizeof(float) * (size_t)ne) != cudaSuccess ||
        cudaMallocHost((void **)&g->pinS, sizeof(float) * (size_t)ne) != cudaSuccess ||
        cudaMallocHost((void **)&g->pin_idx, sizeof(int32_t) * 32) != cudaSuccess ||
        cudaMallocHost((void **)&g->pin_wsel, sizeof(float) * 32) != cudaSuccess) {
        fprintf(stderr, "g6: pinned staging alloc failed (need %d B pin)\n",
                (int)(3 * sizeof(float) * (size_t)ne + 32 * 8));
        orn_gpu2_close(g);
        return NULL;
    }

    /* ---- G31-B: pinned landing pad + per-card completion event ------------ */
    /* ORNITH_SAMPLE_ASYNC is read HERE, immediately before the pad is sized, and
     * not in the G7 env block further down -- that block runs AFTER this
     * allocation, so parsing it there would size the pad off a still-zero field.
     * Default ON; =0 is the rollback switch and restores the pre-G31 blocking
     * cudaMemcpy (which re-supplies the alignment implicitly too -- either way
     * the explicit alignment of step A is still called). */
    {
        const char *sa = getenv("ORNITH_SAMPLE_ASYNC");
        const char *ht = getenv("ORNITH_HOST_TAIL");
        const char *sp = getenv("ORNITH_HOST_SPIN");
        g->spin_on = (sp && sp[0] == '1') ? 1 : 0;
        { const char *rv = getenv("ORNITH_ALIGN_REV");
          g->align_rev = (rv && rv[0] == '1') ? 1 : 0; }
        { const char *pg = getenv("ORNITH_PING");
          g->ping_on = (pg && pg[0] == '1') ? 1 : 0; }
        { const char *ip = getenv("ORNITH_ISSUE_PROBE");
          g->issue_probe = (ip && ip[0]) ? atoi(ip) : 0;
          if (g->issue_probe < 0) g->issue_probe = 0;
          if (g->issue_probe > 2000) g->issue_probe = 2000; }
        g->aseq = 0; g->spin_warn = 0;
        g->sample_async = (sa && sa[0] == '0') ? 0 : 1;
        g->sample_ev_n  = 0;
        g->ht_on = (ht && ht[0] == '1') ? 1 : 0;
        if (g->ht_on)
            fprintf(stderr, "G31_HOSTTAIL|enabled=1|source=clock_gettime|"
                            "cuda_calls_added=0|default=0\n");
    }
    if (g->sample_async) {
        const size_t lb = sizeof(float) * (size_t)g->hp.n_vocab;
        if (cudaMallocHost((void **)&g->h_logits_pin, lb) != cudaSuccess) {
            fprintf(stderr, "g6: logits pinned pad alloc failed (need %zu B)\n", lb);
            orn_gpu2_close(g);
            return NULL;
        }
        for (int c = 0; c < 2; c++) {
            if (cudaSetDevice(g->d[c].id) != cudaSuccess) {
                fprintf(stderr, "g6: logits pad setdev%d failed\n", c);
                orn_gpu2_close(g);
                return NULL;
            }
            if (cudaEventCreateWithFlags(&g->sample_ev[c], cudaEventDisableTiming)
                != cudaSuccess) {
                fprintf(stderr, "g6: logits pad event%d create failed\n", c);
                orn_gpu2_close(g);
                return NULL;
            }
            g->sample_ev_n++;
        }
        if (g->ping_on) {
            if (cudaMallocHost((void **)&g->h_ping, 8 * sizeof(float)) != cudaSuccess) {
                fprintf(stderr, "g6: ping staging alloc failed\n");
                orn_gpu2_close(g);
                return NULL;
            }
            fprintf(stderr, "G31_PING|enabled=1|bytes=4|when=after_embed|"
                            "waits=0|cost=overlapped\n");
        }
        if (g->spin_on) {
            /* 64 ints = 256 B: the two flags are 128 B apart so the two cards'
             * completion writes never land in the same cache line. */
            if (cudaHostAlloc((void **)&g->hseq, 64 * sizeof(int),
                              cudaHostAllocMapped) != cudaSuccess) {
                fprintf(stderr, "g6: mapped completion flag alloc failed\n");
                orn_gpu2_close(g);
                return NULL;
            }
            for (int i = 0; i < 64; i++) g->hseq[i] = 0;
            for (int c = 0; c < 2; c++) {
                if (cudaSetDevice(g->d[c].id) != cudaSuccess ||
                    cudaHostGetDevicePointer((void **)&g->hseqdev[c], g->hseq, 0)
                        != cudaSuccess) {
                    fprintf(stderr, "g6: mapped completion flag on card %d failed\n", c);
                    orn_gpu2_close(g);
                    return NULL;
                }
            }
            fprintf(stderr, "G31_SPIN|enabled=1|default=0|from=%s|bound_ms=200|"
                            "fallback=cudaDeviceSynchronize|wait=volatile_load\n",
                    (getenv("ORNITH_HOST_SPIN") && getenv("ORNITH_HOST_SPIN")[0])
                        ? "env" : "default");
        }
        fprintf(stderr, "G31_SAMPLE|async=1|default=1|from=%s|pinned=yes|bytes=%zu|"
                        "copies=2|wait=token_align|check=eventquery\n",
                (getenv("ORNITH_SAMPLE_ASYNC") && getenv("ORNITH_SAMPLE_ASYNC")[0])
                    ? "env" : "default", lb);
    } else {
        fprintf(stderr, "G31_SAMPLE|async=0|default=1|from=env|pinned=no|"
                        "copies=2|wait=blocking_memcpy\n");
    }

    /* ---- G7: mapped host staging for the device-side reduction ---------- */
    {
        const char *m = getenv("G7_MODE");
        /* DEFAULT IS NOW THE DEVICE-SIDE BARRIER (2).  G7's probe measured
         *   host bounce = 18.85 us/reduce, zero-copy = 23.19 us/reduce
         * on a GPU with NOTHING QUEUED, and made the bounce the default on that
         * basis.  That is the wrong question: in the engine a reduction is the
         * TAIL of a layer, so the bounce's cudaDeviceSynchronize() is charged the
         * whole layer.  --time-account=2 says the bounce really costs
         * 20.773 ms/token over 80 reductions = 260 us each, 14.852 ms of which
         * is the host parked in the drain.  The spin form moves that wait onto
         * the GPU (where the peer's arrival is what gates it anyway) and lets the
         * host issue the entire token before it syncs once, on the logits D2H.
         * G7_MODE=1 keeps the old bounce for an A/B window. */
        g->rmode = (m && m[0]) ? atoi(m) : 2;    /* default: device-side barrier */
        if (g->rmode != 2) g->rmode = 1;
        g->rseq = 0;
        g->rtrace = 0;
        if ((m = getenv("ORNITH_REDUCE_TRACE")) && m[0] == '1') g->rtrace = 1;

        /* G31-A: default ON.  The switch exists so the account can show what
         * the explicit alignment costs, not so it can be left off. */
        m = getenv("ORNITH_TOKEN_ALIGN");
        g->align_on = (m && m[0] == '0') ? 0 : 1;
        g->n_align  = 0;
        fprintf(stderr, "G31_ALIGN|enabled=%d|default=1|from=%s|"
                        "where=end_of_token|drains=2|reason=G7_rseq_rendezvous\n",
                g->align_on, (m && m[0]) ? "env" : "default");

        /* G31-H: segmented sampling switches (default: every segment, every
         * layer == exactly today's behaviour). */
        ta_group_init(g);
        if (g->rmode == 2) {
            void *mb = NULL, *fb = NULL, *tb = NULL;
            int dev_ok = 1;
            for (int c = 0; c < 2; c++) {
                int canmap = 0;
                if (cudaSetDevice(g->d[c].id) != cudaSuccess ||
                    cudaDeviceGetAttribute(&canmap, cudaDevAttrCanMapHostMemory,
                                           g->d[c].id) != cudaSuccess || !canmap) {
                    g->rmode = 1;                /* no mapped memory -> bounce */
                    dev_ok = 0;
                    fprintf(stderr, "g6: card %d cannot map host memory, "
                                    "reduction falls back to host bounce\n", c);
                    break;
                }
            }
            if (dev_ok) {
                if (cudaHostAlloc(&mb, 4 * sizeof(float) * (size_t)ne,
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostAlloc(&fb, 2 * sizeof(int),
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostAlloc(&tb, 2 * sizeof(int),
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    fprintf(stderr, "g6: G7 mapped staging alloc failed (%zu B)\n",
                            (size_t)4 * sizeof(float) * (size_t)ne);
                    g->rmode = 1;
                } else {
                    g->mapbuf = (float *)mb;
                    g->mapflag = (int *)fb;
                    g->maptmo = (int *)tb;
                    g->mapflag[0] = g->mapflag[1] = 0;
                    g->maptmo[0] = g->maptmo[1] = 0;
                    memset(g->mapbuf, 0, 4 * sizeof(float) * (size_t)ne);
                    for (int c = 0; c < 2; c++) {
                        if (cudaSetDevice(g->d[c].id) != cudaSuccess ||
                            cudaHostGetDevicePointer(&g->mapdev[c], mb, 0) != cudaSuccess ||
                            cudaHostGetDevicePointer((void **)&g->mapflagdev[c], fb, 0) != cudaSuccess ||
                            cudaHostGetDevicePointer((void **)&g->maptmodev[c], tb, 0) != cudaSuccess) {
                            fprintf(stderr, "g6: card %d cudaHostGetDevicePointer failed\n", c);
                            g->rmode = 1;
                            break;
                        }
                    }
                }
            }
            if (g->rmode == 2)
                fprintf(stderr, "g6: G7 reduction = device-side zero-copy spin "
                                "(%zu B mapped, DOUBLE buffered)\n",
                        (size_t)4 * sizeof(float) * (size_t)ne);
        }
        if (g->rmode == 1)
            fprintf(stderr, "g6: G7 reduction = host bounce (G6 path, G7_MODE=1)\n");
    }

    /* ---- host side dump buffers ----------------------------------------- */
    if (opt.dump_dir && opt.dump_dir[0]) {
        struct stat st;
        if (stat(opt.dump_dir, &st) != 0 && mkdir(opt.dump_dir, 0777) != 0) {
            fprintf(stderr, "G6_ERR|code=-3|dump-dir=%s|mkdir failed\n", opt.dump_dir);
            orn_gpu2_close(g);
            return NULL;
        }
        snprintf(g->dump_dir, sizeof(g->dump_dir), "%s", opt.dump_dir);
        g->h_scr  = (float *)calloc((size_t)ne, sizeof(float));
        g->h_prev = (float *)calloc((size_t)ne, sizeof(float));
        g->h_att  = (float *)calloc((size_t)ne, sizeof(float));
        g->h_moe  = (float *)calloc((size_t)ne, sizeof(float));
        if (!g->h_scr || !g->h_prev || !g->h_att || !g->h_moe) {
            fprintf(stderr, "G6_ERR|code=-3|dump host buffers: alloc failed\n");
            orn_gpu2_close(g);
            return NULL;
        }
        g->dump_on = 1;
        g->dump_rows = 0;
        fprintf(stderr, "g6: dump -> %s (one row per tag PER TOKEN; pair it with"
                        " `ornith-run --dump-all-tokens`)\n", g->dump_dir);
    }

    /* G39: --kv-f16 is an explicit opt-in and NOT bit-exact.  Say so on every
     * run, next to the geometry line, so a copied command line can never be
     * mistaken for the fp32 default.  The acceptance tool is bin/kvqual. */
    if (opt.kv_f16)
        fprintf(stderr, "KV|f16|ctx=%d|note=not bitexact; see bin/kvqual\n",
                opt.n_ctx);

    fprintf(stderr,
            "g6: open ok  layers=%d ctx=%d per-card: weights=%.1f MiB "
            "vram~%.1f MiB | split=EP2(experts %d/card) + TP2(heads %d/%d, "
            "ssm %d/%d, vocab %d) | load=%.1f s | P2P=off\n",
            hp->n_layer, opt.n_ctx,
            (double)g->d[0].arena_bytes / 1048576.0, (double)g->d[0].vram / 1048576.0,
            g->nex_c, g->n_head_c, g->n_kv_c, g->nk_c, g->nv_c, g->nv_half,
            t_load);
    for (int c = 0; c < 2; c++) {
        size_t fb = 0, tb = 0;
        cudaSetDevice(g->d[c].id);
        cudaMemGetInfo(&fb, &tb);
        fprintf(stderr, "g6: card %d (%s) vram~%.1f MiB  cudaMemGetInfo free=%.1f MiB "
                        "total=%.1f MiB  => used=%.1f MiB\n",
                c, g->d[c].name, (double)g->d[c].vram / 1048576.0,
                (double)fb / 1048576.0, (double)tb / 1048576.0,
                (double)(tb - fb) / 1048576.0);
    }
    cudaSetDevice(g->d[0].id);
    if (opt.verbose) {
        for (int il = 0; il < hp->n_layer; il++) {
            fprintf(stderr, "INFO|g6_plan|L=%02d|type=%s|gate_t=%d up_t=%d down_t=%d"
                            "|T_SH=%d|T_OUT=%d|T_QKV=%d|T_Q=%d\n",
                    il, g6_is_full_attn(il) ? "full_attn" : "deltanet",
                    g->d[0].sl[il][T_GE].type, g->d[0].sl[il][T_UE].type,
                    g->d[0].sl[il][T_DE].type,
                    g->d[0].sl[il][T_DSH].type, g->d[0].sl[il][T_OUT].type,
                    g->d[0].sl[il][T_QKV].type, g->d[0].sl[il][T_WQ].type);
        }
    }

    /* ---- G8: MoE batch knobs + profile event pool ----------------------
     * ORNITH_MOE_FUSED=1 / --moe-fused switch the MoE to the batched GEMVs,
     * ORNITH_MOE_PROFILE=1 / --moe-profile turns the 6-bucket breakdown on.
     * The rows-per-warp knobs of the batched kernels are pure occupancy dials
     * (a row's arithmetic does not depend on them), exposed so the window can
     * sweep them without a rebuild. */
    g->mfl_gu_r = 2;
    g->mfl_down_r = 4;   /* G27: paired with MOE_X_WPB=2 -> 79.7 vs 77.4 */
    {
        const char *s;
        if ((s = getenv("ORNITH_MOE_R_GU")) && s[0]) g->mfl_gu_r = atoi(s);
        if ((s = getenv("ORNITH_MOE_R_DOWN")) && s[0]) g->mfl_down_r = atoi(s);
        if (!g->opt.moe_fused && (s = getenv("ORNITH_MOE_FUSED")) && s[0] == '1')
            g->opt.moe_fused = 1;
        if (!g->opt.moe_profile && (s = getenv("ORNITH_MOE_PROFILE")) && s[0] == '1')
            g->opt.moe_profile = 1;
    }
    /* G8b: with the batched path on, the expert selection is derived on the
     * device (each card routes itself from its replicated router weights), so
     * the per-layer blocking readback disappears.  ORNITH_MOE_DEVROUTE=0 puts
     * the host readback back for an A/B. */
    g->devroute = g->opt.moe_fused;
    {
        const char *s = getenv("ORNITH_MOE_DEVROUTE");
        if (s && s[0] == '0') g->devroute = 0;
    }
    /* G13: the legacy per-expert math, but addressed from the device table, so
     * the per-layer readback (one pipeline drain, ~20 ms/token) disappears while
     * the row math stays the g1-verified matvec kernel.  ON by default; set
     * ORNITH_LEGACY_IND=0 for an IMMEDIATE one-command rollback to the old
     * host-driven path, which is kept intact and reachable. */
    g->legacy_ind = 1;                 /* G13: ON -- 32/32 EQUAL, moe 18.3 -> 1.0 ms */
    {
        const char *s = getenv("ORNITH_LEGACY_IND");
        if (s && s[0] == '0') g->legacy_ind = 0;   /* rollback stays reachable */
    }
    /* G13 A/B: --moe-ab runs BOTH paths on the same pn and the same
     * host-derived device table, per layer per card, and prints MOE_AB lines.
     * The token still uses the HOST path result, so an AB run is correct. */
    g->ab_on = 0;
    {
        const char *s = getenv("ORNITH_MOE_AB");
        if (s && s[0] == '1') g->ab_on = 1;
    }    /* G8b self-check: verify (once, on the first two layers) that the device-side
     * slab list equals the host derivation AND that both cards selected the same
     * top-8.  Costs the readback back for 2 layers only; off by default. */
    {
        const char *s = getenv("ORNITH_MOE_DEVROUTE_CHECK");
        g->devcheck = (s && s[0] == '1') ? 1 : 0;
    }
    if (g->opt.moe_profile) {
        /* 4096 pairs per card covers one token with ~6x headroom (the legacy
         * per-expert path records 3 pairs per expert + 4 fixed per layer). */
        g->pp_cap = 4096;
        int ok = 1;
        for (int c = 0; c < 2 && ok; c++) {
            if (cudaSetDevice(g->d[c].id) != cudaSuccess) { ok = 0; break; }
            g->pp_ev[c] = (cudaEvent_t *)calloc((size_t)g->pp_cap * 2, sizeof(cudaEvent_t));
            g->pp_bs[c] = (int *)calloc((size_t)g->pp_cap, sizeof(int));
            if (!g->pp_ev[c] || !g->pp_bs[c]) { ok = 0; break; }
            for (int k = 0; k < g->pp_cap * 2; k++)
                if (cudaEventCreateWithFlags(&g->pp_ev[c][k], cudaEventDefault) != cudaSuccess) {
                    fprintf(stderr, "INFO|g8_moe|profile=DISABLED (cudaEventCreate "
                                    "failed at card %d slot %d)\n", c, k);
                    ok = 0;
                    break;
                }
        }
        g->prof_on = ok ? 1 : 0;
        cudaSetDevice(g->d[0].id);
    }
    /* G11: the --time-account event pools.  A failure here must NOT be fatal:
     * the flag is a microscope, so a driver that refuses ~10 k events prints one
     * line and the model runs unmeasured instead of not at all. */
    if (g->ta_on) {
        if (ta_alloc(g, g->hp.n_layer) != 0) {
            g->ta_on = 0;
            ta_free(g);
            fprintf(stderr, "INFO|g11_ta|time_account=DISABLED|reason=event_pool\n");
        } else {
            fprintf(stderr, "INFO|g11_ta|time_account=%d|cap=%d|events=%d\n",
                    g->ta_on, g->ta_cap, g->ta_cap * 4);
        }
        cudaSetDevice(g->d[0].id);
    }
    fprintf(stderr, "INFO|g8_moe|fused=%d|devroute=%d|legacy_ind=%d|profile=%d|gu_r=%d"
                    "|down_r=%d\n", g->opt.moe_fused, g->devroute, g->legacy_ind,
            g->prof_on, g->mfl_gu_r, g->mfl_down_r);
    /* G15: the sub-segment timeline inside TA_ATTN.  Opt-in through
     * ORNITH_ATTN_PROF=1|2, off by default, and a failure to build the pools is
     * a disabled microscope, never a failed load (same rule as g11_ta). */
    orn_ap_init();
    cudaSetDevice(g->d[0].id);
    fflush(stderr);
    return g;
}

void orn_gpu2_close(orn_gpu2_model *g)
{
    if (!g) return;
    orn_ap_summary();         /* G15: the averaged attn sub-segment table      */
    orn_ap_free();            /* G15: destroy events before the card memsets   */
    ta_summary(g);            /* G11: the averaged time account, if measured  */
    ta_free(g);               /* G11: destroy events BEFORE the card memset
                               * below wipes g->d[c].id (which they need)     */
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (dc->id) cudaSetDevice(dc->id); else cudaSetDevice(0);
        if (dc->ws) { orn_attn_ws_free(dc->ws); dc->ws = NULL; }
        if (dc->kv) { orn_kv_free(dc->kv); dc->kv = NULL; }
        if (dc->arena) cudaFree(dc->arena);
        if (dc->d_lmhead) cudaFree(dc->d_lmhead);
        if (dc->d_lmout) cudaFree(dc->d_lmout);
        if (dc->d_emb_row) cudaFree(dc->d_emb_row);
        if (dc->h_emb_pin) { cudaFreeHost(dc->h_emb_pin); dc->h_emb_pin = NULL; dc->h_emb_pin_cap = 0; }
        if (dc->d_outnorm) cudaFree(dc->d_outnorm);
        if (dc->x) cudaFree(dc->x);
        if (dc->att) cudaFree(dc->att);
        if (dc->pn) cudaFree(dc->pn);
        if (dc->part) cudaFree(dc->part);
        if (dc->fn) cudaFree(dc->fn);
        if (dc->ma) cudaFree(dc->ma);
        if (dc->mb) cudaFree(dc->mb);
        if (dc->mc) cudaFree(dc->mc);
        if (dc->msg) cudaFree(dc->msg);
        if (dc->midx) cudaFree(dc->midx);
        if (dc->mwsel) cudaFree(dc->mwsel);
        if (dc->mlogits) cudaFree(dc->mlogits);
        if (dc->d_lo) cudaFree(dc->d_lo);
        if (dc->d_w) cudaFree(dc->d_w);
        if (dc->d_cnt) cudaFree(dc->d_cnt);
        if (dc->dslot) cudaFree(dc->dslot);
        if (dc->p2) cudaFree(dc->p2);
        if (dc->dn_state) cudaFree(dc->dn_state);
        if (dc->dn_conv) cudaFree(dc->dn_conv);
        if (dc->dn_scratch) cudaFree(dc->dn_scratch);
        memset(dc, 0, sizeof(*dc));
    }
    for (int c = 0; c < 2; c++) {
        if (!g->pp_ev[c]) continue;
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        for (int k = 0; k < g->pp_cap * 2; k++)
            if (g->pp_ev[c][k]) cudaEventDestroy(g->pp_ev[c][k]);
        free(g->pp_ev[c]);
        g->pp_ev[c] = NULL;
        free(g->pp_bs[c]);
        g->pp_bs[c] = NULL;
    }
    if (g->pin0) cudaFreeHost(g->pin0);
    if (g->mapbuf) cudaFreeHost(g->mapbuf);
    if (g->mapflag) cudaFreeHost(g->mapflag);
    if (g->maptmo) cudaFreeHost(g->maptmo);
    if (g->pin1) cudaFreeHost(g->pin1);
    if (g->pinS) cudaFreeHost(g->pinS);
    if (g->pin_idx) cudaFreeHost(g->pin_idx);
    if (g->pin_wsel) cudaFreeHost(g->pin_wsel);
    for (int c = 0; c < g->sample_ev_n && c < 2; c++) {
        cudaSetDevice(g->d[c].id);
        cudaEventDestroy(g->sample_ev[c]);
    }
    if (g->h_logits_pin) { cudaFreeHost(g->h_logits_pin); g->h_logits_pin = NULL; }
    if (g->hseq) { cudaFreeHost(g->hseq); g->hseq = NULL; }
    if (g->h_ping) { cudaFreeHost(g->h_ping); g->h_ping = NULL; }
    free(g->h_scr); free(g->h_prev); free(g->h_att); free(g->h_moe);
    free(g);
}

void   orn_gpu2_last_timing(const orn_gpu2_model *g, orn_gpu2_timing *t)
{
    if (t && g) *t = g->tm;
}
int    orn_gpu2_n_used(const orn_gpu2_model *g) { return g ? g->n_used : -1; }
size_t orn_gpu2_vram_bytes(const orn_gpu2_model *g, int card)
{
    return (g && card >= 0 && card < 2) ? g->d[card].vram : 0;
}
size_t orn_gpu2_weight_bytes(const orn_gpu2_model *g, int card)
{
    return (g && card >= 0 && card < 2) ? g->d[card].arena_bytes : 0;
}
int orn_gpu2_meminfo(int card, size_t *free_b, size_t *total_b)
{
    if (card < 0 || card > 1 || g6_pair[card] < 0) return -1;
    if (cudaSetDevice(g6_pair[card]) != cudaSuccess) return -1;
    return cudaMemGetInfo(free_b, total_b) == cudaSuccess ? 0 : -1;
}
const char *orn_gpu2_last_error(const orn_gpu2_model *g)
{
    return g ? g->last_err : "";
}

/* ============================================================ one GEMV ==== */

static int g6_gemv(orn_gpu2_model *g, const void *W, int type, const float *x,
                   float *y, int nrows, int ncols, const char *tag, int il)
{
    int rc = 0;
    switch (type) {
        case 12: rc = orn_matvec_q4k(W, x, y, nrows, ncols, g->opt.rpw); break;
        case 14: rc = orn_matvec_q6k(W, x, y, nrows, ncols, g->opt.rpw); break;
        case 1:  orn_matvec_f16(W, x, y, nrows, ncols); break;
        case 0:  orn_matvec_f32((const float *)W, x, y, nrows, ncols); break;
        default:
            g6_err(g, -6, "L%02d %s: unsupported ggml type %d", il, tag, type);
            return -1;
    }
    if (rc != 0) {
        g6_err(g, -6, "L%02d %s NOT LAUNCHED: nrows=%d ncols=%d type=%d rc=%d "
                      "(y left untouched -- this is trap 2)", il, tag, nrows, ncols,
               type, rc);
        return -1;
    }
    g->tm.n_gemv++;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g6_err(g, -6, "L%02d %s launch: %s", il, tag, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

/* ====================================================== cross-card reduce ===
 * v = a + b on BOTH cards.  Exactly TWO of these run per layer:
 *   L%02d "dense"  on att   -- TP2 attention/deltanet partial sum
 *   L%02d "moe"    on part  -- EP2 expert + shared-expert partial sum
 * (ORNITH_REDUCE_TRACE=1 prints the pair per layer: caller, payload bytes,
 * direction, and the running call number.)  The two residual adds
 * that follow them are `resid`, NOT reduce -- they used to be billed to this
 * bucket, which is why the old account claimed "n=160 per token" for 80 real
 * reductions and made it look like half of them were redundant.  They are not:
 * 4 markers/layer = 2 reductions + 2 residual adds.
 *
 * WHY THE DEFAULT IS NOW THE DEVICE-SIDE BARRIER (G7_MODE=2).
 * G7's probe measured host bounce at 18.85 us/reduce and the zero-copy spin at
 * 23.19 us, and concluded the bounce was faster.  That comparison is only valid
 * for a GPU with NOTHING QUEUED: the probe timed a standalone reduction.  In
 * the real engine every reduction is a tail of the layer -- the 8 KiB partial
 * it moves does not exist until the layer's last GEMV has retired -- and the
 * bounce's `cudaDeviceSynchronize()` charges the host for the WHOLE layer:
 *   measured (--time-account=2): reduce host0 = 20.773 ms/token, dev0 = 5.921,
 *   i.e. 14.852 ms of the host's time is spent parked in those drains, and the
 *   per-call cost is 20.773/80 ~ 260 us, not 18.85 us.
 * The spin version trades that host stall for one 1-block kernel per card that
 * waits on the peer with clock64().  It costs more device time per call than the
 * probe's 23.19 us only if the peer is already there; when the peer is NOT there
 * (always, in-engine) the bounce would have paid the same wait, but on the CPU,
 * blocking every later launch on the host.  With the barrier in the device the
 * host issues the whole token ahead of the GPUs and syncs once, on the final
 * logits D2H.
 *
 * NUMERICS.  card 0 evaluates `mine + peer`, card 1 evaluates `peer + mine`.
 * IEEE-754 addition is commutative for finite operands, so both land on the same
 * bits the host's `pin0[i] + pin1[i]` produced -- gen_ids cannot move.  The
 * float4 form changes the transaction count, not the per-element arithmetic.
 *
 * No P2P anywhere (red line s7.3): mapped host memory is a host bounce with the
 * bounce moved off the CPU, not a peer access. */

#define G7_SPIN_ABORT_CYCLES 200000000LL   /* ~0.14 s at 1.4 GHz: never expect it */

/* ---------------------------------------------- G31-D: publish-completion flag
 * ONE thread, ONE store.  Runs on the same stream as the asynchronous logits
 * D2H, so it cannot execute until that copy has retired; the inbound fence
 * makes the copy's stores visible before the flag, the outbound fence makes the
 * flag itself visible to the host.  This is the reader/writer pattern of
 * g7_zc_reduce_kernel, with the roles swapped (the GPU publishes, the host
 * spins), and it adds no arithmetic to any existing kernel. */
/* G31-G: launches for the issue-cost probe.  The guard is never true, so this
 * kernel touches nothing -- it exists only to have a launch to time. */
__global__ void g31_nop_kernel(int *sink)
{
    if (blockIdx.x == 0x7ffffff && threadIdx.x == 0) *sink = 1;
}

__global__ void g31_publish_kernel(volatile int *hseq, int slot, int seq)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __threadfence_system();
    hseq[slot] = seq;
    __threadfence_system();
}

/* scalar fallback: any n_embd that is not a multiple of 4, or a misaligned
 * buffer, keeps the original path so this can never silently mis-reduce. */
__global__ void g7_zc_reduce_kernel(float *mine, float *dslice0, float *dslice1,
                                    volatile int *dflag, volatile int *dtmo,
                                    int seq, int card, int ne)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float *dself = (card == 0) ? dslice0 : dslice1;
    float *dpeer = (card == 0) ? dslice1 : dslice0;

    /* 1. publish my 8 KiB into my mapped slice (a host bounce done by the GPU) */
    for (int i = tid; i < ne; i += stride) dself[i] = mine[i];
    __threadfence_system();      /* so the peer may read it once it sees the flag */
    __syncthreads();

    /* 2. publish the flag, then wait for the peer's.  Volatile + threadfence in
     * the loop body: mapped host memory is not coherent with the SM caches, so
     * a plain load can hoist out and spin forever. */
    if (tid == 0) {
        const int peer = 1 - card;
        __threadfence_system();
        dflag[card] = seq;
        const long long t0 = clock64();
        while (dflag[peer] < seq) {
            __threadfence_system();
            if (clock64() - t0 > G7_SPIN_ABORT_CYCLES) { dtmo[card] = 1; break; }
        }
        __threadfence_system();      /* the peer slice is visible from here */
    }
    __syncthreads();

    /* 3. v = mine + peer, in place on both cards (commutative -> bit-identical) */
    for (int i = tid; i < ne; i += stride) mine[i] = mine[i] + dpeer[i];
}

/* vector form: same arithmetic, 4x fewer PCIe transactions on the mapped path.
 * 512 threads cover n_embd = 2048 in ONE round trip each way. */
__global__ void g7_zc_reduce4_kernel(float *mine, float *dslice0, float *dslice1,
                                     volatile int *dflag, volatile int *dtmo,
                                     int seq, int card, int n4)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float4       *dself = (card == 0) ? (float4 *)dslice0 : (float4 *)dslice1;
    const float4 *dpeer = (card == 0) ? (const float4 *)dslice1
                                      : (const float4 *)dslice0;
    float4 *self = (float4 *)mine;

    for (int i = tid; i < n4; i += stride) dself[i] = self[i];
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const int peer = 1 - card;
        __threadfence_system();
        dflag[card] = seq;
        const long long t0 = clock64();
        while (dflag[peer] < seq) {
            __threadfence_system();
            if (clock64() - t0 > G7_SPIN_ABORT_CYCLES) { dtmo[card] = 1; break; }
        }
        __threadfence_system();
    }
    __syncthreads();

    /* elementwise, in the same order and precision as the scalar path */
    for (int i = tid; i < n4; i += stride) {
        const float4 p = dpeer[i];
        float4 m = self[i];
        m.x += p.x; m.y += p.y; m.z += p.z; m.w += p.w;
        self[i] = m;
    }
}

static int g6_reduce(orn_gpu2_model *g, int il, const char *what, int use_part)
{
    const int ne = g->hp.n_embd;
    g6_card *a = &g->d[0], *b = &g->d[1];
    float *pa = use_part ? a->part : a->att;
    float *pb = use_part ? b->part : b->att;
    cudaError_t e;

    g->tm.n_reduce++;
    g->tm.reduce_kib += 4.0 * (double)ne * sizeof(float) / 1024.0;

    /* ORNITH_REDUCE_TRACE=1: one line per reduction so the count can be
     * audited from the engine instead of inferred from a total. */
    if (g->rtrace) {
        fprintf(stderr, "REDUCE_TRACE|L=%02d|call=%ld|what=%s|buf=%s|bytes=%zu|"
                        "dir=bidir|mode=%s\n",
                il, g->tm.n_reduce, what, use_part ? "part" : "att",
                sizeof(float) * (size_t)ne, g->rmode == 2 ? "device-spin" : "bounce");
        fflush(stderr);
    }

    /* ---------------- G7: device-side zero-copy spin barrier ------------- */
    if (g->rmode == 2) {
        const double t0 = g6_now();
        const int seq = ++g->rseq;
        if (g->maptmo[0] || g->maptmo[1]) {
            g6_err(g, -9, "L%02d %s: peer spin timed out earlier", il, what);
            return -1;
        }
        /* DOUBLE BUFFER, and it is a correctness requirement, not tuning.
         * The peer breaks its spin as soon as it sees my flag -- i.e. it can
         * still be READING the slice I published when my NEXT reduction starts
         * publishing.  With a single buffer that is a torn read; with two, a
         * reduction that reuses buffer b can only start after its owner has
         * already published flag >= seq+1, which its peer publishes only after
         * ITS seq kernel retired -- and that kernel is what read buffer b.
         * (+1 because the peer's slice index is (1 - card).) */
        const int   slot = (seq & 1) * 2;         /* 0 or 2; slices per card = 1 */
        float *da = (float *)g->mapdev[0] + (size_t)slot * (size_t)ne;
        float *db = (float *)g->mapdev[1] + (size_t)slot * (size_t)ne;
        const int n4   = ne >> 2;
        const int vec  = (ne == n4 * 4) &&
                         ((((uintptr_t)pa | (uintptr_t)pb) & 15u) == 0) &&
                         ((((uintptr_t)da | (uintptr_t)db) & 15u) == 0);
        if (cudaSetDevice(a->id) != cudaSuccess) { g6_err(g, -9, "setdev0"); return -1; }
        if (vec)
            g7_zc_reduce4_kernel<<<1, 512>>>(pa, da, da + ne,
                                             g->mapflagdev[0], g->maptmodev[0],
                                             seq, 0, n4);
        else
            g7_zc_reduce_kernel<<<1, 1024>>>(pa, da, da + ne,
                                             g->mapflagdev[0], g->maptmodev[0],
                                             seq, 0, ne);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            g6_err(g, -9, "L%02d %s zc card0: %s", il, what, cudaGetErrorString(e));
            return -1;
        }
        if (cudaSetDevice(b->id) != cudaSuccess) { g6_err(g, -9, "setdev1"); return -1; }
        if (vec)
            g7_zc_reduce4_kernel<<<1, 512>>>(pb, db, db + ne,
                                             g->mapflagdev[1], g->maptmodev[1],
                                             seq, 1, n4);
        else
            g7_zc_reduce_kernel<<<1, 1024>>>(pb, db, db + ne,
                                             g->mapflagdev[1], g->maptmodev[1],
                                             seq, 1, ne);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            g6_err(g, -9, "L%02d %s zc card1: %s", il, what, cudaGetErrorString(e));
            return -1;
        }
        g->tm.sync_ms += (g6_now() - t0) * 1e3;   /* issue cost only, 2 launches */
        return 0;
    }

    /* ---------------- G6: pinned host bounce (unchanged) ----------------- */
    /* Drain both cards BEFORE the clock starts.  A reduce is a full barrier
     * whatever we do, so this costs nothing extra -- but without it the timer
     * charges the whole dense+MoE compute of the layer to "sync". */
    if (cudaSetDevice(a->id) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        g6_err(g, -9, "L%02d %s pre-sync card0: %s", il, what,
               cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (cudaSetDevice(b->id) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        g6_err(g, -9, "L%02d %s pre-sync card1: %s", il, what,
               cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    const double t0 = g6_now();

    if (cudaSetDevice(a->id) != cudaSuccess) { g6_err(g, -9, "setdev0"); return -1; }
    e = cudaMemcpyAsync(g->pin0, pa, sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost, 0);
    if (e != cudaSuccess) {
        g6_err(g, -9, "L%02d %s D2H card0: %s", il, what, cudaGetErrorString(e));
        return -1;
    }
    if (cudaSetDevice(b->id) != cudaSuccess) { g6_err(g, -9, "setdev1"); return -1; }
    e = cudaMemcpyAsync(g->pin1, pb, sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost, 0);
    if (e != cudaSuccess) {
        g6_err(g, -9, "L%02d %s D2H card1: %s", il, what, cudaGetErrorString(e));
        return -1;
    }
    /* the two D2H were issued on two devices' default streams, so they overlap;
     * one sync per device is all this needs. */
    if (cudaDeviceSynchronize() != cudaSuccess) {
        g6_err(g, -9, "L%02d %s sync card1: %s", il, what,
               cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (cudaSetDevice(a->id) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        g6_err(g, -9, "L%02d %s sync card0: %s", il, what,
               cudaGetErrorString(cudaGetLastError()));
        return -1;
    }

    for (int i = 0; i < ne; i++) g->pinS[i] = g->pin0[i] + g->pin1[i];

    e = cudaMemcpyAsync(pa, g->pinS, sizeof(float) * (size_t)ne, cudaMemcpyHostToDevice, 0);
    if (e != cudaSuccess) {
        g6_err(g, -9, "L%02d %s H2D card0: %s", il, what, cudaGetErrorString(e));
        return -1;
    }
    if (cudaSetDevice(b->id) != cudaSuccess) { g6_err(g, -9, "setdev1"); return -1; }
    e = cudaMemcpyAsync(pb, g->pinS, sizeof(float) * (size_t)ne, cudaMemcpyHostToDevice, 0);
    if (e != cudaSuccess) {
        g6_err(g, -9, "L%02d %s H2D card1: %s", il, what, cudaGetErrorString(e));
        return -1;
    }
    g->tm.sync_ms += (g6_now() - t0) * 1e3;
    return 0;
}


/* ================================= G31-A: the two-card alignment ==========
 * WHAT THIS IS.  Once per token, both cards' work queues have to be brought
 * back into step before the host may issue the next token.  Until G31 that
 * rendezvous existed ONLY as a side effect of two blocking copies -- the
 * per-token embedding H2D (`g6_emb_h2d`, top of the step) and the logits D2H
 * (bottom of it) -- because a blocking cudaMemcpy on a device's legacy default
 * stream does not return until everything already queued on that device has
 * retired, and doing that on both cards drains both pipelines in sequence.
 *
 * THE SIDE EFFECT IS LOAD BEARING, NOT A BUG.  G28 replaced the embedding
 * copy with cudaMemcpyAsync + 2 ring buffers + event guards.  SASS, g1, g4
 * and the build were all clean, and the run deadlocked on the first token --
 * host CPU 98.9% on one core parked in cudaEventSynchronize, card 0 at 0%,
 * card 1 spinning at 33% -- because with nothing left to pin the two
 * timelines together they drifted until G7's zero-copy `rseq` spin barrier was
 * waiting for a sequence number the peer had already run past.  Removing the
 * copy removed the wall, not a waste.
 *
 * SO IT GETS A NAME.  This is that rendezvous, written down and callable:
 * both devices are drained, in the order (card 0, then card 1) that the two
 * blocking copies used to drain them, at the one point of the token where the
 * old side effect was the last thing to happen.  Semantics are identical by
 * construction -- a blocking copy *is* a drain of the device it is issued on --
 * and the order is preserved so the timeline it imposes is the same one the
 * engine already has today.
 *
 * STEP A KEEPS THE BLOCKING LOGITS COPY.  That is the point: the two copies
 * still drain their own device before this runs, so this call is expected to
 * measure ~0 in the `token_align` row of --time-account.  If it does not, the
 * explicit barrier is more expensive than the implicit one and step B
 * (asynchronous D2H) must not be attempted.  In step B this function becomes
 * the ONLY thing keeping the cards together, and the same call site keeps it
 * at the same place in the token.
 *
 * NOTE ON THE ACCOUNT.  Both cards' `token_align` markers span the whole call,
 * so both report the drain of both devices; device time under the markers is
 * ~0 because both streams are already empty.  starv on that row is therefore
 * the honest price of the explicit barrier, charged once (not twice) to the
 * token. */
static int g6_token_align(orn_gpu2_model *g, const char *why)
{
    if (!g->align_on) return 0;
    for (int k = 0; k < 2; k++) {
        const int c = g->align_rev ? (1 - k) : k;
        g6_card *dc = &g->d[c];
        double t = g->ht_on ? g6_now() : 0.0;
        if (cudaSetDevice(dc->id) != cudaSuccess) {
            g6_err(g, -11, "align %s: setdev%d failed", why, c);
            return -11;
        }
        if (g->ht_on) { g->ht_setdev[c] += (g6_now() - t) * 1e3; t = g6_now(); }
        const cudaError_t e = cudaDeviceSynchronize();
        if (g->ht_on) g->ht_drain[c] += (g6_now() - t) * 1e3;
        if (e != cudaSuccess) {
            g6_err(g, -11, "align %s: drain card %d: %s", why, c,
                   cudaGetErrorString(e));
            return -11;
        }
    }
    g->n_align++;
    return 0;
}

/* ==================================================== embedding (no split) ==
 * token_embd is not resident on either card: the table is 311 MB of which a
 * token reads exactly one row, so both cards get the same 1152 B row copied
 * out of the mmap and dequantize it with the same kernel -> bit-identical
 * residual stream on both sides with zero cross-card traffic. */
/* The copy stays BLOCKING (cudaMemcpy, never Async) - it is the only
 * per-token point that keeps the two cards' streams in step, and G28 showed
 * that removing it lets the streams drift until G7's zero-copy rseq spin
 * barrier waits on a sequence number that never arrives (deadlock).  Only the
 * SOURCE buffer changes here, so the host still stops in cudaMemcpy() until
 * this card has finished the copy: the barrier semantics are untouched. */
static cudaError_t g6_emb_h2d(g6_card *dc, void *dst, const char *src, size_t nb)
{
    if (g6_emb_pin_on() && dc->h_emb_pin && dc->h_emb_pin_cap >= nb) {
        memcpy(dc->h_emb_pin, src, nb);          /* 1.1 KiB host-to-host */
        return cudaMemcpy(dst, dc->h_emb_pin, nb, cudaMemcpyHostToDevice);
    }
    return cudaMemcpy(dst, src, nb, cudaMemcpyHostToDevice);
}

static int g6_embed(orn_gpu2_model *g, int card, int32_t tok)
{
    const ornith_tensor *t = g->m->token_embd;
    const int ne = g->hp.n_embd;
    if (!t) {
        g6_err(g, -3, "G6_ERR|missing=token_embd|reason=null");
        return -1;
    }
    if (!t->data || t->nbytes <= 0) {
        g6_err(g, -3, "G6_ERR|missing=token_embd|reason=no-data");
        return -1;
    }
    const int ty = (int)t->type;
    const size_t rb = g6_row_bytes(ty, ne);
    if (rb == 0) { g6_err(g, -1, "unsupported token_embd type %d", ty); return -1; }
    if (tok < 0 || tok >= g->hp.n_vocab) {
        g6_err(g, -1, "token %d out of range [0,%d)", tok, g->hp.n_vocab);
        return -1;
    }
    g6_card *dc = &g->d[card];
    if (g6_use(g, card) != 0) return -1;
    const char *row = (const char *)t->data + (size_t)tok * rb;
    cudaError_t e = g6_emb_h2d(dc, dc->d_emb_row, row, rb);
    if (e != cudaSuccess) { g6_err(g, -3, "embd row %d: %s", card, cudaGetErrorString(e)); return -1; }
    if (ty == 12)      orn_dequant_q4k_rows(dc->d_emb_row, dc->x, 1, ne);
    else if (ty == 14) orn_dequant_q6k_rows(dc->d_emb_row, dc->x, 1, ne);
    else if (ty == 0) {
        e = g6_emb_h2d(dc, dc->x, row, (size_t)ne * sizeof(float));
        if (e != cudaSuccess) { g6_err(g, -3, "embd f32 %d: %s", card, cudaGetErrorString(e)); return -1; }
    } else { g6_err(g, -1, "no device dequant for token_embd type %d", ty); return -1; }
    e = cudaGetLastError();
    if (e != cudaSuccess) { g6_err(g, -7, "embd dequant %d: %s", card, cudaGetErrorString(e)); return -1; }
    /* G31-F: warm the copy engine NOW, not at the end of the token.  The value is
     * never read and nothing waits on this copy, so it cannot change any result;
     * it exists only so that the first device->host completion of the token
     * happens under 16 ms of queued compute instead of on the critical path. */
    if (g->ping_on) {
        e = cudaMemcpyAsync(g->h_ping + 4 * card, dc->d_emb_row, sizeof(float),
                            cudaMemcpyDeviceToHost, 0);
        if (e != cudaSuccess) {
            g6_err(g, -13, "ping %d: %s", card, cudaGetErrorString(e));
            return -1;
        }
    }
    return 0;
}

/* ============================================== TP2 dense sub-layer, one card
 * The frozen sub-layers do the arithmetic; this only hands them the repacked
 * weights and the HALVED geometry.  Both cards run the same call on the same
 * replicated input, so both halves are computed from identical operands. */
static int g6_dense(orn_gpu2_model *g, int card, int il, int pos)
{
    g6_card *dc = &g->d[card];
    const int ne = g->hp.n_embd;
    const float eps = (float)g->hp.rms_eps;
    const g6_slot *sl = dc->sl[il];
    if (g6_use(g, card) != 0) return -1;

    if (g6_is_full_attn(il)) {
        orn_attn_w w;
        memset(&w, 0, sizeof(w));
        w.wq = (const void *)G6_SL(g, card, il, T_WQ);  w.type_q = sl[T_WQ].type;
        w.wk = (const void *)G6_SL(g, card, il, T_WK);  w.type_k = sl[T_WK].type;
        w.wv = (const void *)G6_SL(g, card, il, T_WV);  w.type_v = sl[T_WV].type;
        w.wo = (const void *)G6_SL(g, card, il, T_WO);  w.type_o = sl[T_WO].type;
        w.attn_norm = (const float *)G6_SL(g, card, il, T_ANORM);
        w.q_norm = (const float *)G6_SL(g, card, il, T_QN);
        w.k_norm = (const float *)G6_SL(g, card, il, T_KN);
        /* pre_normalized = 0: pass the residual stream and let attn.cu do its
         * own rmsnorm (identical kernel, identical operand on both cards). */
        const int rc = orn_attn_layer_decode(&w, dc->x, 0, dc->att, dc->kv, il, pos,
                                             dc->ws, ne, g->n_head_c, g->n_kv_c,
                                             g->hd, g->hp.rope_dim, g->inv_freq, eps);
        if (rc != 0) {
            g6_err(g, -4, "orn_attn_layer_decode L%02d card %d rc=%d", il, card, rc);
            return -1;
        }
    } else {
        orn_dn_weights w;
        memset(&w, 0, sizeof(w));
        w.type_qkv   = sl[T_QKV].type;
        w.type_gate  = sl[T_GZ].type;
        w.type_beta  = sl[T_BETA].type;
        w.type_alpha = sl[T_ALPHA].type;
        w.type_out   = sl[T_OUT].type;
        w.w_qkv   = (const void *)G6_SL(g, card, il, T_QKV);
        w.w_gate  = (const void *)G6_SL(g, card, il, T_GZ);
        w.w_beta  = (const void *)G6_SL(g, card, il, T_BETA);
        w.w_alpha = (const void *)G6_SL(g, card, il, T_ALPHA);
        w.w_out   = (const void *)G6_SL(g, card, il, T_OUT);
        w.w_attn_norm = (const float *)G6_SL(g, card, il, T_ANORM);
        w.w_conv      = (const float *)G6_SL(g, card, il, T_CONV);
        w.w_ssm_a     = (const float *)G6_SL(g, card, il, T_SSM_A);
        w.w_dt_bias   = (const float *)G6_SL(g, card, il, T_DT_BIAS);
        w.w_ssm_norm  = (const float *)G6_SL(g, card, il, T_SSM_NORM);

        const int slot = dc->dn_slot[il];
        const int conv_dim_c = 2 * g->nk_c * g->ssm_hd + g->nv_c * g->ssm_hd;
        orn_dn_cache cache;
        cache.conv_state = dc->dn_conv + (size_t)slot *
                           (size_t)(g->hp.ssm_conv_kernel - 1) * (size_t)conv_dim_c;
        cache.state = dc->dn_state + (size_t)slot * (size_t)g->nv_c *
                      (size_t)g->ssm_hd * (size_t)g->ssm_hd;
        orn_deltanet_token(dc->x, dc->att, &w, &cache, &dc->dn_cfg, dc->dn_scratch);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            g6_err(g, -5, "orn_deltanet_token L%02d card %d: %s", il, card,
                   cudaGetErrorString(e));
            return -1;
        }
    }
    return 0;
}

/* ================================================= G8: fused-batch helpers ==
 * Two questions, both answered without touching a GPU:
 *   g8_fuse_ok()      -- do the batched GEMV kernels cover this layer's MoE
 *                        shapes?  gate/up must both be Q4_K (a fused gate/up
 *                        needs one decode path) and down must be Q4_K or Q6_K,
 *                        with ncols a multiple of 256 and ncols/256 in
 *                        {1,2,4,8}.  This model: 2048 -> 8, 512 -> 2, 256 -> 1.
 *                        Anything else keeps the per-expert path, so a shape
 *                        the batched kernels do not know can never silently
 *                        produce zeros.
 *   g8_prof_*()       -- the --moe-profile timer.  Device time comes from a
 *                        cudaEvent pair recorded on the card's stream at the
 *                        same place the launches go; host time is measured with
 *                        g6_now() around the same calls, so the difference is
 *                        the launch-issue cost and a blocking readback shows up
 *                        in its own bucket instead of inside "moe compute".
 */
static int g8_ncols_ok(int ncols)
{
    if (ncols <= 0 || (ncols % QK_K) != 0) return 0;
    const int nb = ncols / QK_K;
    return (nb == 1 || nb == 2 || nb == 4 || nb == 8);
}

static int g8_fuse_ok(int gtype, int utype, int ditype, int ncols_gu, int ncols_d)
{
    if (gtype != 12 || utype != 12) return 0;          /* Q4_K gate/up only   */
    if (ditype != 12 && ditype != 14) return 0;        /* Q4_K / Q6_K down    */
    return g8_ncols_ok(ncols_gu) && g8_ncols_ok(ncols_d);
}

static double g8_prof_t0[G8B_N];

static void g8_prof_reset(orn_gpu2_model *g)
{
    if (!g->prof_on) return;
    g->pp_cur[0] = g->pp_cur[1] = 0;
    memset(g->prof_dev, 0, sizeof(g->prof_dev));
    memset(g->prof_host, 0, sizeof(g->prof_host));
    memset(g->prof_n, 0, sizeof(g->prof_n));
}

static void g8_prof_begin(orn_gpu2_model *g, int card, int il, int b)
{
    (void)il;
    if (!g->prof_on || card < 0 || card > 1) return;
    if (g->pp_cur[card] >= g->pp_cap || !g->pp_ev[card]) return;
    const int k = g->pp_cur[card]++;
    g->pp_bs[card][k] = b;
    g8_prof_t0[b] = g6_now();
    cudaEventRecord(g->pp_ev[card][k * 2 + 0], 0);
}

static void g8_prof_end(orn_gpu2_model *g, int card, int il, int b)
{
    (void)il;
    if (!g->prof_on || card < 0 || card > 1) return;
    if (g->pp_cur[card] <= 0 || !g->pp_ev[card]) return;
    const int k = g->pp_cur[card] - 1;
    cudaEventRecord(g->pp_ev[card][k * 2 + 1], 0);
    g->prof_host[b] += (g6_now() - g8_prof_t0[b]) * 1e3;
}

/* Every launch of a bucket goes through here, so the counter the G6 step line
 * prints (`launch=`) is right in BOTH paths -- it used to count only
 * g6_gemv() calls, which is why the batched path reported gemv=2. */
static void g8_prof_cnt(orn_gpu2_model *g, int b, int n)
{
    g->tm.n_launch += n;
    if (g->prof_on && b >= 0 && b < G8B_N) g->prof_n[b] += n;
}

/* Host-only bucket (the routing readback has no device work of its own). */
static void g8_prof_host_add(orn_gpu2_model *g, int b, double ms)
{
    if (!g->prof_on) return;
    g->prof_host[b] += ms;
}

/* ====================================== G16: --launch-inventory (per site) ==
 * WHY THIS BLOCK EXISTS.  G15 ended with `launch=1280`, a rule of three that
 * says 1280/40 = 32 per layer = 16 per card, and therefore also a HYPOTHESIS
 * about where those 1280 come from.  A hypothesis is not a work queue: the
 * fusion list has to be ordered by what the host actually spends, per site.
 *
 * So every counted launch site reports itself here:
 *
 *   LAUNCH_INV|pos=..|layers=..|sites=..|total=..|counter=..|status=PASS|FAIL
 *   LAUNCH_INV|rank=1|site=func:line|n_per_token=80|host_us_per_token=1234.5|
 *              |avg_us=15.4|dev_us=-1.0
 *
 * `total` is the sum over sites and MUST equal the `launch=` counter of the same
 * step; anything else is printed as status=FAIL rather than discovered later.
 *
 * HOSTSPAN, NOT DEVICE TIME, BY DESIGN.  What a launch costs at 61 tok/s is the
 * host issue path (the card is idle waiting for it), and that is exactly the
 * interval between consecutive site marks: the window ENDING at a site is
 * charged to that site.  Sign convention: site k's host_us = t_k - t_(k-1), so
 * sum(host_us) + (tail after the last site) == the token's host span.
 *
 * COST: one clock_gettime per site and one 100 KiB memset per token, no CUDA
 * call, no cudaEvent.  That inflates wall_ms by a few microseconds, so tok/s
 * from a --launch-inventory run is not a benchmark number either.
 *
 * dev_us is -1.0 on purpose: a per-site device timeline needs a cudaEvent pair
 * per site (~1280 records/token) and that is what --time-account already is.
 */
/* G25: THIS NUMBER WAS WRONG AND IT COST 6% OF EVERY INVENTORY RUN.
 * `id == __LINE__`, so LIN_MAX is a hard cap on the line number a G8_CNT site
 * may live at -- and it was 4200 in a file that is 4378 lines long.  Every
 * G8_CNT below line 4200 was then counted by g8_prof_cnt (so `launch=`) and
 * DROPPED by g8_lin_hit (so `LAUNCH_INV|total=`), which is exactly the
 * G23_INV|total=1200 vs counter=1280 gap of 80 = 2 reduce launches x 40
 * layers at g6_moe's `G8_CNT(g, G8B_REDUCE, 2)`, then on line 4259.
 * The cap is now well clear of the file and, more importantly, an oversized
 * line is no longer silent: lin_drop counts the events and the report prints
 * them (status=FAIL when it is not 0), so the next time this file grows past
 * the cap the missing launches announce themselves instead of showing up as a
 * mysterious 6% discrepancy. */
#define LIN_MAX 8192            /* > the line count of this file: id == __LINE__ */

static long        lin_drop = 0;  /* G25: events lost to LIN_MAX, must be 0 */
static int         lin_lo   = LIN_MAX;   /* G25: used line range, so the     */
static int         lin_hi   = -1;        /* per-token reset stays O(sites)   */

static int         lin_on = 0;
static int         lin_init = 0;
static long        lin_cnt[LIN_MAX];
static double      lin_us[LIN_MAX];
static int         lin_done[LIN_MAX];
static const char *lin_fn[LIN_MAX];
static double      lin_tprev = 0.0;
static long        lin_total = 0;

/* ---- G16b: count-neutral BOUNDARY marks, and DEVICE time per window --------
 * WHY.  The first inventory run attributed 5.79 ms to the router site and
 * 2.24 ms to the dispatch site, and neither has any host-blocking call: the
 * router is `matvec_f32 + topk` and the dispatch is a single `<<<1,32>>>`.
 * A launch cost of 28-36 us on a 1-2 us launch can only be one of two things,
 * so the report must be able to tell them apart:
 *
 *   (a) the window CONTAINS someone else's work.  The site window is the
 *       interval since the previous mark, and the delta-net / attention
 *       sub-layer issues ~20 launches per layer with NO mark of its own, so
 *       the first router mark of every layer carries the whole dense block
 *       (30 deltanet + 10 attn).  That is an ATTRIBUTION bug, not a cost.
 *   (b) the host is genuinely blocked, either by a blocking API or by the
 *       launch queue being full because the host ran a whole layer ahead.
 *
 * G8_MARK fixes (a): it is a boundary mark with n_per_token=0, excluded from the
 * `total == counter` check, so the dense block gets a row of its own and the
 * router row shrinks to the router.  It is recorded on CARD 0's stream on
 * purpose: then it pairs against the previous card-0 mark, and the device
 * interval between those two events is card 0's dense block -- a number that
 * can be read against the dense HOST span in the very same row.
 *
 * G16b fixes (b): every mark also records ONE cudaEvent (default flags, so it
 * has a timestamp) on the card whose stream just received the launches.  At
 * report time the marks of one card are walked in insertion order and
 * cudaEventElapsedTime(prev, cur) is the DEVICE time of the launches issued
 * between them -- i.e. of the site recorded at `cur`.  So dev_us is the same
 * quantity as host_us, measured on the other side of the driver, and
 *     host_us >> dev_us  =>  host issue bound (a fusion saves this)
 *     host_us ~= dev_us  =>  the card was BUSY, the host was QUEUE BLOCKED
 *                            (a fusion does not save this; the fix is fewer
 *                             layers in flight or less device work)
 * It costs one event record per mark (~280 per card per token).  Debug only.
 */
#define LIN_RING 512
static long        lin_mn[LIN_MAX];       /* boundary-mark occurrences        */
static double      lin_mus[LIN_MAX];      /* their host window, us            */
static double      lin_dev[LIN_MAX];      /* device us summed over windows    */
static long        lin_devn[LIN_MAX];     /* windows with a resolved pair     */
static cudaEvent_t *lin_ev[2] = { 0, 0 };
static int        *lin_evsite[2] = { 0, 0 };
static int         lin_evpos[2] = { 0, 0 };
static int         lin_evfull[2] = { 0, 0 };
static int         lin_devok = 0;

static int lin_card_slot(orn_gpu2_model *g)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    for (int c = 0; c < 2; c++) if (g->d[c].id == dev) return c;
    return -1;
}

static void lin_dev_alloc(orn_gpu2_model *g)
{
    if (lin_devok || !lin_on) return;
    int orig = 0;
    cudaGetDevice(&orig);                /* this driver caches the current device */
    for (int c = 0; c < 2; c++) {
        if (lin_ev[c]) continue;
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        lin_ev[c]     = (cudaEvent_t *)calloc((size_t)LIN_RING, sizeof(cudaEvent_t));
        lin_evsite[c] = (int *)calloc((size_t)LIN_RING, sizeof(int));
        if (!lin_ev[c] || !lin_evsite[c]) {
            free(lin_ev[c]); free(lin_evsite[c]);
            lin_ev[c] = 0; lin_evsite[c] = 0;
            continue;
        }
        for (int k = 0; k < LIN_RING; k++)
            if (cudaEventCreate(&lin_ev[c][k]) != cudaSuccess) lin_ev[c][k] = 0;
    }
    cudaSetDevice(orig);                 /* leave the device as it was found */
    lin_devok = 1;
}

static void lin_record(orn_gpu2_model *g, int line, int force_card)
{
    int c;
    if (force_card >= 0) {
        c = force_card;
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) return;
    } else {
        c = lin_card_slot(g);
    }
    if (c < 0 || c > 1 || !lin_ev[c]) return;
    const int k = lin_evpos[c];
    if (!lin_ev[c][k]) return;
    if (cudaEventRecord(lin_ev[c][k], 0) != cudaSuccess) return;
    lin_evsite[c][k] = line;
    lin_evpos[c] = (k + 1) % LIN_RING;
    if (k + 1 >= LIN_RING) lin_evfull[c] = 1;
}

static void lin_resolve(orn_gpu2_model *g)
{
    int orig = 0;
    cudaGetDevice(&orig);
    for (int c = 0; c < 2; c++) {
        if (!lin_ev[c] || cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        if (cudaDeviceSynchronize() != cudaSuccess) continue;
        const int start = lin_evfull[c] ? lin_evpos[c] : 0;
        const int n     = lin_evfull[c] ? LIN_RING : lin_evpos[c];
        for (int i = 1; i < n; i++) {
            const int pa = (start + i - 1) % LIN_RING;
            const int pb = (start + i) % LIN_RING;
            if (!lin_ev[c][pa] || !lin_ev[c][pb]) continue;
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, lin_ev[c][pa], lin_ev[c][pb]) != cudaSuccess)
                continue;
            const int s = lin_evsite[c][pb];
            if (s <= 0 || s >= LIN_MAX) continue;
            lin_dev[s] += (double)ms * 1000.0;
            lin_devn[s] += 1;
        }
    }
    cudaSetDevice(orig);
}
static void g8_lin_reset(orn_gpu2_model *g)
{
    if (!lin_init) {
        const char *e = getenv("ORNITH_LAUNCH_INV");
        lin_on = (g && g->opt.launch_inventory) || (e && e[0] == '1');
        lin_init = 1;
        if (lin_on) {
            fprintf(stderr, "INFO|g16_launch_inv|on=1|sites_cap=%d|ring=%d\n",
                    LIN_MAX, LIN_RING);
            fflush(stderr);
        }
    }
    if (!lin_on) return;
    /* G25: clear only the line numbers this binary has ever touched.  Before
     * G25 this was six full-array memsets over LIN_MAX entries; LIN_MAX is now
     * 2x the old value and this keeps the per-token cost where it was (the
     * comment above promises "one 100 KiB memset", not half a megabyte). */
    if (lin_hi >= lin_lo) {
        const size_t n0 = (size_t)lin_lo, nn = (size_t)(lin_hi - lin_lo + 1);
        memset(lin_cnt  + n0, 0, sizeof(long)   * nn);
        memset(lin_us   + n0, 0, sizeof(double) * nn);
        memset(lin_mn   + n0, 0, sizeof(long)   * nn);
        memset(lin_mus  + n0, 0, sizeof(double) * nn);
        memset(lin_dev  + n0, 0, sizeof(double) * nn);
        memset(lin_devn + n0, 0, sizeof(long)   * nn);
        memset(lin_done + n0, 0, sizeof(int)    * nn);
        memset(lin_fn   + n0, 0, sizeof(const char *) * nn);
    }
    lin_drop  = 0;
    lin_total = 0;
    lin_tprev = g6_now() * 1e6;    /* us */
    lin_dev_alloc(g);
    for (int c = 0; c < 2; c++) { lin_evpos[c] = 0; lin_evfull[c] = 0; }
}

static void g8_lin_hit(orn_gpu2_model *g, int b, int n, int line, const char *fn)
{
    (void)b;
    if (!lin_on) return;
    if (line <= 0 || line >= LIN_MAX) { lin_drop += (long)n; return; }
    if (line < lin_lo) lin_lo = line;
    if (line > lin_hi) lin_hi = line;
    const double now = g6_now() * 1e6;
    lin_us[line] += now - lin_tprev;         /* window ENDING at this site */
    lin_tprev = now;
    lin_cnt[line] += n;
    lin_total    += n;
    if (!lin_fn[line]) lin_fn[line] = fn;
    lin_record(g, line, -1);
}

/* Boundary mark: no launch of its own, so it never enters `total`. */
static void g8_lin_mark(orn_gpu2_model *g, int line, const char *fn)
{
    if (!lin_on) return;
    if (line <= 0 || line >= LIN_MAX) { lin_drop += 1; return; }
    if (line < lin_lo) lin_lo = line;
    if (line > lin_hi) lin_hi = line;
    const double now = g6_now() * 1e6;
    lin_mus[line] += now - lin_tprev;
    lin_tprev = now;
    lin_mn[line] += 1;
    if (!lin_fn[line]) lin_fn[line] = fn;
    lin_record(g, line, 0);                  /* card 0: representative stream */
}

/* Every counted launch of the driver goes through this pair.  The counter the
 * G6 step line prints is untouched (g8_prof_cnt still owns it), so `launch=`
 * and LAUNCH_INV|total= are two independent tallies of the same events -- that
 * is what makes the PASS/FAIL comparison worth printing. */
#define G8_CNT(g_, b_, n_)                                                     \
    (g8_prof_cnt((g_), (b_), (n_)), g8_lin_hit((g_), (b_), (n_), __LINE__,     \
                                              __func__))
#define G8_MARK(g_) g8_lin_mark((g_), __LINE__, __func__)

static void g8_lin_report(orn_gpu2_model *g, int32_t pos, int nl)
{
    if (!lin_on) return;
    lin_resolve(g);
    long sum = 0;
    int  nsites = 0;
    double hsum = 0.0, hmarks = 0.0;
    const int lo = (lin_lo < LIN_MAX) ? lin_lo : 1;
    const int hi = (lin_hi >= lo) ? lin_hi : 0;
    for (int i = lo; i <= hi; i++) {
        if (lin_cnt[i]) { sum += lin_cnt[i]; nsites++; hsum += lin_us[i]; }
        else if (lin_mn[i]) hmarks += lin_mus[i];
    }
    fprintf(stderr,
            "LAUNCH_INV|pos=%d|layers=%d|sites=%d|total=%ld|counter=%ld"
            "|host_total_us=%.1f|host_marks_us=%.1f|status=%s"
            "|lin_max=%d|dropped=%ld\n",
            pos, nl, nsites, sum, g->tm.n_launch, hsum, hmarks,
            (sum == g->tm.n_launch && lin_drop == 0) ? "PASS" : "FAIL",
            LIN_MAX, lin_drop);
    if (lin_drop)
        fprintf(stderr,
                "LAUNCH_INV|WARN|dropped=%ld|a counted site sits at a line >= "
                "LIN_MAX=%d -- raise it, `total` is short by that many\n",
                lin_drop, LIN_MAX);
    /* top 20 by host time; O(20 * (hi - lo + 1)) with no allocation */
    for (int rank = 1; rank <= 20; rank++) {
        int best = -1;
        double bu = -1.0;
        for (int i = lo; i <= hi; i++) {
            if (lin_done[i]) continue;
            const double hu = lin_cnt[i] ? lin_us[i] : lin_mus[i];
            const long   hn = lin_cnt[i] ? lin_cnt[i] : lin_mn[i];
            if (!hn) continue;
            if (hu > bu) { bu = hu; best = i; }
        }
        if (best < 0) break;
        lin_done[best] = 1;
        const long   hn = lin_cnt[best] ? lin_cnt[best] : lin_mn[best];
        const double hu = lin_cnt[best] ? lin_us[best] : lin_mus[best];
        const double dv = lin_devn[best] ? lin_dev[best] / (double)lin_devn[best]
                                         : -1.0;
        fprintf(stderr,
                "LAUNCH_INV|rank=%d|site=%s:%d|kind=%s|n_per_token=%ld"
                "|host_us_per_token=%.1f|avg_us=%.1f|dev_us=%.1f|dev_n=%ld\n",
                rank, lin_fn[best] ? lin_fn[best] : "?", best,
                lin_cnt[best] ? "launch" : "mark", lin_cnt[best], hu,
                hu / (double)hn, dv, lin_devn[best]);
    }
    fflush(stderr);
}

static void g8_prof_report(orn_gpu2_model *g, int32_t pos, int nl)
{
    if (!g->prof_on) return;
    static const char *nm[G8B_N] = { "misc_memset", "route_dev", "route_readback",
                                     "exp_gate_up", "exp_down", "exp_wacc",
                                     "dispatch", "shexp", "moe_reduce" };
    for (int c = 0; c < 2; c++) {
        if (!g->pp_ev[c] || cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        for (int k = 0; k < g->pp_cur[c]; k++) {
            const int b = g->pp_bs[c][k];
            if (b < 0 || b >= G8B_N) continue;
            float ms = 0.f;
            if (cudaEventSynchronize(g->pp_ev[c][k * 2 + 1]) != cudaSuccess) continue;
            if (cudaEventElapsedTime(&ms, g->pp_ev[c][k * 2 + 0],
                                     g->pp_ev[c][k * 2 + 1]) != cudaSuccess) continue;
            g->prof_dev[c][b] += (double)ms;
        }
    }
    double dt0 = 0.0, dt1 = 0.0, ht = 0.0;
    for (int b = 0; b < G8B_N; b++) { dt0 += g->prof_dev[0][b]; dt1 += g->prof_dev[1][b]; ht += g->prof_host[b]; }
    fprintf(stderr,
            "MOE_PROFILE|pos=%d|layers=%d|fused=%d|devroute=%d|gu_r=%d|down_r=%d|"
            "dev0=%.3f|dev1=%.3f|host_issue=%.3f|launches=%ld|reads=%d\n",
            pos, nl, g->opt.moe_fused, g->devroute, g->mfl_gu_r, g->mfl_down_r,
            dt0, dt1, ht, g->tm.n_launch, g->prof_n[G8B_RB] ? 1 : 0);
    for (int b = 0; b < G8B_N; b++) {
        if (g->prof_n[b] == 0 && g->prof_dev[0][b] == 0.0 && g->prof_dev[1][b] == 0.0) continue;
        fprintf(stderr, "MOE_PROFILE|bucket=%-14s|n=%4ld|dev0=%7.3f|dev1=%7.3f|host=%7.3f\n",
                nm[b], g->prof_n[b], g->prof_dev[0][b], g->prof_dev[1][b],
                g->prof_host[b]);
    }
    fflush(stderr);
}
/* =========================================== G11: --time-account timeline ==
 * WHY THIS BLOCK EXISTS.  G10 closed with 6.75 ms of a 26.0 ms token owned by
 * nobody (`dense 2.38 + moe 14.45 + sync 1.19 + head 1.23 = 19.25`).  The G6
 * timers cannot find that millisecond because a HOST timer measures the WINDOW
 * it wraps, not what the card did inside it: every hole in the launch stream is
 * charged to whichever window happened to be open when the hole happened, and
 * whatever falls between two windows is charged to nothing at all.  So this
 * measures the DEVICE timeline instead:
 *
 *   every named segment on every card gets ONE cudaEvent pair (start, end)
 *   recorded on THAT card's stream at the exact point its launches are issued.
 *   All timestamps are cudaEventElapsedTime from ONE base event recorded at the
 *   top of the token, so a card's markers share one axis.
 *
 * TIMELINE MERGE (the ticket's option (b), which is what is implemented):
 *   busy(c) = | union of the intervals of card c |, computed as
 *             sum_k max(0, te_k - max(ts_k, cur_end)), cur_end := max(cur_end,te_k)
 *   idle(c) = (te_last - ts_first) - busy(c)
 * The running maximum makes the merge exact even if two intervals overlap; the
 * merge does not RELY on the intervals being disjoint (they are, because one
 * host thread issues into one stream per card, but that is an accident of this
 * driver, not an assumption of the method).  Each idle millisecond is then
 * attributed to the (previous segment -> next segment) pair that straddles the
 * hole, so the report names a culprit instead of a residue.
 *
 * The other half of the account is the pair (device span, host span) per
 * segment: a segment whose HOST span exceeds its DEVICE span did not keep the
 * card busy -- the card ran dry INSIDE it.  No gap-based method can see that,
 * so it is reported as `starv` next to every segment.
 *
 * COST, AND WHY IT IS ACCEPTABLE: a cudaEventRecord is ~1 us on the host, so a
 * coarse token pays ~1.2 k records (~1.2 ms of extra issue) and the FLUSH pays
 * ~2 cudaEventElapsedTime per marker.  Both happen AFTER g->tm.wall_ms is
 * captured, so the wall the account is reconciled against is unaffected.  What
 * IS affected is throughput: never read tok/s from a --time-account run.
 */
#define G31_H_SPREAD(g, s) g31_h_spread((g), (s))
static const char *const ta_name[TA_NSEG] = {
    "emb_gather", "norm_pre", "attn", "norm_post", "moe_route",
    "moe_route_mv", "moe_route_topk",
    "moe_zero",
    "moe_dispatch", "moe_gu", "moe_act", "moe_down", "moe_wacc", "moe_shexp",
    "moe_sh_gate", "moe_sh_up", "moe_sh_down",
    "reduce", "resid", "final_norm", "lm_head", "sample",
    "moe_x_dispatch", "moe_x_gate", "moe_x_up", "moe_x_act", "moe_x_down",
    "moe_x_wacc",
    "token_align"
};

/* ---- G31-H: parse ORNITH_TA_GROUP / TA_EVERY / TA_OFF -------------------
 * SEGMENTED SAMPLING, so the ruler stops being the measured.  G31-G measured the
 * ruler's own cost: instrumented 19.0 ms/token against a clean 11.9 ms is 7.1 ms
 * of observation over ~2100 events, i.e. ~3.4 us per cudaEventRecord.  Every
 * segment table this project built was taken through that, so every `dev` in
 * them is an UPPER BOUND and every cross-config comparison is suspect.
 *
 * The fix is not a better instrument, it is FEWER EVENTS PER RUN:
 *   ta_mask   -- only the named segments record events at all
 *   ta_every  -- plus a layer stride, because `moe_x` alone is 240 markers per
 *                card and grouping alone cannot get the cost under 0.5 ms.
 * Filtering needs no change in ta_flush: markers are stored in issue order,
 * timestamps are resolved as absolute offsets from each card's base event, and
 * the merge is an interval union -- a subsequence keeps all three properties.  A
 * filtered-out begin leaves ta_open at -1 and the matching ta_end already no-ops.
 *
 * WHAT MUST BE RELABELLED, and this is the whole point: with a subset,
 * `idle = span - busy` is NOT idle, it is "everything not measured".  It is
 * printed as `unmeasured` and the gap table is suppressed, because a gap between
 * two recorded markers that are not adjacent in the token would be a
 * precise-looking lie. */
static void ta_group_init(orn_gpu2_model *g)
{
    g->ta_mask = 0xffffffffu; g->ta_every = 1; g->ta_off = 0;
    g->ta_group_on = 0; g->ta_il = 0;
    g->ta_clean_wall = 11.9;              /* clean (no instrument) baseline */
    {
        const char *cw = getenv("ORNITH_TA_CLEANWALL");
        if (cw && cw[0]) g->ta_clean_wall = atof(cw);
    }
    {
        const char *gr = getenv("ORNITH_TA_GROUP");
        if (gr && gr[0]) {
            unsigned mask = 0u;
            char buf[256];
            snprintf(buf, sizeof(buf), "%s", gr);
            for (char *tok = strtok(buf, ",; "); tok; tok = strtok(NULL, ",; "))
                for (int t = 0; t < TA_NSEG; t++)
                    if (strstr(ta_name[t], tok)) mask |= (1u << t);
            if (mask == 0u) {
                fprintf(stderr, "G31_TAGROUP|WARN|no segment matched '%s'|"
                                "recording=all\n", gr);
            } else {
                g->ta_mask = mask;
                g->ta_group_on = (mask != 0xffffffffu) ? 1 : 0;
            }
        }
    }
    {
        const char *ev = getenv("ORNITH_TA_EVERY");
        const char *of = getenv("ORNITH_TA_OFF");
        if (ev && ev[0]) g->ta_every = atoi(ev);
        if (of && of[0]) g->ta_off = atoi(of);
        if (g->ta_every < 1) g->ta_every = 1;
        if (g->ta_off < 0) g->ta_off = 0;
        if (g->ta_off >= g->ta_every) g->ta_off = 0;
        if (g->ta_every > 1) g->ta_group_on = 1;
    }
    {
        const char *ns = getenv("ORNITH_TA_NOSYNC");
        const char *nr = getenv("ORNITH_TA_NORESOLVE");
        g->ta_nosync    = (ns && ns[0] == '1') ? 1 : 0;
        g->ta_noresolve = (nr && nr[0] == '1') ? 1 : 0;
        g->ta_zero_ts   = 0;
        if (g->ta_nosync || g->ta_noresolve)
            fprintf(stderr, "G31_TACOST|nosync=%d|noresolve=%d|%s\n",
                    g->ta_nosync, g->ta_noresolve,
                    g->ta_nosync ? (g->ta_noresolve ? "measures=record_only"
                                                    : "measures=record+resolve")
                                 : "measures=baseline");
    }
    if (g->ta_group_on) {
        char names[256] = ""; int nseg = 0;
        for (int t = 0; t < TA_NSEG; t++)
            if ((g->ta_mask >> t) & 1u) {
                strncat(names, ta_name[t], sizeof(names) - strlen(names) - 2);
                strncat(names, ",", sizeof(names) - strlen(names) - 2);
                nseg++;
            }
        fprintf(stderr, "G31_TAGROUP|nseg=%d|segments=%s|every=%d|off=%d|"
                        "clean_wall_ref_ms=%.2f|note=idle_row_becomes_unmeasured\n",
                nseg, names, g->ta_every, g->ta_off, g->ta_clean_wall);
    }
}

/* One event pool per card, like g8_prof_*: an event belongs to the device that
 * was current when it was created.  64 markers per layer is 2x the worst case
 * (fine mode, all 8 experts on one card: 4 markers each + 8 fixed per layer). */
static int ta_alloc(orn_gpu2_model *g, int nl)
{
    if (!g->ta_on) return 0;
    g->ta_cap = 64 + nl * 64;
    for (int c = 0; c < 2; c++) {
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) return -1;
        const int cap = g->ta_cap;
        g->ta_s[c]   = (cudaEvent_t *)calloc((size_t)cap, sizeof(cudaEvent_t));
        g->ta_e[c]   = (cudaEvent_t *)calloc((size_t)cap, sizeof(cudaEvent_t));
        g->ta_seg[c] = (int *)calloc((size_t)cap, sizeof(int));
        g->ta_hs[c]  = (double *)calloc((size_t)cap, sizeof(double));
        g->ta_ts[c]  = (double *)calloc((size_t)cap, sizeof(double));
        g->ta_te[c]  = (double *)calloc((size_t)cap, sizeof(double));
        if (!g->ta_s[c] || !g->ta_e[c] || !g->ta_seg[c] || !g->ta_hs[c] ||
            !g->ta_ts[c] || !g->ta_te[c]) return -1;
        if (cudaEventCreateWithFlags(&g->ta_base[c], cudaEventDefault) != cudaSuccess)
            return -1;
        int bad = 0;
        for (int k = 0; k < cap && !bad; k++) {
            if (cudaEventCreateWithFlags(&g->ta_s[c][k], cudaEventDefault) != cudaSuccess) bad = 1;
            if (!bad && cudaEventCreateWithFlags(&g->ta_e[c][k], cudaEventDefault) != cudaSuccess) bad = 1;
        }
        if (bad) {
            fprintf(stderr, "INFO|g11_ta|time_account=DISABLED (cudaEventCreate "
                            "failed at card %d)\n", c);
            return -1;
        }
    }
    cudaSetDevice(g->d[0].id);
    return 0;
}

static void ta_free(orn_gpu2_model *g)
{
    if (!g->ta_cap) return;
    for (int c = 0; c < 2; c++) {
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        for (int k = 0; k < g->ta_cap; k++) {
            if (g->ta_s[c] && g->ta_s[c][k]) cudaEventDestroy(g->ta_s[c][k]);
            if (g->ta_e[c] && g->ta_e[c][k]) cudaEventDestroy(g->ta_e[c][k]);
        }
        if (g->ta_base[c]) cudaEventDestroy(g->ta_base[c]);
        free(g->ta_s[c]);   free(g->ta_e[c]);   free(g->ta_seg[c]);
        free(g->ta_hs[c]);  free(g->ta_ts[c]);  free(g->ta_te[c]);
        g->ta_s[c] = NULL; g->ta_e[c] = NULL; g->ta_seg[c] = NULL;
        g->ta_hs[c] = NULL; g->ta_ts[c] = NULL; g->ta_te[c] = NULL;
    }
    g->ta_cap = 0;
}

/* Zero the per-token account (once per token, before the per-card base events).
 * The event POOL is not touched, only the counters, so a 32-token run is 32
 * independent timelines rather than one 32x longer one. */
static void ta_tok_reset(orn_gpu2_model *g)
{
    if (!g->ta_on) return;
    memset(g->ta_dev,    0, sizeof(g->ta_dev));
    memset(g->ta_host,   0, sizeof(g->ta_host));
    memset(g->ta_cnt,    0, sizeof(g->ta_cnt));
    memset(g->ta_gap,    0, sizeof(g->ta_gap));
    memset(g->ta_gap_n,  0, sizeof(g->ta_gap_n));
    memset(g->ta_smp_n,  0, sizeof(g->ta_smp_n));
    g->ta_il = 0;
    for (int c = 0; c < 2; c++) {
        g->ta_busy[c] = 0.0; g->ta_idle[c] = 0.0; g->ta_span[c] = 0.0;
        g->ta_pre[c]  = 0.0; g->ta_post[c] = 0.0;
    }
}

/* Start of a token: zero the per-token account and put down the base event that
 * every timestamp of this token is relative to.  `t0` is the same host clock
 * reading g->tm.wall_ms is measured from, so `pre` below is a measured number
 * and not an assumption.  Call with `card` already current. */
static void ta_tok_begin(orn_gpu2_model *g, int card, double t0)
{
    if (!g->ta_on) return;
    g->ta_n[card] = 0;
    g->ta_nmk[card] = 0;
    g->ta_open[card] = -1;
    g->ta_drop[card] = 0;
    g->ta_h0[card] = g6_now();
    g->ta_h1[card] = g->ta_h0[card];
    g->ta_pre[card] = (g->ta_h0[card] - t0) * 1e3;
    cudaEventRecord(g->ta_base[card], 0);
}

/* Open one segment instance on `card`.  The caller has already made `card`
 * current (every call site sits right after a g6_use()). */
/* Is segment `seg` recording events in this run?  Pure host test: no CUDA call,
 * so a filtered-out marker costs one load and one branch -- which is the entire
 * reason the observation cost collapses. */
static int ta_want(const orn_gpu2_model *g, int seg)
{
    if (!g->ta_on) return 0;
    if (seg < 0 || seg >= TA_NSEG) return 0;
    /* Token-scoped anchors are ALWAYS recorded when the account is on,
     * whatever the group is.  Without the token's FIRST and LAST marker
     * `span` covers only the middle of the token and `post` swallows the
     * tail, so pre+span+post stops closing on wall -- the self-check would
     * then happily certify a table it cannot see (G31-H run 1 printed
     * recon=22.2 vs wall=13.3 and check=FAIL for exactly this reason).
     * They are 5 markers, ~10 events: a rounding error, and they are what
     * makes `unmeasured = span - busy` mean what it says. */
    if (seg == TA_EMB || seg == TA_FNORM || seg == TA_LMHEAD ||
        seg == TA_SAMPLE || seg == TA_ALIGN) return 1;
    if (!((g->ta_mask >> seg) & 1u)) return 0;
    /* The stride applies only to LAYER-SCOPED segments: emb / final_norm /
     * lm_head / sample / token_align happen once per token and must never be
     * sampled away (they are the ends of the timeline the account reconciles). */
    /* The stride applies to EVERY layer-scoped segment.  The previous range
     * test (TA_NORM_PRE..TA_RESID) was WRONG: the G25 `moe_x_*` segments
     * were appended AFTER TA_RESID in the enum, so `moe_x` silently escaped
     * the stride and recorded all 40 layers (measured: 40 markers/card,
     * nsmp=80, overhead 2.2 ms).  The five token-scoped anchors already
     * returned above, so anything left here is per-layer. */
    if (g->ta_every > 1)
        if ((g->ta_il % g->ta_every) != g->ta_off) return 0;
    return 1;
}

static void ta_begin(orn_gpu2_model *g, int card, int seg)
{
    if (!g->ta_on) return;
    if (!ta_want(g, seg)) return;
    if (g->ta_n[card] >= g->ta_cap) { g->ta_drop[card]++; return; }
    const int k = g->ta_n[card]++;
    g->ta_seg[card][k] = seg;
    g->ta_hs[card][k] = g6_now();
    g->ta_open[card] = k;
    cudaEventRecord(g->ta_s[card][k], 0);
}

/* Close the marker ta_begin() opened on `card`.  A mismatch means the begin/end
 * pairs are not properly nested on that card, which would corrupt the timeline
 * silently -- so it is refused and only counted, never "fixed" by guessing. */
static void ta_end(orn_gpu2_model *g, int card, int seg)
{
    if (!g->ta_on) return;
    const int k = g->ta_open[card];
    if (k < 0 || k >= g->ta_n[card]) return;
    if (g->ta_seg[card][k] != seg) return;
    cudaEventRecord(g->ta_e[card][k], 0);
    g->ta_host[card][seg] += (g6_now() - g->ta_hs[card][k]) * 1e3;
    g->ta_h1[card] = g6_now();
    g->ta_cnt[card][seg]++;
    g->ta_nmk[card] = k + 1;
    g->ta_open[card] = -1;
}

/* Resolve, merge, reconcile and print.  `t0`/`t_end` bracket the token exactly
 * as g->tm.wall_ms does, so `resid` is the honest leftover: anything the event
 * timeline cannot see.  It must stay under 2% of wall, otherwise a launch is
 * still outside every window and the instrumentation is incomplete. */
static void ta_flush(orn_gpu2_model *g, double t0, double t_end, int32_t pos)
{
    if (!g->ta_on) return;
    const double wall = (t_end - t0) * 1e3;
    const int detail = (g->ta_tok == 0);   /* full table on the first token only */

    if (detail) {
        fprintf(stderr, "TIME_ACCT|pos=%d|mode=%s|fused=%d|devroute=%d|cap=%d|"
                        "launch=%ld|wall=%.3f\n",
                pos, g->ta_on == 1 ? "coarse" : "fine", g->opt.moe_fused,
                g->devroute, g->ta_cap, g->tm.n_launch, wall);
    }
    for (int c = 0; c < 2; c++) {
        const int n = g->ta_n[c];
        if (n <= 0) continue;
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) continue;
        /* G31-I: this sync is OPTIONAL now.  At flush time the token has already
         * drained -- the last thing the token does is the explicit two-card
         * alignment (G31-A), and wall - span = 0.074 ms says the device is done --
         * so synchronising here is a second visit to the driver for information
         * we already have.  ORNITH_TA_NOSYNC=1 removes it, and any timestamp it
         * would have protected is counted in ta_zero_ts instead of being zeroed
         * silently. */
        if (!g->ta_nosync) {
            if (cudaEventSynchronize(g->ta_e[c][n - 1]) != cudaSuccess) {
                fprintf(stderr, "TIME_ACCT|card=%d|events_incomplete|pos=%d\n", c, pos);
                continue;
            }
        }
        if (g->ta_noresolve) {
            /* cost probe: the events are recorded (that is the on-stream cost we
             * want to keep measuring) but nothing is resolved. */
            for (int k = 0; k < n; k++) { g->ta_ts[c][k] = 0.0; g->ta_te[c][k] = 0.0; }
        } else {
            for (int k = 0; k < n; k++) {
                float a = 0.f, b = 0.f;
                if (cudaEventElapsedTime(&a, g->ta_base[c], g->ta_s[c][k]) != cudaSuccess) a = 0.f;
                if (cudaEventElapsedTime(&b, g->ta_base[c], g->ta_e[c][k]) != cudaSuccess) b = a;
                g->ta_ts[c][k] = (double)a;
                g->ta_te[c][k] = ((double)b > (double)a) ? (double)b : (double)a;
                if (a == 0.f) g->ta_zero_ts++;      /* lost, and COUNTED */
            }
        }
        /* The axis starts at the base event, but the first marker can start
         * LATER than that if the base itself was queued behind pending work.
         * That head is real "the card had nothing to do yet", so it is folded
         * into `pre` (host time from t0 to the card's first actual kernel) --
         * folding it anywhere else would create an unnamed hole, which is the
         * one thing this measurement may not produce. */
        g->ta_pre[c] += g->ta_ts[c][0];

        /* ---- (b) timeline merge: union of the intervals on this card ------
         * Each segment is credited with the part of ITS interval that was not
         * already covered by an earlier one, so sum(segments) == busy EXACTLY,
         * even if two intervals overlap (they do not here -- one host thread
         * issues into one stream per card -- but the account must not depend on
         * that).  A marker whose interval is entirely covered contributes 0,
         * which is the honest answer: it added no busy time to the card. */
        double cur  = g->ta_te[c][0];
        double busy = cur - g->ta_ts[c][0];
        const double first = g->ta_ts[c][0];
        g->ta_dev[c][g->ta_seg[c][0]] += busy;
        for (int k = 1; k < n; k++) {
            const int s = g->ta_seg[c][k];
            const double ts = g->ta_ts[c][k], te = g->ta_te[c][k];
            if (ts > cur) {                          /* a hole: name both ends */
                const int q = g->ta_seg[c][k - 1];
                g->ta_gap[q][s]   += ts - cur;
                g->ta_gap_n[q][s] += 1;
            }
            if (te > cur) {
                const double add = te - ((ts > cur) ? ts : cur);
                g->ta_dev[c][s] += add;
                busy += add;
                cur = te;
                /* G31-H: keep the individual samples.  A mean over a strided
                 * sample is only meaningful if the layer spread is small, and
                 * MoE is NOT uniform (2-8 slabs per layer), so min/median/max
                 * are part of the result, not a nicety. */
                if (add > 0.0 && g->ta_smp_n[c][s] < 128)
                    g->ta_smp[c][s][g->ta_smp_n[c][s]++] = add;
            }
        }
        g->ta_busy[c] = busy;
        g->ta_span[c] = cur - first;
        g->ta_idle[c] = g->ta_span[c] - busy;
        g->ta_post[c] = (t_end - g->ta_h1[c]) * 1e3;
        const double acc   = g->ta_pre[c] + g->ta_span[c] + g->ta_post[c];
        const double resid = wall - acc;
        const double rp    = wall > 0.0 ? 100.0 * resid / wall : 0.0;
        fprintf(stderr,
            "TIME_ACCT|pos=%d|card=%d|wall=%.3f|pre=%.3f|span=%.3f|busy=%.3f|"
            "idle=%.3f|post=%.3f|resid=%.3f|resid_pct=%.2f|busy_pct=%.1f|"
            "idle_pct=%.1f|mk=%d|drop=%d|%s\n",
            pos, c, wall, g->ta_pre[c], g->ta_span[c], g->ta_busy[c],
            g->ta_idle[c], g->ta_post[c], resid, rp,
            g->ta_span[c] > 0 ? 100.0 * g->ta_busy[c] / g->ta_span[c] : 0.0,
            g->ta_span[c] > 0 ? 100.0 * g->ta_idle[c] / g->ta_span[c] : 0.0,
            g->ta_nmk[c], g->ta_drop[c],
            (rp < 2.0 && rp > -2.0 && g->ta_drop[c] == 0) ? "check=OK" : "check=FAIL");
        if (g->ta_group_on)
            fprintf(stderr,
                "TIME_ACCT|pos=%d|card=%d|unmeasured=%.3f|note=%s\n",
                pos, c, g->ta_idle[c],
                "span-busy with only a subset recorded: this is EVERY unmeasured "
                "segment lumped together, NOT idle");
        /* accumulate for the averaged summary printed in close */
        g->taA_pre[c]  += g->ta_pre[c];
        g->taA_post[c] += g->ta_post[c];
        g->taA_span[c] += g->ta_span[c];
        g->taA_busy[c] += g->ta_busy[c];
        g->taA_idle[c] += g->ta_idle[c];
        for (int s = 0; s < TA_NSEG; s++) {
            g->taA_dev[c][s]  += g->ta_dev[c][s];
            g->taA_host[c][s] += g->ta_host[c][s];
            g->taA_cnt[c][s]  += g->ta_cnt[c][s];
        }
        for (int p = 0; p < TA_NSEG; p++)
            for (int q = 0; q < TA_NSEG; q++) {
                g->taA_gap[p][q]   += g->ta_gap[p][q];
                g->taA_gap_n[p][q] += g->ta_gap_n[p][q];
            }
    }
    if (detail) {
        for (int s = 0; s < TA_NSEG; s++) {
            fprintf(stderr,
                "TIME_ACCT_SEG|seg=%-12s|dev0=%7.3f|dev1=%7.3f|host0=%7.3f|"
                "host1=%7.3f|n0=%4ld|n1=%4ld|starv0=%7.3f|starv1=%7.3f\n",
                ta_name[s], g->ta_dev[0][s], g->ta_dev[1][s],
                g->ta_host[0][s], g->ta_host[1][s],
                g->ta_cnt[0][s], g->ta_cnt[1][s],
                (g->ta_host[0][s] > g->ta_dev[0][s]) ? g->ta_host[0][s] - g->ta_dev[0][s] : 0.0,
                (g->ta_host[1][s] > g->ta_dev[1][s]) ? g->ta_host[1][s] - g->ta_dev[1][s] : 0.0);
        }
        for (int c = 0; c < 2; c++) {
            double seghost = 0.0, segdev = 0.0;
            for (int s = 0; s < TA_NSEG; s++) { segdev += g->ta_dev[c][s]; seghost += g->ta_host[c][s]; }
            fprintf(stderr,
                "TIME_ACCT_SUM|card=%d|segs_dev=%.3f|busy=%.3f|idle=%.3f|"
                "segs_host=%.3f|issue_us_per_launch=%.2f\n",
                c, segdev, g->ta_busy[c], g->ta_idle[c], seghost,
                g->tm.n_launch > 0 ? seghost * 1e3 / (double)g->tm.n_launch : 0.0);
        }
        /* the five biggest holes, both cards, with both ends named.
         * G31-H: SUPPRESSED when only a subset records events -- a "gap" would
         * then be drawn between two markers that are NOT adjacent in the token,
         * which is exactly the sort of precise-looking lie this round removes. */
        for (int t = 0; t < 5 && !g->ta_group_on; t++) {
            double best = 0.0;
            int bp = -1, bq = -1, bestc = -1;
            for (int c = 0; c < 2; c++)
                for (int p = 0; p < TA_NSEG; p++)
                    for (int q = 0; q < TA_NSEG; q++)
                        if (g->ta_gap_n[p][q] > 0 && g->ta_gap[p][q] > best) {
                            best = g->ta_gap[p][q]; bp = p; bq = q; bestc = c;
                        }
            if (bp < 0) break;
            fprintf(stderr, "TIME_ACCT_GAP|rank=%d|card=%d|ms=%.3f|n=%ld|from=%s|to=%s\n",
                    t + 1, bestc, best, g->ta_gap_n[bp][bq], ta_name[bp], ta_name[bq]);
            g->ta_gap[bp][bq] = -1.0;   /* strike it so the next rank finds the next */
        }
        for (int p = 0; p < TA_NSEG; p++)
            for (int q = 0; q < TA_NSEG; q++)
                if (g->ta_gap[p][q] < 0.0) g->ta_gap[p][q] = 0.0;
    } else {
        fprintf(stderr,
            "TIME_ACCT|pos=%d|wall=%.3f|busy0=%.3f|idle0=%.3f|busy1=%.3f|"
            "idle1=%.3f|resid0=%.3f|resid1=%.3f\n",
            pos, wall, g->ta_busy[0], g->ta_idle[0], g->ta_busy[1], g->ta_idle[1],
            wall - (g->ta_pre[0] + g->ta_span[0] + g->ta_post[0]),
            wall - (g->ta_pre[1] + g->ta_span[1] + g->ta_post[1]));
    }
    g->taA_wall += wall;
    g->taA_launch += g->tm.n_launch;
    g->ta_tok++;
    fflush(stderr);
}

/* G31-H: per-sample spread for one segment, as "min=/med=/max=/" text, built
 * once per printed row.  A strided sample may only be extrapolated when this
 * spread is tight; a wide one means the group can be quoted as a RANGE only. */
static const char *g31_h_spread(orn_gpu2_model *g, int s)
{
    static char out[160];
    double v[128];
    int n = 0;
    for (int c = 0; c < 2; c++) {
        const int m = g->ta_smp_n[c][s];
        for (int i = 0; i < m && n < 128; i++) v[n++] = g->ta_smp[c][s][i];
    }
    if (n == 0) { snprintf(out, sizeof(out), "spread=none"); return out; }
    for (int i = 1; i < n; i++) {          /* insertion sort, n <= 128 */
        const double key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
        v[j + 1] = key;
    }
    const double mn = v[0], mx = v[n - 1];
    const double md = (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    snprintf(out, sizeof(out), "min=%.3f|med=%.3f|max=%.3f|nsmp=%d|max_over_min=%.2f",
             mn, md, mx, n, mn > 0.0 ? mx / mn : 0.0);
    return out;
}

/* Averaged account over every token of the run: the line to quote in a report,
 * because one token's gap structure is noisy and 32 tokens' is not. */
static void ta_summary(orn_gpu2_model *g)
{
    if (!g->ta_on || g->ta_tok <= 0) return;
    const double n = (double)g->ta_tok;
    fprintf(stderr, "TIME_ACCT_AVG|tokens=%ld|wall=%.3f|launch=%.0f\n",
            g->ta_tok, g->taA_wall / n, (double)g->taA_launch / n);
    for (int c = 0; c < 2; c++) {
        const double span = g->taA_span[c] / n;
        fprintf(stderr,
            "TIME_ACCT_AVG|card=%d|pre=%.3f|span=%.3f|busy=%.3f|idle=%.3f|"
            "post=%.3f|resid=%.3f|idle_pct=%.1f\n",
            c, g->taA_pre[c] / n, span, g->taA_busy[c] / n, g->taA_idle[c] / n,
            g->taA_post[c] / n,
            g->taA_wall / n - (g->taA_pre[c] + g->taA_span[c] + g->taA_post[c]) / n,
            span > 0 ? 100.0 * (g->taA_idle[c] / n) / span : 0.0);
    }
    for (int s = 0; s < TA_NSEG; s++) {
        const double d0 = g->taA_dev[0][s] / n, d1 = g->taA_dev[1][s] / n;
        const double h0 = g->taA_host[0][s] / n, h1 = g->taA_host[1][s] / n;
        if (d0 == 0.0 && d1 == 0.0 && h0 == 0.0 && h1 == 0.0) continue;
        fprintf(stderr,
            "TIME_ACCT_AVG|seg=%-12s|dev0=%7.3f|dev1=%7.3f|host0=%7.3f|"
            "host1=%7.3f|per_tok_n0=%5.1f|per_tok_n1=%5.1f|starv0=%7.3f|"
            "starv1=%7.3f|%s\n",
            ta_name[s], d0, d1, h0, h1,
            (double)g->taA_cnt[0][s] / n, (double)g->taA_cnt[1][s] / n,
            h0 > d0 ? h0 - d0 : 0.0, h1 > d1 ? h1 - d1 : 0.0,
            G31_H_SPREAD(g, s));
    }
    for (int t = 0; t < 5 && !g->ta_group_on; t++) {
        double best = 0.0;
        int bp = -1, bq = -1;
        for (int p = 0; p < TA_NSEG; p++)
            for (int q = 0; q < TA_NSEG; q++)
                if (g->taA_gap_n[p][q] > 0 && g->taA_gap[p][q] > best) {
                    best = g->taA_gap[p][q]; bp = p; bq = q;
                }
        if (bp < 0) break;
        fprintf(stderr, "TIME_ACCT_AVG_GAP|rank=%d|ms_per_token=%.3f|n=%ld|from=%s|to=%s\n",
                t + 1, best / n, (long)g->taA_gap_n[bp][bq], ta_name[bp], ta_name[bq]);
        g->taA_gap[bp][bq] = -1.0;
    }
    /* ---- G31-H: the two lines that make this table usable or not ---------
     * (1) what the ruler itself cost: instrumented wall minus the clean
     *     reference.  Every table from now on must carry it.
     * (2) the reconciliation: measured + unmeasured must close on the wall. */
    {
        const double w = g->taA_wall / n;
        double segd[2] = {0, 0}, unm[2] = {0, 0}, pre[2] = {0, 0}, post[2] = {0, 0};
        for (int c = 0; c < 2; c++) {
            for (int s = 0; s < TA_NSEG; s++) segd[c] += g->taA_dev[c][s] / n;
            unm[c]  = (g->taA_span[c] / n) - segd[c];
            pre[c]  = g->taA_pre[c] / n;
            post[c] = g->taA_post[c] / n;
        }
        fprintf(stderr,
            "TIME_ACCT_AVG|zero_ts=%ld|nosync=%d|noresolve=%d|"
            "instrumented_wall=%.3f|clean_ref=%.3f|overhead_ms=%.3f|"
            "overhead_pct=%.1f|%s\n",
            g->ta_zero_ts, g->ta_nosync, g->ta_noresolve,
            w, g->ta_clean_wall, w - g->ta_clean_wall,
            w > 0.0 ? 100.0 * (w - g->ta_clean_wall) / w : 0.0,
            (w - g->ta_clean_wall) < 0.5 ? "overhead=OK(<0.5ms)"
                                         : "overhead=TOO_BIG(>0.5ms,table suspect)");
        for (int c = 0; c < 2; c++) {
            const double sum = pre[c] + segd[c] + unm[c] + post[c];
            const double df  = sum - w;
            fprintf(stderr,
                "TIME_ACCT_AVG|card=%d|recon=pre%.3f+measured%.3f+unmeasured%.3f"
                "+post%.3f=%.3f|wall=%.3f|diff=%.3f|%s\n",
                c, pre[c], segd[c], unm[c], post[c], sum, w, df,
                (df < 0.05 * w && df > -0.05 * w) ? "check=OK(<5%)" : "check=FAIL");
        }
        if (g->ta_group_on)
            fprintf(stderr,
                "TIME_ACCT_AVG|unmeasured_total0=%.3f|unmeasured_total1=%.3f|note=%s\n",
                unm[0], unm[1],
                "span-busy is NOT idle: it is every segment this run did not record");
    }
    fflush(stderr);
}

/* ======================================================= G13: --moe-ab ======
 * Per layer per card: run the HOST-driven per-expert loop and the _ind path on
 * the SAME input (dc->pn) and, crucially, on a device table BUILT FROM THE HOST
 * IDS -- so the comparison isolates the kernels/plumbing, not "who computed the
 * routing".  The token keeps using the host result, so an AB run stays correct
 * and can be compared against the 32-token oracle while it diagnoses.
 *
 *   MOE_AB|L=..|card=..|nslab=..|vec_rel=..|max_ref=..|first_bad=..|got=..|ref=..
 */
static int g6_moe_ab(orn_gpu2_model *g, int card, int il, const int32_t *ids, int k)
{
    g6_card *dc = &g->d[card];
    const g6_slot *sl = dc->sl[il];
    const int ne = g->hp.n_embd;
    const int nf = g->hp.n_ff_exp;
    if (g6_use(g, card) != 0) return -1;

    cudaMemsetAsync(dc->part, 0, sizeof(float) * (size_t)ne);

    /* ---- path A: the host-driven loop, unchanged ---------------------- */
    for (int i = 0; i < k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= g->hp.n_expert) return -1;
        if ((e & 1) != card) continue;
        const size_t lo = (size_t)(e >> 1);
        const char *gp = G6_SL(g, card, il, T_GE) + lo * sl[T_GE].slab;
        const char *up = G6_SL(g, card, il, T_UE) + lo * sl[T_UE].slab;
        const char *dp = G6_SL(g, card, il, T_DE) + lo * sl[T_DE].slab;
        if (g6_gemv(g, gp, sl[T_GE].type, dc->pn, dc->ma, nf, ne, "ab_gate", il) != 0) return -1;
        if (g6_gemv(g, up, sl[T_UE].type, dc->pn, dc->mb, nf, ne, "ab_up", il) != 0) return -1;
        orn_swiglu(dc->ma, dc->mb, dc->ma, nf);
        if (g6_gemv(g, dp, sl[T_DE].type, dc->ma, dc->mc, ne, nf, "ab_down", il) != 0) return -1;
        g6_wacc_kernel<<<g6_grid(ne), 256>>>(dc->part, dc->mc, dc->mwsel + i, ne);
    }

    /* ---- device table from the HOST ids (identical routing by construction) */
    int   hlo[MFL_MAX_SLAB], hcnt = 0;
    float hwd[MFL_MAX_SLAB];
    for (int i = 0; i < k; i++) {
        const int e = ids[i];
        if ((e & 1) != card) continue;
        if (hcnt >= MFL_MAX_SLAB) break;
        hlo[hcnt] = e >> 1;
        hwd[hcnt] = g->pin_wsel[i];          /* the host's normalised weight */
        hcnt++;
    }
    /* SYNCHRONOUS: hlo/hwd/hcnt live on this stack frame.  An async copy of a
     * stack array can complete after the frame is gone -- the same class of
     * silent corruption this project keeps paying for. */
    cudaMemcpy(dc->d_lo, hlo, sizeof(int) * (size_t)MFL_MAX_SLAB, cudaMemcpyHostToDevice);
    cudaMemcpy(dc->d_w, hwd, sizeof(float) * (size_t)MFL_MAX_SLAB, cudaMemcpyHostToDevice);
    cudaMemcpy(dc->d_cnt, &hcnt, sizeof(int), cudaMemcpyHostToDevice);

    /* ---- path B: the _ind chain into dc->p2 --------------------------- */
    const int nslab = (k > 0 && k <= MFL_MAX_SLAB) ? k : MFL_MAX_SLAB;
    int rc = 0;
    if (sl[T_GE].type == 12 && sl[T_UE].type == 12 &&
        (sl[T_DE].type == 12 || sl[T_DE].type == 14)) {
        rc = orn_matvec_q4k_ind(G6_SL(g, card, il, T_GE), (size_t)sl[T_GE].slab,
                                dc->d_lo, dc->d_cnt, nslab, 0, dc->pn, dc->ma,
                                nf, ne, g->opt.rpw);
        if (rc == 0)
            rc = orn_matvec_q4k_ind(G6_SL(g, card, il, T_UE), (size_t)sl[T_UE].slab,
                                    dc->d_lo, dc->d_cnt, nslab, 0, dc->pn, dc->mb,
                                    nf, ne, g->opt.rpw);
        if (rc == 0) orn_swiglu(dc->ma, dc->mb, dc->ma, nslab * nf);
        if (rc == 0)
            rc = (sl[T_DE].type == 14)
                 ? orn_matvec_q6k_ind(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                      dc->d_lo, dc->d_cnt, nslab, nf, dc->ma, dc->dslot,
                                      ne, nf, g->opt.rpw)
                 : orn_matvec_q4k_ind(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                      dc->d_lo, dc->d_cnt, nslab, nf, dc->ma, dc->dslot,
                                      ne, nf, g->opt.rpw);
        if (rc == 0) rc = orn_moe_wacc_ind(dc->p2, dc->dslot, dc->d_w, dc->d_cnt, ne);
    } else {
        rc = -1;
    }

    float *href = (float *)malloc(sizeof(float) * (size_t)ne);
    float *hgot = (float *)malloc(sizeof(float) * (size_t)ne);
    if (!href || !hgot) { free(href); free(hgot); return -1; }
    cudaMemcpy(href, dc->part, sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost);
    if (rc == 0) cudaMemcpy(hgot, dc->p2, sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost);
    else for (int i = 0; i < ne; i++) hgot[i] = 0.f;

    double dmax = 0.0, amax = 1e-30;
    int first = -1; double fg = 0.0, fr = 0.0;
    for (int i = 0; i < ne; i++) {
        const double d = fabs((double)hgot[i] - (double)href[i]);
        if (fabs((double)href[i]) > amax) amax = fabs((double)href[i]);
        if (d > dmax) dmax = d;
        if (first < 0 && d > 1e-6 * (amax > 1e-30 ? amax : 1.0)) { first = i; fg = hgot[i]; fr = href[i]; }
    }
    fprintf(stderr, "MOE_AB|L=%02d|card=%d|nslab=%d|vec_rel=%.3e|max_ref=%.6g"
                    "|first_bad=%d|got=%.6g|ref=%.6g|rc=%d\n",
            il, card, hcnt, dmax / amax, amax, first, fg, fr, rc);
    fflush(stderr);
    free(href); free(hgot);
    return 0;   /* part holds the HOST result -> the token stays correct */
}
/* ================================== G18: one launch instead of two =========
 * WHAT.  The legacy device-driven path (_ind) issued, per (layer, card), two
 * tiny launches back to back on the same stream:
 *
 *   (a) cudaMemsetAsync(dc->part, 0, 4*ne)               -- 8 KiB, site 3489
 *   (b) orn_moe_dispatch(...) -> mfl_dispatch_kernel     -- <<<1,32>>>, site 3715
 *
 * 160 launches per token for 8 KiB of zero fill and 8 ints + 8 floats.
 *
 * WHY THEY CAN BE ONE.  Neither depends on the other and nothing between them
 * reads either result: (a) writes dc->part, which only orn_moe_wacc_ind
 * accumulates into two launches later; (b) reads dc->midx/dc->mwsel and writes
 * dc->d_lo/d_w/d_cnt, which the gate/up GEMV reads AFTER both.  So running them
 * in one kernel at (b)'s position in the stream preserves both dependencies.
 *
 * BIT-EXACTNESS.  The zero fill is `part[i] = 0.0f`, i.e. the same all-zero
 * bytes cudaMemsetAsync writes, and it still happens before any accumulation.
 * The table body below is mfl_dispatch_kernel's body copied statement for
 * statement (same loop, same skip conditions, same ascending top-k order, same
 * MFL_MAX_SLAB clamp), on the same single thread, so d_lo[], d_w[] and d_cnt[0]
 * come out bit-identical.  Nothing about the arithmetic or its association
 * changes; only the number of launches does.
 *
 * SCOPE / ROLLBACK.  ORNITH_ZDIP=1 turns it on; the default is OFF, because it
 * has not been through a window yet.  It is used ONLY from the legacy _ind
 * branch (legacy_ind && !moe_fused && !ab_on && q4k/q4k/q4k|q6k types), so the
 * fused path, the host-driven path and --moe-fused keep their own launches and
 * their own zero fill.
 */
/* ---- G26: ORNITH_LEGF1, the `_ind` leg in the DEV branch's launch shape ---
 * WHY.  The G25 account (card0, per token) says the leg_ind expert block is
 *   dispatch 0.564 | gate 1.196 | up 0.629 | act 0.247 | down 1.076 | wacc 0.281
 * i.e. SIX launches per layer per card, and three of them (dispatch, act,
 * wacc) are micro kernels whose measured window is almost all launch.  The
 * `dev` branch of this same function already issues the SAME arithmetic in
 * THREE launches, using functions that are already shipped and already called
 * from this file:  orn_moe_fused_swiglu_ind (gate+up+SwiGLU, one launch) and
 * orn_moe_fused_down_ind (down + ascending-slab wacc, one launch).
 *
 * SCOPE.  This switch does not reimplement anything: it makes the leg_ind
 * branch call those two functions with the leg_ind table (d_lo/d_cnt/d_w, which
 * dispatch already fills) instead of orn_matvec_q4k_ind x2 + orn_swiglu +
 * orn_matvec_q6k/q4k_ind + orn_moe_wacc_ind.  6 launches -> 3 (-> 2 with
 * ORNITH_ZDIP=1).  matvec.cu, moe_fused.cu, the packer and the SASS_GUARD
 * thresholds are NOT touched by this file or this switch.
 *
 * BIT-EXACTNESS IS A CLAIM TO BE VERIFIED, NOT ASSUMED.  Each row of a K-quant
 * GEMV is reduced in a fixed order inside its own row, so r/wpb only decide
 * which warp owns which row (the G20/G21 scan measured memcmp=0 for every r).
 * The open question is the SwiGLU epilogue (in-register silu(g)*u) and the
 * fused down-accumulate association, which the window must answer with
 * g1 23/23 + SASS_GUARD + BARE 32-token EQUAL.  Therefore: DEFAULT OFF.
 * Rollback: unset the variable.  The else-branch below is the pre-G26 text,
 * byte for byte. */
static int g26_legf1_on(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("ORNITH_LEGF1");
        cached = (e && e[0] == '0') ? 0 : 1;   /* G26: default ON, 32-token EQUAL verified */
        if (cached)
            fprintf(stderr, "INFO|g26_legf1|on=1|note=leg_ind now uses the dev "
                            "branch's fused gate+up+swiglu / down+wacc kernels "
                            "(-3 launches per layer per card)"
                            "|bitexact=NOT_YET_VERIFIED|diagnostic_window_needed\n");
    }
    return cached;
}

/* G27: the WPB-aware twins of the two `_ind` entry points (matvec.cu, appended
 * there -- the original symbols and their kernels are untouched).  Declared
 * here instead of common.cuh so that no other translation unit is recompiled
 * or changes meaning. */
extern "C" int orn_matvec_q4k_ind_w(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y,
                                    int nrows, int ncols, int rows_per_warp,
                                    int warps_per_block);
extern "C" int orn_matvec_q6k_ind_w(const void *base, size_t slab_bytes,
                                    const int *d_lo, const int *d_cnt, int nslab,
                                    int x_stride, const float *x, float *y,
                                    int nrows, int ncols, int rows_per_warp,
                                    int warps_per_block);

/* ---- G27: ORNITH_MOE_X_WPB, the WPB axis of the `_ind` MoE expert chain -----
 * G22 measured that the K-quant GEMV only improves when R and WPB move TOGETHER
 * (rows per block = R * WPB): the delta-net projections went 66.2 -> 76.5 tok/s
 * on exactly that pairing, while moving either one alone did nothing.  The
 * expert chain was left at WPB = 8 because WPB is a compile-time constant there,
 * which is why G27 added a WPB-templated twin of every kernel this branch
 * launches:
 *   gate+up+SwiGLU -> orn_moe_fused_swiglu_ind_w   (1 launch, ORNITH_LEGF1=1)
 *   down + wacc    -> orn_moe_fused_down_ind_w     (1 launch, ORNITH_LEGF1=1)
 *   _ind GEMVs     -> orn_matvec_q4k_ind_w / orn_matvec_q6k_ind_w  (LEGF1=0)
 * A geometry outside the instantiated set is refused with one line and the call
 * falls back to the production WPB = 8 kernel: nothing rounds silently.
 *
 * DEFAULT 8 = today's value.  WPB only decides how many warps share one block;
 * a row is always reduced by one warp in a fixed order, so this cannot move a
 * bit -- it is a grid/occupancy change, not an arithmetic one. */
static int g27_moe_x_wpb(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("ORNITH_MOE_X_WPB");
        cached = 2;   /* G27: paired with mfl_down_r=4 -> 79.7 vs 77.4 */
        if (e && e[0]) {
            const int v = atoi(e);
            if (v == 1 || v == 2 || v == 4 || v == 8) cached = v;
            else
                fprintf(stderr, "G27_WPB|WARN|ORNITH_MOE_X_WPB=%.32s is not a served"
                                " WPB (1,2,4,8) -- staying at 8\n", e);
        }
        fprintf(stderr, "G27_WPB|moe_x|wpb=%d|from=%s\n", cached,
                (e && e[0] && cached != 8) ? "ORNITH_MOE_X_WPB" : "default");
    }
    return cached;
}

static int g18_zdip_on(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("ORNITH_ZDIP");
        cached = (e && e[0] == '0') ? 0 : 1;   /* G26: default ON, 32-token EQUAL verified */
        if (cached)
            fprintf(stderr, "INFO|g18_zdip|on=1|note=part-memset folded into the "
                            "dispatch launch (-80 launches/token)\n");
    }
    return cached;
}

static __global__ void g18_zero_dispatch_kernel(const int32_t *__restrict__ idx,
                                                const float   *__restrict__ wsel,
                                                int k, int card, int nex_c,
                                                int   *__restrict__ d_lo,
                                                float *__restrict__ d_w,
                                                int   *__restrict__ d_cnt,
                                                float *__restrict__ part, int ne)
{
    /* (a) part[] = 0, the memset this replaces (every thread, strided) */
    for (int i = threadIdx.x; i < ne; i += blockDim.x) part[i] = 0.0f;

    /* (b) the dispatch table, thread 0 only, identical to mfl_dispatch_kernel */
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int s = 0;
    for (int i = 0; i < k; ++i) {
        const int e = idx[i];
        if (e < 0 || e >= 2 * nex_c) continue;     /* out of range: skip         */
        if ((e & 1) != card) continue;             /* the other card owns it     */
        const int lo = e >> 1;
        if (lo < 0 || lo >= nex_c) continue;
        if (s < MFL_MAX_SLAB) { d_lo[s] = lo; d_w[s] = wsel[i]; }
        s++;
    }
    d_cnt[0] = (s > MFL_MAX_SLAB) ? MFL_MAX_SLAB : s;
}

static int g18_zero_dispatch(const int32_t *idx, const float *wsel, int k, int card,
                             int nex_c, int *d_lo, float *d_w, int *d_cnt,
                             float *part, int ne)
{
    if (!idx || !wsel || !d_lo || !d_w || !d_cnt || !part) return -1;
    if (k <= 0 || k > MFL_MAX_SLAB || nex_c <= 0 || ne <= 0) return -1;
    g18_zero_dispatch_kernel<<<1, 32>>>(idx, wsel, k, card, nex_c,
                                        d_lo, d_w, d_cnt, part, ne);
    return 0;
}

/* ---- G25: ORNITH_FORCE_NSLAB, a measuring stick, not a knob -------------
 * The `_ind` grid is provisioned for the WORST case (grid.y = k = 8 slabs) and
 * the kernel exits early on `slot >= d_cnt[0]`, while the measured mean is 4.08
 * experts per card.  Whether those ~4 dead slots per launch are free or cost
 * close to 2x cannot be reasoned out: an early-returning block still occupies a
 * slot in the block scheduler.  This switch substitutes the host's grid.y so
 * one run at 8 and one at 4 differ ONLY in dead-slot count.
 *
 * It is deliberately NOT a default and it is NOT accuracy preserving: forcing a
 * value below this card's real slab count drops the experts beyond it (the GEMV
 * silently writes fewer slabs), so it is for a --time-account comparison run
 * and nothing else.  It says so once, on stderr, and never again. */
static int g25_force_nslab(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
    const char *e = getenv("ORNITH_FORCE_NSLAB");
    int v = -1;
    if (e && e[0]) {
        v = atoi(e);
        if (v < 1 || v > MFL_MAX_SLAB) v = -1;
    }
    cached = v;
    return cached;
}

/* ================================================== EP2 MoE, one card ======
 * The ids arrive from the host (card 0 routes, both cards then know all 8).
 * Each card runs only the ids whose e & 1 == card, in ascending slot order, so
 * within one expert the arithmetic is exactly moe.cu's.  The shared expert is
 * TP2 and its partial sum joins the same reduction. */
static int g6_moe(orn_gpu2_model *g, int card, int il, const int32_t *ids, int k)
{
    g6_card *dc = &g->d[card];
    const g6_slot *sl = dc->sl[il];
    const int ne = g->hp.n_embd;
    const int nf = g->hp.n_ff_exp;
    const int nfs = g->hp.n_ff_shexp;
    if (g6_use(g, card) != 0) return -1;

    /* G18: when ORNITH_ZDIP=1 the zero fill is folded into the dispatch launch
     * (g18_zero_dispatch_kernel, issued where orn_moe_dispatch used to be), so
     * this site issues nothing and does not count.  The gate is decided here
     * because it must be known before the memset; every term of `leg_ind`
     * except `!fused` is already available, and ORNITH_ZDIP additionally
     * requires moe_fused == 0 and ab_on == 0, which makes `fused` false -- so
     * zdip == 1 implies the legacy _ind branch below is the one that runs. */
    const int zdip = g18_zdip_on() && g->legacy_ind && !g->ab_on &&
                     g->opt.moe_fused == 0 &&
                     sl[T_GE].type == 12 && sl[T_UE].type == 12 &&
                     (sl[T_DE].type == 12 || sl[T_DE].type == 14);

    /* both cards zero their whole partial: the MoE is the only writer and the
     * reduction adds the two halves elementwise. */
    g8_prof_begin(g, card, il, G8B_MISC);
    if (g->ta_on) ta_begin(g, card, TA_ZERO);      /* G11: same window, named */
    if (!zdip) cudaMemsetAsync(dc->part, 0, sizeof(float) * (size_t)ne);
    if (g->ta_on) ta_end(g, card, TA_ZERO);
    g8_prof_end(g, card, il, G8B_MISC);
    G8_CNT(g, G8B_MISC, zdip ? 0 : 1);

    /* ---- gather this card's expert slabs -------------------------------
     * Pure host pointer arithmetic: slab = e>>1 inside this card's arena, no
     * cudaMemcpy, no device round trip, nothing between the loop and the
     * first launch.  The order is the ascending top-k order, which is what
     * makes the batched weighted accumulate associate exactly like k/2
     * successive `out += w*down` passes. */
    mfl_ptrs gsl, usl, dsl, wsl;
    int ns = 0;
    for (int i = 0; i < k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= g->hp.n_expert) {
            g6_err(g, -6, "L%02d card %d: routed id %d out of range", il, card, e);
            return -1;
        }
        if ((e & 1) != card) continue;                 /* the other card owns it */
        if (ns >= MFL_MAX_SLAB) break;
        const size_t lo = (size_t)(e >> 1);
        gsl.p[ns] = (const void *)(G6_SL(g, card, il, T_GE) + lo * sl[T_GE].slab);
        usl.p[ns] = (const void *)(G6_SL(g, card, il, T_UE) + lo * sl[T_UE].slab);
        dsl.p[ns] = (const void *)(G6_SL(g, card, il, T_DE) + lo * sl[T_DE].slab);
        wsl.p[ns] = (const void *)(dc->mwsel + i);     /* top-k weight of slab   */
        ns++;
    }

    /* ---- G10: the per-card slab count, PRINTED instead of derived --------
     * WHY THIS LINE EXISTS.  Every other diagnostic in this function reports a
     * METRIC (a time, a relative error).  This one reports the INPUT that sets
     * how big the batched launches are, so a per-layer dump diff has an
     * explanation printed next to it instead of a hypothesis:
     *
     *   nslab is NOT k/2.  EP2 splits on e & 1 and the top-8 ids are not
     *   parity-balanced, so one card serves 0..8 slabs while the other serves
     *   the rest (production has seen 8/0 and 7/1 on L00/L01).  Anything sized,
     *   gridded or bounded for 4 experts is therefore wrong on exactly those
     *   layers -- which is the whole point of printing this per layer.
     *
     * In the fused path the ids live only on the device (G8b's devroute
     * deliberately never reads them back), so a --moe-nslab-log run pays ONE
     * k-int D2H here and reports the count derived from THAT array.  Using `ns`
     * instead would print the host's stale pointer copy, i.e. the answer would
     * be the bug's alibi rather than its evidence.  Legacy reads back anyway,
     * so `ids` is already valid there and no extra copy happens.
     */
    if (g->opt.moe_nslab_log) {
        int32_t hid[MFL_MAX_SLAB];
        const int32_t *src = ids;
        if (g->devroute) {
            if (cudaMemcpy(hid, dc->midx, sizeof(int32_t) * (size_t)k,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                g6_err(g, -9, "L%02d card %d: nslab log readback failed", il, card);
                return -1;
            }
            src = hid;
        }
        const int kn = (k < MFL_MAX_SLAB) ? k : MFL_MAX_SLAB;
        int cnt = 0;
        for (int i = 0; i < kn; i++)
            if ((src[i] & 1) == card) cnt++;
        fprintf(stderr, "MOE_NSLAB|L=%02d|card=%d|nslab=%d|ids=", il, card, cnt);
        for (int i = 0; i < kn; i++) fprintf(stderr, "%s%d", i ? "," : "", src[i]);
        fprintf(stderr, "\n");
        fflush(stderr);
    }

    if (g->ab_on) return g6_moe_ab(g, card, il, ids, k);

    const int fused = g->opt.moe_fused && ns > 0 &&
                      g8_fuse_ok(sl[T_GE].type, sl[T_UE].type, sl[T_DE].type, ne, nf);
    /* G8 ARG AUDIT: print what each branch would pass for THIS layer, both
     * branches in one line pair, so a wiring difference is a row-by-row diff
     * instead of a metric.  Gated on --moe-profile / ORNITH_MOE_PROFILE=1. */
    if (g->opt.moe_profile) {
        fprintf(stderr,
            "MOE_ARGS|L=%02d|card=%d|dims: n_embd=%d n_ff=%d n_ff_sh=%d ne=%d k=%d "
            "ns=%d|types: gate=%d up=%d down=%d sh=%d/%d/%d|scratch: ma=%zu mb=%zu "
            "mc=%zu bytes\n",
            il, card, ne, nf, nfs, g->hp.n_expert, k, ns,
            sl[T_GE].type, sl[T_UE].type, sl[T_DE].type,
            sl[T_GSH].type, sl[T_USH].type, sl[T_DSH].type,
            (size_t)ne * sizeof(float), (size_t)ne * sizeof(float),
            (size_t)ne * sizeof(float));
        fprintf(stderr,
            "MOE_ARGS|L=%02d|card=%d|branch=legacy|exp x%d: gemv(in=n_embd %d -> "
            "out=n_ff %d), swiglu(n_ff %d), gemv(in=n_ff %d -> out=n_embd %d), "
            "wacc(n_embd %d, w=mwsel[i])|shexp: gate/up out=%d in=%d, down "
            "out=%d in=%d, wacc w=msg\n",
            il, card, ns, ne, nf, nf, nf, ne, ne, nfs / 2, ne, ne, nfs / 2);
        fprintf(stderr,
            "MOE_ARGS|L=%02d|card=%d|branch=fused |exp: swiglu(nslab=%d nrows=%d"
            " ncols=%d)->slotbuf nslab*nrows=%d floats, down(nrows=%d ncols=%d "
            "acc=0 R=%d)|shexp: swiglu(nslab=1 nrows=%d ncols=%d)->mc, down("
            "nrows=%d ncols=%d acc=1 R=%d)\n",
            il, card, ns, nf, ne, ns * nf, ne, nf, g->mfl_down_r,
            nfs / 2, ne, ne, nfs / 2, g->mfl_down_r);
        fflush(stderr);
    }
    /* HOW MANY EXPERTS LAND ON ONE CARD IS NOT FIXED.
     * EP2 dispatches on e & 1, and the top-8 ids are NOT parity-balanced: a
     * token can put 8, 7 or 5 experts on one card and 0 on the other (seen in
     * production: nslab=8 and nslab=7 on L00/L01).  So the ONLY correct bound is
     * the worst case, MFL_MAX_SLAB (= 8), and `ma` is sized for it (2 * smo =
     * 4096 floats).  An earlier version of this check assumed nslab <= 4 and
     * therefore REJECTED the correct legacy path -- a guard that became the
     * regression.  Fused only: legacy writes ONE expert (n_ff floats) per launch
     * and its accumulate is a separate 2048-element pass, so it is bounded by
     * n_ff alone and must never be gated by an expert count.
     */
    if (fused && (int64_t)ns * (int64_t)nf > (int64_t)MFL_MAX_SLAB * (int64_t)nf) {
        g6_err(g, -6, "L%02d card %d: nslab=%d > MFL_MAX_SLAB=%d", il, card, ns,
               MFL_MAX_SLAB);
        return -1;
    }
    const int dev = fused && g->devroute;
    /* G13: legacy math, device-side slab addressing.  Same row bodies as the
     * tracked kernels (orn_matvec_q4k_ind / _q6k_ind), so this path is the
     * g1-verified GEMV with the host readback removed.  Requires Q4_K gate/up
     * and Q4_K or Q6_K down, which is what this model has; anything else falls
     * through to the untouched host-driven legacy loop. */
    const int leg_ind = g->legacy_ind && !fused && g->opt.moe_fused == 0 &&
                        sl[T_GE].type == 12 && sl[T_UE].type == 12 &&
                        (sl[T_DE].type == 12 || sl[T_DE].type == 14);
    if (dev) {
        /* ---- G8b: the host never learns which experts ran ----------------
         * midx/mwsel are this card's OWN top-8 (it routes itself from its
         * replicated router), so one 1-thread kernel turns them into this
         * card's slab list and the two batched GEMVs address their slabs from
         * it.  No cudaMemcpy, no blocking D2H, and the host keeps running
         * ahead -- that stall is what the G6 timers used to charge to "moe". */
        g8_prof_begin(g, card, il, G8B_DISPATCH);
        if (g->ta_on) ta_begin(g, card, TA_DISP);
        int rc = orn_moe_dispatch(dc->midx, dc->mwsel, k, card, g->nex_c,
                                  dc->d_lo, dc->d_w, dc->d_cnt);
        if (g->ta_on) ta_end(g, card, TA_DISP);
        g8_prof_end(g, card, il, G8B_DISPATCH);
        G8_CNT(g, G8B_DISPATCH, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: orn_moe_dispatch refused (k=%d nex_c=%d)",
                   il, card, k, g->nex_c);
            return -1;
        }
        if (g->devcheck && il < 2) {
            int32_t hid[MFL_MAX_SLAB];
            float   hw[MFL_MAX_SLAB], hwd[MFL_MAX_SLAB];
            int     hlo[MFL_MAX_SLAB], hcnt = 0;
            cudaMemcpy(hid, dc->midx, sizeof(int32_t) * (size_t)k, cudaMemcpyDeviceToHost);
            cudaMemcpy(hw,  dc->mwsel, sizeof(float) * (size_t)k, cudaMemcpyDeviceToHost);
            cudaMemcpy(hlo, dc->d_lo, sizeof(int) * (size_t)MFL_MAX_SLAB, cudaMemcpyDeviceToHost);
            cudaMemcpy(hwd, dc->d_w,  sizeof(float) * (size_t)MFL_MAX_SLAB, cudaMemcpyDeviceToHost);
            cudaMemcpy(&hcnt, dc->d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            int s2 = 0, bad = 0;
            for (int i = 0; i < k; i++) {
                const int e = hid[i];
                if ((e & 1) != card) continue;
                if (s2 >= MFL_MAX_SLAB) { bad++; break; }
                if (hlo[s2] != (e >> 1) || hwd[s2] != hw[i]) bad++;
                s2++;
            }
            if (s2 != hcnt) bad++;
            if (card == 0) {
                memcpy(g->pin_idx, hid, sizeof(int32_t) * (size_t)k);
                memcpy(g->pin_wsel, hw, sizeof(float) * (size_t)k);
            } else {
                for (int i = 0; i < k; i++) if (g->pin_idx[i] != hid[i]) bad++;
            }
            fprintf(stderr, "MOE_ROUTE_CHECK|L=%02d|card=%d|nslab=%d|bad=%d|status=%s|ids=",
                    il, card, hcnt, bad, bad ? "FAIL" : "PASS");
            for (int i = 0; i < k; i++) fprintf(stderr, "%s%d", i ? "," : "", hid[i]);
            fprintf(stderr, "\n");
            fflush(stderr);
            if (bad) {
                g6_err(g, -6, "L%02d card %d: device-side dispatch disagrees with the "
                              "host derivation", il, card);
                return -1;
            }
        }
        /* grid.y must cover the WORST case (all k experts on this card), not
         * k/2: EP2 splits on e & 1 and the top-8 is not parity-balanced, so a
         * card can own 0..k experts.  The kernel skips blockIdx.y >= d_cnt[0],
         * so over-provisioning the grid is free and under-provisioning silently
         * drops experts -- which is what k/2 did. */
        const int nslab = (k > 0 && k <= MFL_MAX_SLAB) ? k : MFL_MAX_SLAB;

        g8_prof_begin(g, card, il, G8B_GU);
        if (g->ta_on) ta_begin(g, card, TA_GU);
        rc = orn_moe_fused_swiglu_ind(G6_SL(g, card, il, T_GE), (size_t)sl[T_GE].slab,
                                      G6_SL(g, card, il, T_UE), (size_t)sl[T_UE].slab,
                                      sl[T_GE].type, dc->d_lo, dc->d_cnt,
                                      dc->pn, dc->ma, nslab, nf, ne, g->mfl_gu_r);
        if (g->ta_on) ta_end(g, card, TA_GU);
        g8_prof_end(g, card, il, G8B_GU);
        G8_CNT(g, G8B_GU, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: swiglu_ind refused (nslab=%d nrows=%d "
                   "ncols=%d)", il, card, nslab, nf, ne);
            return -1;
        }

        g8_prof_begin(g, card, il, G8B_DOWN);
        if (g->ta_on) ta_begin(g, card, TA_DOWN);   /* fused: down+wacc */
        rc = orn_moe_fused_down_ind(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                    sl[T_DE].type, dc->ma, dc->part,
                                    dc->d_lo, dc->d_w, dc->d_cnt,
                                    ne, nf, 0, g->mfl_down_r);
        if (g->ta_on) ta_end(g, card, TA_DOWN);
        g8_prof_end(g, card, il, G8B_DOWN);
        G8_CNT(g, G8B_DOWN, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: down_ind refused (nrows=%d ncols=%d type=%d)",
                   il, card, ne, nf, sl[T_DE].type);
            return -1;
        }
    } else if (leg_ind) {
        /* G27: one read of ORNITH_MOE_X_WPB for the whole expert chain (8 =
         * the pre-G27 constant, i.e. the original kernels are what runs). */
        const int xwpb = g27_moe_x_wpb();
        /* ---- G13: legacy math, NO host round trip ----------------------
         * Per projection this is ONE launch covering every slot this card
         * serves: gate_ind / up_ind write slot-major buffers, orn_swiglu folds
         * them over the whole worst-case buffer (unused slots are never read),
         * down_ind writes dslot[s*ne ...], and wacc_ind chains
         * out[i] = fmaf(d_w[s], dslot[s*ne+i], ...) in slot order -- the same
         * association as the per-expert `out += w*add` loop it replaces.
         * The two shexp launches below are unchanged: they need no routing. */
        g8_prof_begin(g, card, il, G8B_DISPATCH);
        if (g->ta_on) ta_begin(g, card, TA_X_DISPATCH);   /* G25: see TA_X_* */
        int rc = zdip
                 ? g18_zero_dispatch(dc->midx, dc->mwsel, k, card, g->nex_c,
                                     dc->d_lo, dc->d_w, dc->d_cnt,
                                     dc->part, ne)
                 : orn_moe_dispatch(dc->midx, dc->mwsel, k, card, g->nex_c,
                                    dc->d_lo, dc->d_w, dc->d_cnt);
        if (g->ta_on) ta_end(g, card, TA_X_DISPATCH);
        g8_prof_end(g, card, il, G8B_DISPATCH);
        G8_CNT(g, G8B_DISPATCH, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: orn_moe_dispatch refused (k=%d nex_c=%d)",
                   il, card, k, g->nex_c);
            return -1;
        }
        int nslab = (k > 0 && k <= MFL_MAX_SLAB) ? k : MFL_MAX_SLAB;
        {
            /* G25 diagnostic only -- see g25_force_nslab().  Off by default. */
            const int xf = g25_force_nslab();
            if (xf > 0 && xf != nslab) {
                static int announced = 0;
                if (!announced) {
                    fprintf(stderr, "INFO|g25_force_nslab|grid_y_worst=%d -> %d"
                                    "|slabs_beyond_this_are_DROPPED"
                                    "|accuracy=NOT_GUARANTEED|diagnostic_only\n",
                            nslab, xf);
                    fflush(stderr);
                    announced = 1;
                }
                nslab = xf;
            }
        }

        /* G26: see g26_legf1_on().  Same table, same slabs, same arithmetic,
         * three launches instead of six.  TA_X_ACT / TA_X_WACC simply do not
         * open on this path -- their counters stay 0 and the AVG table prints
         * them as 0.000, which is the honest reading (the work moved into
         * TA_X_GATE / TA_X_DOWN, so sum(seg) == busy still holds). */
        if (g26_legf1_on()) {
            g8_prof_begin(g, card, il, G8B_GU);
            if (g->ta_on) ta_begin(g, card, TA_X_GATE);
            /* G27: the WPB twin -- forwards to the function above at wpb = 8 */
            rc = orn_moe_fused_swiglu_ind_w(G6_SL(g, card, il, T_GE), (size_t)sl[T_GE].slab,
                                            G6_SL(g, card, il, T_UE), (size_t)sl[T_UE].slab,
                                            sl[T_GE].type, dc->d_lo, dc->d_cnt,
                                            dc->pn, dc->ma, nslab, nf, ne,
                                            g->mfl_gu_r, xwpb);
            if (g->ta_on) ta_end(g, card, TA_X_GATE);
            g8_prof_end(g, card, il, G8B_GU);
            G8_CNT(g, G8B_GU, 1);
            if (rc != 0) {
                g6_err(g, -6, "L%02d card %d: fused swiglu_ind refused (nslab=%d "
                       "nrows=%d ncols=%d)", il, card, nslab, nf, ne);
                return -1;
            }
            g8_prof_begin(g, card, il, G8B_DOWN);
            if (g->ta_on) ta_begin(g, card, TA_X_DOWN);
            rc = orn_moe_fused_down_ind_w(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                          sl[T_DE].type, dc->ma, dc->part,
                                          dc->d_lo, dc->d_w, dc->d_cnt,
                                          ne, nf, 0, g->mfl_down_r, xwpb);
            if (g->ta_on) ta_end(g, card, TA_X_DOWN);
            g8_prof_end(g, card, il, G8B_DOWN);
            G8_CNT(g, G8B_DOWN, 1);
            if (rc != 0) {
                g6_err(g, -6, "L%02d card %d: fused down_ind refused (nrows=%d "
                       "ncols=%d type=%d)", il, card, ne, nf, sl[T_DE].type);
                return -1;
            }
        } else {
        g8_prof_begin(g, card, il, G8B_GU);
        /* G25: THREE windows, not one.  `moe_x_gate` and `moe_x_up` are the same
         * shape (512 x 2048 Q4_K) but they are two launches, and `moe_x_act` is
         * the 8-slab SwiGLU between them and the down projection; folding them
         * into one window would hide which of the three the card waits on. */
        if (g->ta_on) ta_begin(g, card, TA_X_GATE);
        rc = orn_matvec_q4k_ind_w(G6_SL(g, card, il, T_GE), (size_t)sl[T_GE].slab,
                                  dc->d_lo, dc->d_cnt, nslab, 0, dc->pn, dc->ma,
                                  nf, ne, g->opt.rpw, xwpb);
        if (g->ta_on) ta_end(g, card, TA_X_GATE);
        if (g->ta_on) ta_begin(g, card, TA_X_UP);
        if (rc == 0)
            rc = orn_matvec_q4k_ind_w(G6_SL(g, card, il, T_UE), (size_t)sl[T_UE].slab,
                                      dc->d_lo, dc->d_cnt, nslab, 0, dc->pn, dc->mb,
                                      nf, ne, g->opt.rpw, xwpb);
        if (g->ta_on) ta_end(g, card, TA_X_UP);
        if (g->ta_on) ta_begin(g, card, TA_X_ACT);
        if (rc == 0) orn_swiglu(dc->ma, dc->mb, dc->ma, nslab * nf);
        if (g->ta_on) ta_end(g, card, TA_X_ACT);
        g8_prof_end(g, card, il, G8B_GU);
        G8_CNT(g, G8B_GU, 3);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: gate/up _ind refused (nslab=%d nrows=%d "
                   "ncols=%d type=%d)", il, card, nslab, nf, ne, sl[T_GE].type);
            return -1;
        }

        g8_prof_begin(g, card, il, G8B_DOWN);
        if (g->ta_on) ta_begin(g, card, TA_X_DOWN);   /* G25: 2048 x 512, nslab */
        rc = (sl[T_DE].type == 14)
             ? orn_matvec_q6k_ind_w(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                    dc->d_lo, dc->d_cnt, nslab, nf, dc->ma, dc->dslot,
                                    ne, nf, g->opt.rpw, xwpb)
             : orn_matvec_q4k_ind_w(G6_SL(g, card, il, T_DE), (size_t)sl[T_DE].slab,
                                    dc->d_lo, dc->d_cnt, nslab, nf, dc->ma, dc->dslot,
                                    ne, nf, g->opt.rpw, xwpb);
        if (g->ta_on) ta_end(g, card, TA_X_DOWN);
        g8_prof_end(g, card, il, G8B_DOWN);
        G8_CNT(g, G8B_DOWN, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: down _ind refused (nslab=%d nrows=%d "
                   "ncols=%d type=%d)", il, card, nslab, ne, nf, sl[T_DE].type);
            return -1;
        }

        g8_prof_begin(g, card, il, G8B_WACC);
        if (g->ta_on) ta_begin(g, card, TA_X_WACC);
        rc = orn_moe_wacc_ind(dc->part, dc->dslot, dc->d_w, dc->d_cnt, ne);
        if (g->ta_on) ta_end(g, card, TA_X_WACC);
        g8_prof_end(g, card, il, G8B_WACC);
        G8_CNT(g, G8B_WACC, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: wacc_ind refused (n_embd=%d)", il, card, ne);
            return -1;
        }
        }
    } else if (fused) {        /* gate + up + SwiGLU for all ns experts in ONE launch.  The epilogue of
         * the batched kernel holds both row sums in lane 0, and silu(g)*u is
         * elementwise in the row index, so the SwiGLU is free. */
        g8_prof_begin(g, card, il, G8B_GU);
        if (g->ta_on) ta_begin(g, card, TA_GU);
        int rc = orn_moe_fused_swiglu(&gsl, &usl, sl[T_GE].type, dc->pn, dc->ma,
                                      ns, nf, ne, g->mfl_gu_r);
        if (g->ta_on) ta_end(g, card, TA_GU);
        g8_prof_end(g, card, il, G8B_GU);
        G8_CNT(g, G8B_GU, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: orn_moe_fused_swiglu refused (nslab=%d "
                   "nrows=%d ncols=%d)", il, card, ns, nf, ne);
            return -1;
        }
        /* down + weighted accumulate for all ns experts in ONE launch; the
         * chain runs in ascending slab order, i.e. the same association as the
         * per-expert loop's wacc. */
        g8_prof_begin(g, card, il, G8B_DOWN);
        if (g->ta_on) ta_begin(g, card, TA_DOWN);   /* fused: down+wacc */
        rc = orn_moe_fused_down(&dsl, sl[T_DE].type, dc->ma, &wsl, dc->part,
                                ns, ne, nf, 0, g->mfl_down_r);
        if (g->ta_on) ta_end(g, card, TA_DOWN);
        g8_prof_end(g, card, il, G8B_DOWN);
        G8_CNT(g, G8B_DOWN, 1);
        if (rc != 0) {
            g6_err(g, -6, "L%02d card %d: orn_moe_fused_down refused (nslab=%d "
                   "nrows=%d ncols=%d type=%d)", il, card, ns, ne, nf,
                   sl[T_DE].type);
            return -1;
        }
    } else {
        for (int i = 0; i < k; i++) {
            const int e = ids[i];
            if (e < 0 || e >= g->hp.n_expert) {
                g6_err(g, -6, "L%02d card %d: routed id %d out of range", il, card, e);
                return -1;
            }
            if ((e & 1) != card) continue;             /* the other card owns it */
            const size_t lo = (size_t)(e >> 1);
            const char *gp = G6_SL(g, card, il, T_GE) + lo * sl[T_GE].slab;
            const char *up = G6_SL(g, card, il, T_UE) + lo * sl[T_UE].slab;
            const char *dp = G6_SL(g, card, il, T_DE) + lo * sl[T_DE].slab;

            /* SwiGLU: gate/up are [512 rows x 2048] per expert, down is
             * [2048 rows x 512]; every width here has a native instantiation
             * (nb = 8, 8, 2). */
            g8_prof_begin(g, card, il, G8B_GU);
            if (g->ta_on) ta_begin(g, card, TA_GU);
            if (g6_gemv(g, gp, sl[T_GE].type, dc->pn, dc->ma, nf, ne, "exp_gate", il) != 0) return -1;
            if (g6_gemv(g, up, sl[T_UE].type, dc->pn, dc->mb, nf, ne, "exp_up", il) != 0) return -1;
            if (g->ta_on) { ta_end(g, card, TA_GU); ta_begin(g, card, TA_ACT); }
            orn_swiglu(dc->ma, dc->mb, dc->ma, nf);
            if (g->ta_on) ta_end(g, card, TA_ACT);
            g8_prof_end(g, card, il, G8B_GU);
            G8_CNT(g, G8B_GU, 3);
            g8_prof_begin(g, card, il, G8B_DOWN);
            if (g->ta_on) ta_begin(g, card, TA_DOWN);
            if (g6_gemv(g, dp, sl[T_DE].type, dc->ma, dc->mc, ne, nf, "exp_down", il) != 0) return -1;
            /* coarse (ta_on==1) folds wacc into `moe_down`; fine (2) splits it,
             * because the two launches are issued back to back and only the fine
             * mode is asking which of them the card actually waited on. */
            if (g->ta_on == 2) { ta_end(g, card, TA_DOWN); ta_begin(g, card, TA_WACC); }
            g8_prof_end(g, card, il, G8B_DOWN);
            G8_CNT(g, G8B_DOWN, 1);
            g8_prof_begin(g, card, il, G8B_WACC);
            g6_wacc_kernel<<<g6_grid(ne), 256>>>(dc->part, dc->mc, dc->mwsel + i, ne);
            if (g->ta_on) ta_end(g, card, g->ta_on == 2 ? TA_WACC : TA_DOWN);
            g8_prof_end(g, card, il, G8B_WACC);
            G8_CNT(g, G8B_WACC, 1);
        }
    }

    /* ---- shared expert (always computed, M8/M9/M10) -------------------- */
    g8_prof_begin(g, card, il, G8B_SHEXP);
    if (g->ta_on) ta_begin(g, card, TA_SHEXP);
    g6_dot_sigmoid_kernel<<<1, 256>>>(dc->pn,
                                      (const float *)G6_SL(g, card, il, T_GINP_SH),
                                      ne, dc->msg);
    /* G14: `moe_shexp` was one 48 us window holding five launches, so it could
     * not say whether the two 256-row gate/up GEMVs or the 2048-row down GEMV
     * owned the time.  The three GEMVs are now windowed on their own; the
     * remaining launches (sigmoid gate, swiglu, wacc) keep the `moe_shexp`
     * name.  ta_begin/ta_end only supports ONE open window per card, so these
     * are strictly sequential -- the outer window is closed right here. */
    if (g->ta_on) ta_end(g, card, TA_SHEXP);
    /* 256 rows of gate/up per card: batched exactly like the experts (nslab=1),
     * then down + wacc joining the partial sum that already holds the experts
     * (accumulate = 1 -> out[i] = fmaf(msg, down[i], out[i]), the same chain
     * moe.cu's per-expert wacc leaves behind). */
    mfl_ptrs gsh, ush, dsh, wsh;
    gsh.p[0] = (const void *)G6_SL(g, card, il, T_GSH);
    ush.p[0] = (const void *)G6_SL(g, card, il, T_USH);
    dsh.p[0] = (const void *)G6_SL(g, card, il, T_DSH);
    wsh.p[0] = (const void *)dc->msg;
    const int sh_fused = g->opt.moe_fused &&
                         g8_fuse_ok(sl[T_GSH].type, sl[T_USH].type, sl[T_DSH].type,
                                    ne, nfs / 2);
    int sh_done = 0;
    if (sh_fused) {
        if (g->ta_on) ta_begin(g, card, TA_SH_GATE);   /* fused swiglu+down */
        if (orn_moe_fused_swiglu(&gsh, &ush, sl[T_GSH].type, dc->pn, dc->mc,
                                 1, nfs / 2, ne, g->mfl_gu_r) == 0 &&
            orn_moe_fused_down(&dsh, sl[T_DSH].type, dc->mc, &wsh, dc->part,
                               1, ne, nfs / 2, 1, g->mfl_down_r) == 0)
            sh_done = 1;
        if (g->ta_on) ta_end(g, card, TA_SH_GATE);
    }
    if (!sh_done) {
        if (g->ta_on) ta_begin(g, card, TA_SH_GATE);
        if (g6_gemv(g, G6_SL(g, card, il, T_GSH), sl[T_GSH].type, dc->pn, dc->ma,
                    nfs / 2, ne, "shexp_gate", il) != 0) return -1;
        if (g->ta_on) ta_end(g, card, TA_SH_GATE);
        if (g->ta_on) ta_begin(g, card, TA_SH_UP);
        if (g6_gemv(g, G6_SL(g, card, il, T_USH), sl[T_USH].type, dc->pn, dc->mb,
                    nfs / 2, ne, "shexp_up", il) != 0) return -1;
        if (g->ta_on) ta_end(g, card, TA_SH_UP);
        if (g->ta_on) ta_begin(g, card, TA_SHEXP);
        orn_swiglu(dc->ma, dc->mb, dc->ma, nfs / 2);
        if (g->ta_on) ta_end(g, card, TA_SHEXP);
        if (g->ta_on) ta_begin(g, card, TA_SH_DN);
        if (g6_gemv(g, G6_SL(g, card, il, T_DSH), sl[T_DSH].type, dc->ma, dc->mc,
                    ne, nfs / 2, "shexp_down", il) != 0) return -1;
        if (g->ta_on) ta_end(g, card, TA_SH_DN);
        if (g->ta_on) ta_begin(g, card, TA_SHEXP);
        g6_wacc_kernel<<<g6_grid(ne), 256>>>(dc->part, dc->mc, dc->msg, ne);
        if (g->ta_on) ta_end(g, card, TA_SHEXP);
    }
    G8_CNT(g, G8B_SHEXP, sh_done ? 3 : 6);
    g8_prof_end(g, card, il, G8B_SHEXP);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g6_err(g, -6, "L%02d card %d emitters: %s", il, card, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

/* post_attention_norm on both cards: pn = rmsnorm(x, pnorm[L]).  The weight is
 * a replicated 8 KiB F32 vector, x is replicated, so both cards compute the
 * same pn bit for bit. */
static int g6_postnorm_both(orn_gpu2_model *g, int il)
{
    const int ne = g->hp.n_embd;
    const float eps = (float)g->hp.rms_eps;
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -1;
        const float *w = (const float *)G6_SL(g, c, il, T_PNORM);
        if (g->ta_on) ta_begin(g, c, TA_NORM_POST);
        orn_rmsnorm(dc->x, w, dc->pn, 1, ne, eps);
        if (g->ta_on) ta_end(g, c, TA_NORM_POST);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            g6_err(g, -7, "post_attention_norm L%02d card %d: %s", il, c,
                   cudaGetErrorString(e));
            return -1;
        }
    }
    return 0;
}

/* ======================================================= one decode step === */

/* G55: the one decode step, with `want_head`.  When want_head == 0 the
 * output_norm + LM head + logits D2H + the logits-side rendezvous are
 * skipped, and NOTHING ELSE changes: the 40 layers, every kernel, every
 * reduction and the KV append are the same calls in the same order.  That
 * is what makes the prefill loop below a new PATH and not a new model. */
/* ======================= G70: LAYER-MAJOR SUB-LAYER SCOPES ================
 * The token-major prefill runs, for each prompt position, all 40 layers, so
 * the residual stream of one position is the ONLY row in flight.  These two
 * functions are that layer body cut at its natural seam -- attention, then
 * MoE -- with every statement, operand and internal order untouched.
 *   g6_eval_token_int  calls them back to back          (token-major)
 *   g70_prefill_layer_major calls each for every token  (layer-major)
 */
static int g6_layer_attn(orn_gpu2_model *g, int il, int32_t pos)
{
    const int ne = g->hp.n_embd;
    g->ta_il = il;                 /* G31-H: the stride's clock */
    /* ---- attn_norm (only when dumping: the sub-layers norm internally) */
    if (g->dump_on) {
        char tag[32];
        for (int c = 0; c < 2; c++) {
            g6_card *dc = &g->d[c];
            if (g6_use(g, c) != 0) return -2;
            if (g->ta_on) ta_begin(g, c, TA_NORM_PRE);
            orn_rmsnorm(dc->x, (const float *)G6_SL(g, c, il, T_ANORM), dc->hn,
                        1, ne, (float)g->hp.rms_eps);
            if (g->ta_on) ta_end(g, c, TA_NORM_PRE);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                g6_err(g, -7, "dump attn_norm L%02d card %d: %s", il, c,
                       cudaGetErrorString(e));
                return -7;
            }
        }
        snprintf(tag, sizeof(tag), "L%02d_norm", il);
        if (g6_dump_dev(g, tag, g->d[0].hn, ne) != 0) return -9;
    }

    /* ---- dense sublayer on both cards, then ONE reduction ----------- */
    const double td = g6_now();
    for (int c = 0; c < 2; c++) {
        if (g->ta_on) {
            if (g6_use(g, c) != 0) return -2;
            ta_begin(g, c, TA_ATTN);
        }
        if (g6_dense(g, c, il, pos) != 0) return -5;
        if (g->ta_on) ta_end(g, c, TA_ATTN);
    }
    g->tm.dense_ms += (g6_now() - td) * 1e3;

    /* G11: the reduction window is marked on BOTH cards (it launches one
     * kernel per card), and the residual add is folded into the same name
     * so no launch of the step is left outside a window. */
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            ta_begin(g, c, TA_REDUCE);
        }
    if (g6_reduce(g, il, "dense", 0) != 0) return -9;
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            ta_end(g, c, TA_REDUCE);
        }
    if (g->dump_on) {
        char tag[32];
        snprintf(tag, sizeof(tag), "L%02d_attn", il);
        if (g6_dump_dev(g, tag, g->d[0].att, ne) != 0) return -9;
        memcpy(g->h_att, g->h_scr, sizeof(float) * (size_t)ne);
    }
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_begin(g, c, TA_RESID);
        orn_add(dc->x, dc->att, dc->x, ne);          /* residual 1 */
        if (g->ta_on) ta_end(g, c, TA_RESID);
    }

    /* ---- post_attention_norm on both cards -------------------------- */
    if (g6_postnorm_both(g, il) != 0) return -7;
    if (g->dump_on) {
        char tag[32];
        snprintf(tag, sizeof(tag), "L%02d_postnorm", il);
        if (g6_dump_dev(g, tag, g->d[0].pn, ne) != 0) return -9;
    }

    G8_MARK(g);        /* G16b: dense_end -- card 0 device + host span */
    return 0;
}

static int g6_layer_moe(orn_gpu2_model *g, int il)
{
    const int ne = g->hp.n_embd;
    const int k  = g->hp.n_expert_used;
    /* ---- MoE: route once on card 0, then dispatch ------------------- */
    const double tm = g6_now();
    {
        g6_card *c0 = &g->d[0];
        if (g6_use(g, 0) != 0) return -2;
        /* G8b: with the device-side selection BOTH cards route themselves --
         * the router is replicated on both cards and pn is bit-identical, so
         * route_topk_kernel (deterministic) yields the same top-8 on each,
         * with no exchange.  That is exactly why the host no longer needs to
         * see the ids, and the per-layer blocking readback goes away. */
        /* --moe-ab compares the two paths on the HOST ids, so it must keep
         * the readback: with devsel the readback is skipped and pin_wsel
         * would be stale, i.e. the A/B would compare against the wrong
         * weights. */
        const int devsel = !g->ab_on &&
                           ((g->opt.moe_fused && g->devroute) ||
                            (!g->opt.moe_fused && g->legacy_ind));            const int nroute = devsel ? 2 : 1;
        int rerr = 0;
        for (int c = 0; c < nroute && rerr == 0; c++) {
            g6_card *cc = &g->d[c];
            if (g6_use(g, c) != 0) return -2;
            g8_prof_begin(g, c, il, G8B_ROUTE);
            /* G14: the router is TWO kernels -- a 256x2048 F32 GEMV and a
             * single-warp top-k -- and `moe_route` billed them together at
             * 81 us/layer.  They are windowed separately so the account
             * says which one it is; the calls themselves are the same two
             * statements, in the same order, as orn_moe_route() (see
             * moe.cu's orn_moe_route_mv / orn_moe_route_topk).  Markers
             * are strictly sequential here: ta_begin/ta_end allows only
             * one open window per card, so no nesting. */
            if (g->ta_on) ta_begin(g, c, TA_ROUTE_MV);
            /* G48: ORNITH_ROUTE_FUSE>0 runs route_mv and route_topk as ONE
             * kernel, so there is nothing to window apart -- the whole
             * thing is billed to TA_ROUTE_MV and TA_ROUTE_TOPK stays empty.
             * Every other mode is the G14 pair, unchanged. */
            if (orn_moe_route_fused(cc->pn, (const float *)G6_SL(g, c, il, T_GINP),
                                    g->hp.n_expert, ne, k, cc->mlogits,
                                    cc->midx, cc->mwsel)) {
                if (g->ta_on) ta_end(g, c, TA_ROUTE_MV);
            } else {
                orn_moe_route_mv(cc->pn, (const float *)G6_SL(g, c, il, T_GINP),
                                 g->hp.n_expert, ne, cc->mlogits);
                if (g->ta_on) ta_end(g, c, TA_ROUTE_MV);
                if (g->ta_on) ta_begin(g, c, TA_ROUTE_TOPK);
                orn_moe_route_topk(cc->mlogits, g->hp.n_expert, k, cc->midx, cc->mwsel);
                if (g->ta_on) ta_end(g, c, TA_ROUTE_TOPK);
            }
            const cudaError_t ec = cudaGetLastError();
            g8_prof_end(g, c, il, G8B_ROUTE);
            G8_CNT(g, G8B_ROUTE, 2);        /* matvec_f32 + top-k */
            if (ec != cudaSuccess) {
                g6_err(g, -6, "route L%02d card %d: %s", il, c,
                       cudaGetErrorString(ec));
                rerr = -1;
            }
        }
        if (rerr != 0) return -6;
        /* The whole point of devroute, as a number the window can read:
         * devroute=1 -> ZERO blocking host calls in this layer, so the
         * router cannot drain card 0's queue (that drain is the ~20 ms the
         * G12 time account moved from `reduce` to `moe_route`). */
        if (g->opt.moe_profile) {
            fprintf(stderr, "MOE_SYNC|L=%02d|devroute=%d|blocking_d2h=%d"
                            "|blocking_h2d=%d|host_sync_per_layer=%d\n",
                    il, g->devroute, g->devroute ? 0 : 2,
                    g->devroute ? 0 : 1, g->devroute ? 0 : 1);
            fflush(stderr);
        }

        if (!devsel) {
            /* Legacy: the host builds the slab pointers, so it has to see the
             * ids -- ONE drain of card 0 per layer.  Two blocking
             * cudaMemcpy() used to pay two driver round trips AND two stream
             * drains for 32 bytes each; g->pin_idx / g->pin_wsel are pinned,
             * so both copies can be issued async and share ONE sync.  The
             * drain itself stays: it is the price of not having device-side
             * dispatch (which needs --moe-fused, and that is still wrong
             * end-to-end), so `moe_route`'s host span is expected to remain
             * the one irreducible host stall in the token. */
            const double trb = g6_now();
            /* G11: card 0's ROLE window stays OPEN across the readback, so
             * the host_span of `moe_route` includes the stall while its
             * device_span does not -- the difference is exactly the
             * readback, reported as starv. */
            if (g6_use(g, 0) != 0) return -2;
            if (g->ta_on) ta_begin(g, 0, TA_ROUTE);
            cudaError_t e = cudaMemcpyAsync(g->pin_idx, c0->midx,
                                           sizeof(int32_t) * (size_t)k,
                                           cudaMemcpyDeviceToHost, 0);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(g->pin_wsel, c0->mwsel,
                                    sizeof(float) * (size_t)k,
                                    cudaMemcpyDeviceToHost, 0);
            if (e == cudaSuccess) e = cudaStreamSynchronize(0);
            if (e != cudaSuccess) { g6_err(g, -9, "route ids L%02d: %s", il, cudaGetErrorString(e)); return -9; }
            if (g->ta_on) {
                if (g6_use(g, 0) != 0) return -2;
                ta_end(g, 0, TA_ROUTE);
            }
            if (g6_use(g, 1) != 0) return -2;
            if (g->ta_on) ta_begin(g, 1, TA_ROUTE);
            g6_card *c1 = &g->d[1];
            e = cudaMemcpyAsync(c1->mwsel, g->pin_wsel, sizeof(float) * (size_t)k,
                                cudaMemcpyHostToDevice, 0);
            if (g->ta_on) ta_end(g, 1, TA_ROUTE);
            if (e != cudaSuccess) { g6_err(g, -9, "route wsel H2D: %s", il, cudaGetErrorString(e)); return -9; }
            g->tm.reduce_kib += (double)(sizeof(int32_t) * k + 2 * sizeof(float) * k) / 1024.0;
            g8_prof_host_add(g, G8B_RB, (g6_now() - trb) * 1e3);
            G8_CNT(g, G8B_RB, 1);
        }
    }        for (int c = 0; c < 2; c++)
        if (g6_moe(g, c, il, g->pin_idx, k) != 0) return -6;

    g8_prof_begin(g, 0, il, G8B_REDUCE);
    g8_prof_begin(g, 1, il, G8B_REDUCE);
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            ta_begin(g, c, TA_REDUCE);
        }
    if (g6_reduce(g, il, "moe", 1) != 0) return -9;
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            ta_end(g, c, TA_REDUCE);
        }
    g8_prof_end(g, 1, il, G8B_REDUCE);
    g8_prof_end(g, 0, il, G8B_REDUCE);
    G8_CNT(g, G8B_REDUCE, 2);
    if (g->dump_on) {
        char tag[32];
        snprintf(tag, sizeof(tag), "L%02d_moe", il);
        if (g6_dump_dev(g, tag, g->d[0].part, ne) != 0) return -9;
        memcpy(g->h_moe, g->h_scr, sizeof(float) * (size_t)ne);
    }
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_begin(g, c, TA_RESID);
        orn_add(dc->x, dc->part, dc->x, ne);          /* residual 2 */
        if (g->ta_on) ta_end(g, c, TA_RESID);
    }
    G8_MARK(g);        /* G16b: resid_end -- closes the MoE window */
    g->tm.moe_ms += (g6_now() - tm) * 1e3;

    if (g->dump_on) {
        char tag[32];
        snprintf(tag, sizeof(tag), "L%02d_h", il);
        if (g6_dump_dev(g, tag, g->d[0].x, ne) != 0) return -9;
        if (g6_dump_identity(g, il) != 0) return -10;
        memcpy(g->h_prev, g->h_scr, sizeof(float) * (size_t)ne);
    }

    if (g->opt.verbose) {
        fprintf(stderr, "INFO|g6_layer|L=%02d|type=%s|ids=",
                il, g6_is_full_attn(il) ? "full_attn" : "deltanet");
        if (g->devroute) fprintf(stderr, "(device-side)");
        else for (int i = 0; i < k; i++) fprintf(stderr, "%s%d", i ? "," : "", g->pin_idx[i]);
        fprintf(stderr, "\n");
    }
    return 0;
}

/* G70: output_norm + the TP2 LM head + the logits D2H, lifted out of the
 * token body unchanged so a caller that did NOT just walk the 40 layers can
 * still run the head on one residual row (the layer-major sweep ends with
 * every position complete at once, so only the last one wants a head).
 * t0 is the token-start reading the HOST_TAIL issue span is measured from. */
static int g6_head_lm(orn_gpu2_model *g, double t0, float *logits,
                      int32_t logits_cap)
{
    const int ne = g->hp.n_embd;
    (void)logits_cap;              /* the capacity check stays in the caller */
    for (int c = 0; c < 2; c++) {
    g6_card *dc = &g->d[c];
    if (g6_use(g, c) != 0) return -2;
    if (g->ta_on) ta_begin(g, c, TA_FNORM);
    orn_rmsnorm(dc->x, dc->d_outnorm, dc->fn, 1, ne, (float)g->hp.rms_eps);
    if (g->ta_on) ta_end(g, c, TA_FNORM);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g6_err(g, -7, "output_norm card %d: %s", c, cudaGetErrorString(e));
        return -7;
    }
    }
    /* each card owns half of the vocabulary: no reduction, no exchange, the
     * two halves are simply concatenated on the host. */
    {
    const ornith_tensor *tout = g->m->output;
    const int ty = (int)tout->type;
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_begin(g, c, TA_LMHEAD);
        if (g6_gemv(g, dc->d_lmhead, ty, dc->fn, dc->d_lmout, g->nv_half, ne,
                    "output.weight", -1) != 0) return -8;
        if (g->ta_on) ta_end(g, c, TA_LMHEAD);
    }
    /* G31-G: this is the last launch of the token (the LM head GEMV of both
     * cards has just been issued), so entry -> here is the host's launch-issue
     * span: no wait of any kind happens inside it except the blocking
     * embedding H2D, which the account already reports separately as TA_EMB
     * host time. */
    if (g->ht_on) g->ht_issue_total = (g6_now() - t0) * 1e3;
    float *land = g->sample_async ? g->h_logits_pin : logits;
    const double ht_t0 = g->ht_on ? g6_now() : 0.0;
    const int seq = g->spin_on ? ++g->aseq : 0;
    if (g->ht_on) {
        g->ht_issue = 0; g->ht_query = 0; g->ht_gather = 0;
        g->ht_spin[0] = 0; g->ht_spin[1] = 0;
        for (int c = 0; c < 2; c++) { g->ht_setdev[c] = 0; g->ht_drain[c] = 0; }
    }
    for (int c = 0; c < 2; c++) {
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        /* G11: `sample` is the logits D2H.  The top-k/argmax themselves run
         * in the CLI (main_gpu2.cu) AFTER this function returns, i.e. they
         * are outside tm.wall_ms entirely -- see ta_flush's note. */
        if (g->ta_on) ta_begin(g, c, TA_SAMPLE);
        cudaError_t e;
        if (g->sample_async) {
            /* G31-B: issue, do not wait.  The destination is pinned, so the
             * copy is a straight DMA -- no driver staging buffer and no
             * per-chunk host round trip, which is what the 4.2 ms of
             * `sample` host time mostly was. */
            e = cudaMemcpyAsync(land + (size_t)c * (size_t)g->nv_half,
                                dc->d_lmout,
                                sizeof(float) * (size_t)g->nv_half,
                                cudaMemcpyDeviceToHost, 0);
            if (e == cudaSuccess) e = cudaEventRecord(g->sample_ev[c], 0);
            if (e == cudaSuccess && g->spin_on) {
                /* stream-ordered after the copy: publishes only once the
                 * copy has retired. */
                g31_publish_kernel<<<1, 1>>>(g->hseqdev[c], c ? 32 : 0, seq);
                e = cudaGetLastError();
            }
        } else {
            e = cudaMemcpy(land + (size_t)c * (size_t)g->nv_half,
                           dc->d_lmout,
                           sizeof(float) * (size_t)g->nv_half,
                           cudaMemcpyDeviceToHost);
        }
        if (g->ta_on) ta_end(g, c, TA_SAMPLE);
        if (e != cudaSuccess) {
            g6_err(g, -2, "logits D2H card %d: %s", c, cudaGetErrorString(e));
            return -2;
        }
    }
    if (g->ht_on) g->ht_issue += (g6_now() - ht_t0) * 1e3;

    /* ---- G31-A: THE TOKEN-BOUNDARY ALIGNMENT, EXPLICIT -----------------
     * This is the point at which the side effect of the two blocking
     * copies above -- both devices drained, therefore both timelines back
     * in step -- is stated outright instead of inherited.  Step A keeps
     * those copies, so today this costs what an already-empty stream
     * costs; when the copies become asynchronous it is the only thing
     * keeping G7's rseq rendezvous honest.  See g6_token_align(). */
    /* ---- G31-D: bounded host spin, no CUDA call on the wait path -----
     * Fallback is the old drain and it is taken on timeout, so a run that
     * reports spin_warn=0 is a run where the flag alone did the work. */
    if (g->spin_on) {
        for (int k = 0; k < 2; k++) {
            const int c = g->align_rev ? (1 - k) : k;
            volatile int *fp = g->hseq + (c ? 32 : 0);
            const double s0 = g->ht_on ? g6_now() : 0.0;
            long it = 0;
            int fell_back = 0;
            while (*fp < seq) {
                if ((++it & 8191) == 0) {
                    double el;
                    { const double n = g6_now(); el = (n - s0) * 1e3; }
                    if (el > 200.0) {
                        g->spin_warn++;
                        fell_back = 1;
                        fprintf(stderr, "G31_SPIN|WARN|card=%d|seq=%d|"
                                        "elapsed_ms=%.1f|bound_ms=200|"
                                        "fallback=cudaDeviceSynchronize\n",
                                c, seq, el);
                        fflush(stderr);
                        break;
                    }
                }
            }
            if (fell_back) {
                if (g6_use(g, c) != 0) return -2;
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    g6_err(g, -12, "spin fallback drain card %d: %s", c,
                           cudaGetErrorString(cudaGetLastError()));
                    return -12;
                }
            }
            if (g->ht_on) g->ht_spin[c] += (g6_now() - s0) * 1e3;
        }
    }
    for (int c = 0; c < 2; c++) {
        if (g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_begin(g, c, TA_ALIGN);
    }
    if (g6_token_align(g, "token") != 0) return -11;
    for (int c = 0; c < 2; c++) {
        if (g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_end(g, c, TA_ALIGN);
    }

    /* G31-B: the alignment above is what makes the asynchronous copies safe
     * to read, so CHECK that it did -- an event query is free and a silent
     * "assumed retired" is exactly the class of bug G28 was.  Only then may
     * the host touch the pad. */
    if (g->sample_async) {
        const double ht_q0 = g->ht_on ? g6_now() : 0.0;
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            const cudaError_t q = cudaEventQuery(g->sample_ev[c]);
            if (q != cudaSuccess) {
                g6_err(g, -2, "logits D2H card %d still pending after the token "
                              "alignment (%s): the barrier is not doing what it "
                              "is documented to do", c, cudaGetErrorString(q));
                return -2;
            }
        }
        if (g->ht_on) g->ht_query += (g6_now() - ht_q0) * 1e3;
        const double ht_g0 = g->ht_on ? g6_now() : 0.0;
        memcpy(logits, g->h_logits_pin,
               sizeof(float) * (size_t)g->hp.n_vocab);
        if (g->ht_on) g->ht_gather += (g6_now() - ht_g0) * 1e3;
    }
    }
    return 0;
}

static int g6_eval_token_int(orn_gpu2_model *g, int32_t token, int32_t pos,
                             float *logits, int32_t logits_cap, int want_head)
{
    if (!g) return -1;
    g->last_err[0] = 0;
    if (want_head && (!logits || logits_cap < g->hp.n_vocab)) {
        g6_err(g, -1, "logits buffer too small: cap=%d need=%d", logits_cap, g->hp.n_vocab);
        return -1;
    }
    if (pos != g->n_used) {
        g6_err(g, -1, "pos=%d but %d position(s) consumed", pos, g->n_used);
        return -1;
    }
    if (pos >= g->opt.n_ctx) { g6_err(g, -1, "pos=%d >= n_ctx=%d", pos, g->opt.n_ctx); return -1; }

    const int ne = g->hp.n_embd;
    const int nl = g->hp.n_layer;
    const int k  = g->hp.n_expert_used;
    const double t0 = g6_now();
    memset(&g->tm, 0, sizeof(g->tm));
    g8_prof_reset(g);
    g8_lin_reset(g);            /* G16: same window list, per launch SITE */
    /* G11: zero the per-token account and put down each card's base event
     * BEFORE its first launch.  t0 is the same host reading wall_ms uses, so
     * pre/span/post sum back to wall instead of to some other clock's idea
     * of the token. */
    ta_tok_reset(g);
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            ta_tok_begin(g, c, t0);
        }

    /* ---- G31-G: issue-cost probe on an EMPTY queue ----------------------
     * Runs before any real work of this token, right after the previous token's
     * alignment drained both devices, which is the only moment in the run when
     * the queue is known to be empty.  First 10 vs last 10 separates "slow issue
     * path" from "queue is full and the call blocks". */
    if (g->issue_probe > 0 && pos == 1) {
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            const int N = g->issue_probe;
            double first10 = 0.0, last10 = 0.0, tot0 = g6_now();
            for (int i = 0; i < N; i++) {
                const double ti = g6_now();
                g31_nop_kernel<<<1, 1>>>((int *)g->d[c].x);
                const double dt = (g6_now() - ti) * 1e3;
                if (i < 10) first10 += dt;
                if (i >= N - 10) last10 += dt;
            }
            const double tot = (g6_now() - tot0) * 1e3;
            fprintf(stderr, "G31_ISSUE|card=%d|n=%d|total_us=%.1f|per_launch_us=%.2f|"
                            "first10_us=%.2f|last10_us=%.2f|queue=empty_at_start\n",
                    c, N, tot, tot / (double)N, first10 / 10.0, last10 / 10.0);
            fflush(stderr);
        }
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) return -2;
            if (cudaDeviceSynchronize() != cudaSuccess) return -2;
        }
    }

    /* ---- embedding on both cards (same bytes, same kernel) -------------- */
    for (int c = 0; c < 2; c++) {
        if (g->ta_on && g6_use(g, c) != 0) return -2;
        if (g->ta_on) ta_begin(g, c, TA_EMB);
        if (g6_embed(g, c, token) != 0) return -3;
        if (g->ta_on) ta_end(g, c, TA_EMB);
    }

    if (g->dump_on) {
        if (g6_dump_dev(g, "embd", g->d[0].x, ne) != 0) return -9;
        memcpy(g->h_prev, g->h_scr, sizeof(float) * (size_t)ne);
    }

    for (int il = 0; il < nl; il++) {
        /* G70: the layer body is two named scopes now.  Token-major calls
         * them back to back, exactly as before; the layer-major prefill
         * sweep calls each of them for every token of the layer before the
         * other.  Same statements, same order inside a token. */
        {
            const int arc = g6_layer_attn(g, il, pos);
            if (arc != 0) return arc;
        }
        {
            const int mrc = g6_layer_moe(g, il);
            if (mrc != 0) return mrc;
        }
    }
    g->n_used = pos + 1;

    /* ---- G55: a prefill position is DONE here -------------------------
     * There is no output_norm, no LM head GEMV and no logits D2H.  Those
     * are 248320 Q6_K rows per card -- 208 MiB of weights read per card
     * per position -- and the only consumer of the number they produce is
     * the sampler, which runs once at the END of the prompt. */
    if (!want_head) {
        g->tm.wall_ms = (g6_now() - t0) * 1e3;
        cudaSetDevice(g->d[0].id);
        return 0;
    }

    /* ---- output_norm + TP2 LM head -------------------------------------
     * G70: the body moved to g6_head_lm() verbatim, so the layer-major
     * prefill sweep can run it on the LAST position's residual row without
     * walking the 40 layers again.  Operands and order are unchanged. */
    const double th = g6_now();
    {
        const int hrc = g6_head_lm(g, t0, logits, logits_cap);
        if (hrc != 0) return hrc;
    }
    g->tm.head_ms += (g6_now() - th) * 1e3;
    const double t_end = g6_now();
    g->tm.wall_ms  = (t_end - t0) * 1e3;
    /* G31-C: one line per token, all host-clock.  `d2h_wait_us` must be the thing
     * that accounts for the idle-GPU tail; if it is NOT, the tail is outside this
     * function and belongs to the CLI (whose own argmax is measured separately,
     * as TIME_ACCT_HOST|per_step_ms). */
    if (g->ht_on) {
        const double sd = g->ht_setdev[0] + g->ht_setdev[1];
        const double dr = g->ht_drain[0] + g->ht_drain[1];
        fprintf(stderr, "HOST_TAIL|pos=%d|wall_ms=%.3f|setdev0_us=%.1f|"
                        "drain0_us=%.1f|setdev1_us=%.1f|drain1_us=%.1f|"
                        "copy_issue_us=%.1f|event_query_us=%.1f|pad_gather_us=%.1f|"
                        "d2h_wait_us=%.1f|async=%d|spin=%d|spin0_us=%.1f|"
                        "spin1_us=%.1f|spin_warn=%ld|issue_total_us=%.1f\n",
                pos, g->tm.wall_ms, g->ht_setdev[0], g->ht_drain[0],
                g->ht_setdev[1], g->ht_drain[1], g->ht_issue, g->ht_query,
                g->ht_gather, sd + dr, g->sample_async, g->spin_on,
                g->ht_spin[0], g->ht_spin[1], g->spin_warn, g->ht_issue_total);
        fflush(stderr);
    }
    /* G11: resolve the two timelines and print the account.  wall_ms is taken
     * BEFORE the flush on purpose: the flush is instrumentation cost. */
    ta_flush(g, t0, t_end, pos);
    orn_ap_flush(pos);                /* G15: the attn sub-segment split */
    g8_prof_report(g, pos, nl);       /* G8: the 6-bucket MoE breakdown */
    g8_lin_report(g, pos, nl);        /* G16: per-site launch inventory */

    if (g->dump_on) {
        if (g6_dump_dev(g, "final_norm", g->d[0].fn, ne) != 0) return -9;
        if (g6_dump_raw(g, "logits", logits, 1, g->hp.n_vocab) != 0) return -9;
        g->dump_rows++;
        g6_dump_manifest(g);
    }

    if (g->opt.verbose) {
        fprintf(stderr,
                "INFO|g6_step|pos=%d|tok=%d|wall=%.1f ms|dense=%.1f moe=%.1f "
                "sync=%.1f head=%.1f|reduce=%ld|gemv=%ld|launch=%ld|wire=%.1f KiB|red=%s%s\n",
                pos, token, g->tm.wall_ms, g->tm.dense_ms, g->tm.moe_ms,
                g->tm.sync_ms, g->tm.head_ms, g->tm.n_reduce, g->tm.n_gemv,
                g->tm.n_launch,
                g->tm.reduce_kib, g->rmode == 2 ? "zc" : "bounce",
                g->dump_on ? "|dump=on" : "");
    }
    if (g->dump_on && g->opt.verbose) {
        fprintf(stderr, "INFO|g6_dump|row=%lld|identity_max_err=%.3e\n",
                (long long)(g->dump_rows - 1), g->dump_max_err);
    }
    cudaSetDevice(g->d[0].id);
    return 0;
}








/* ========================= G71: BATCHED MoE FOR THE LAYER SWEEP ============
 * ORNITH_PREFILL_BATCH_MOE=1 (DEFAULT since G74; =0 is the reference path)
 * replaces the n per-position g6_moe()
 * calls of one layer with ONE batched MoE per (layer, card):
 *
 *   route    still per position, same two kernels, same order (the router is a
 *            256x2048 GEMV and a top-k; batching it is a different unit), but
 *            this card's top-k lands in ridx[i*k .. i*k+k).
 *   group    orn_moe_group(): counting sort of the n*k routed pairs into one
 *            contiguous segment per LOCAL expert (EP2, local id = e>>1), so the
 *            expert GEMMs become one grid over all 128 of them.
 *   gemm     orn_gemm_q4k_rows / _q6k_rows: grid = (N/BN, mtiles, 128) -- the
 *            weights are streamed once per M-tile instead of once per token.
 *   swiglu   orn_moe_swiglu() over the gathered rows.
 *   down     the same rows entry point, addressed through slot[] (the padded
 *            per-expert row of the activation buffer), so no re-gather.
 *   scatter  orn_moe_scatter(): Y[t] += w * down, back onto n token rows.
 *   shared   also batched (n rows x 256 out is a plain M=n GEMM), replacing the
 *            ~5 launches per position the shared expert costs today.
 *
 * The result of one layer is n rows of n_embd per card.  The per-position
 * reduction and the residual add are UNCHANGED: the tail points dc->part at row
 * i of the batched result and calls the very same g6_reduce(g, il, "moe", 1)
 * and orn_add(), in the same order, once per position.  Nothing about the
 * residual/reduce contract moves, and no kernel is added to the decode path.
 *
 * This path is NOT bit-identical to the per-position one -- fp32 addition of
 * the 8 routed experts happens in a different order (and the scatter uses
 * atomicAdd) -- which is the ruling G58 section 6 already made for a real
 * batch: GEN32 EQUAL plus KV rel_l2 < 1e-5, not a byte match.
 * ========================================================================= */

/* sigmoid gate for EVERY token row: one block per row, blockDim 256, the same
 * stride-block / warp-shuffle reduction tree and the same g6_sigmoid() as
 * g6_dot_sigmoid_kernel(), so row i gets the value the per-token kernel had. */
__global__ void g71_dot_sigmoid_rows_kernel(const float *__restrict__ x,
                                            const float *__restrict__ g,
                                            int n, int nrow,
                                            float *__restrict__ out)
{
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= nrow) return;
    const float *xr = x + (size_t)row * (size_t)n;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float a = 0.f;
    for (int i = tid; i < n; i += blockDim.x) a = fmaf(xr[i], g[i], a);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (lane == 0) red[warp] = a;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        a = (lane < nw) ? red[lane] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) out[row] = g6_sigmoid(a);
    }
}

/* global routed id -> this card's LOCAL expert id (EP2 splits on e & 1).
 * -1 marks "the other card owns it", which orn_moe_group() ignores. */
__global__ void g71_ep2_local_kernel(const int32_t *__restrict__ idx, int n,
                                     int card, int32_t *__restrict__ out)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const int e = idx[i];
        out[i] = (e >= 0 && (e & 1) == card) ? (e >> 1) : -1;
    }
}

/* y[t][:] = fmaf(w[t], d[t][:], y[t][:]) -- the shared expert joins the expert
 * partial with the same fmaf form g6_wacc_kernel() uses, one row per token. */
__global__ void g71_wacc_rows_kernel(float *__restrict__ y,
                                     const float *__restrict__ d,
                                     const float *__restrict__ w,
                                     int nrow, int ncol)
{
    const size_t n = (size_t)nrow * (size_t)ncol;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / (size_t)ncol;
        y[i] = fmaf(w[t], d[i], y[i]);
    }
}

/* ---- the per-card scratch of the batched path ---------------------------
 * Two independent groups, so a layer that needs more rows per expert never
 * throws away the route results that were already computed:
 *   rowgroup (depends on n)     ridx/lidx/rw/tok/slot/w, Yb, Sg, Su, Sd, Smsg
 *   capgroup (depends on cap)   Gg, Ug, Dg
 * Everything is freed when the layer sweep exits, including every error path. */
typedef struct {
    int      cap;         /* rows per expert the capgroup is sized for        */
    int      nrow;        /* tokens the rowgroup is sized for                 */
    int32_t *cnt, *off, *cur, *tok, *slot, *ridx, *lidx;
    int32_t *pad;         /* nex_c+1 per-expert PADDED PREFIX (G73)          */
    int32_t *pdst;        /* n*k pair -> its row in Gg/Dg, -1 = other card   */
    float   *w, *rw;
    float   *Yb;          /* n x n_embd   batched MoE output, this card       */
    float   *Sg, *Su;     /* n x n_ff_shexp/2  shared-expert gate/up          */
    float   *Sd;          /* n x n_embd        shared-expert down             */
    float   *Smsg;        /* n                 shared-expert sigmoid scalars  */
    float   *Gg, *Ug;     /* cap x 128 x n_ff  expert gate/up                 */
    float   *Dg;          /* cap x 128 x n_embd expert down                   */
    int32_t *h_cnt;       /* pinned landing pad for cnt[] (129 ints)          */
    int32_t *h_pad, *h_off; /* pinned padoff[] / off[] from orn_moe_pad_off() */
} g71_buf;

static void g71_buf_free(g71_buf *b)
{
    if (b->cnt)   cudaFree(b->cnt);
    if (b->off)   cudaFree(b->off);
    if (b->cur)   cudaFree(b->cur);
    if (b->tok)   cudaFree(b->tok);
    if (b->slot)  cudaFree(b->slot);
    if (b->pad)   cudaFree(b->pad);
    if (b->pdst)  cudaFree(b->pdst);
    if (b->ridx)  cudaFree(b->ridx);
    if (b->lidx)  cudaFree(b->lidx);
    if (b->w)     cudaFree(b->w);
    if (b->rw)    cudaFree(b->rw);
    if (b->Yb)    cudaFree(b->Yb);
    if (b->Sg)    cudaFree(b->Sg);
    if (b->Su)    cudaFree(b->Su);
    if (b->Sd)    cudaFree(b->Sd);
    if (b->Smsg)  cudaFree(b->Smsg);
    if (b->Gg)    cudaFree(b->Gg);
    if (b->Ug)    cudaFree(b->Ug);
    if (b->Dg)    cudaFree(b->Dg);
    if (b->h_cnt) cudaFreeHost(b->h_cnt);
    if (b->h_pad) cudaFreeHost(b->h_pad);
    if (b->h_off) cudaFreeHost(b->h_off);
    memset(b, 0, sizeof(*b));
}

#define G71_MALLOC(p, nbytes)                                                 \
    do {                                                                      \
        if (cudaMalloc((void **)&(p), (nbytes)) != cudaSuccess) { (p) = 0; }  \
    } while (0)

/* The n-dependent group.  Re-allocated only when `n` changes, so the route
 * results written into ridx/rw survive a capgroup growth within one call. */
static int g71_alloc_rows(g71_buf *b, int n, int k, int ne, int nsh)
{
    if (b->nrow == n && b->ridx) return 0;
    if (b->tok)   { cudaFree(b->tok);  b->tok = 0; }
    if (b->slot)  { cudaFree(b->slot); b->slot = 0; }
    if (b->pdst)  { cudaFree(b->pdst); b->pdst = 0; }
    if (b->w)     { cudaFree(b->w);    b->w = 0; }
    if (b->ridx)  { cudaFree(b->ridx); b->ridx = 0; }
    if (b->lidx)  { cudaFree(b->lidx); b->lidx = 0; }
    if (b->rw)    { cudaFree(b->rw);   b->rw = 0; }
    if (b->Yb)    { cudaFree(b->Yb);   b->Yb = 0; }
    if (b->Sg)    { cudaFree(b->Sg);   b->Sg = 0; }
    if (b->Su)    { cudaFree(b->Su);   b->Su = 0; }
    if (b->Sd)    { cudaFree(b->Sd);   b->Sd = 0; }
    if (b->Smsg)  { cudaFree(b->Smsg); b->Smsg = 0; }
    if (!b->cnt)  G71_MALLOC(b->cnt, sizeof(int32_t) * 129);
    if (!b->off)  G71_MALLOC(b->off, sizeof(int32_t) * 129);
    if (!b->cur)  G71_MALLOC(b->cur, sizeof(int32_t) * 129);
    if (!b->pad)  G71_MALLOC(b->pad, sizeof(int32_t) * 129);
    if (!b->h_cnt) {
        if (cudaMallocHost((void **)&b->h_cnt, sizeof(int32_t) * 129) != cudaSuccess)
            b->h_cnt = 0;
    }
    if (!b->h_pad) {
        if (cudaMallocHost((void **)&b->h_pad, sizeof(int32_t) * 129) != cudaSuccess)
            b->h_pad = 0;
    }
    if (!b->h_off) {
        if (cudaMallocHost((void **)&b->h_off, sizeof(int32_t) * 129) != cudaSuccess)
            b->h_off = 0;
    }
    const size_t nk = (size_t)n * (size_t)k;
    G71_MALLOC(b->tok,  sizeof(int32_t) * nk);
    G71_MALLOC(b->slot, sizeof(int32_t) * nk);
    G71_MALLOC(b->w,    sizeof(float) * nk);
    G71_MALLOC(b->ridx, sizeof(int32_t) * nk);
    G71_MALLOC(b->lidx, sizeof(int32_t) * nk);
    G71_MALLOC(b->rw,   sizeof(float) * nk);
    G71_MALLOC(b->pdst, sizeof(int32_t) * nk);
    G71_MALLOC(b->Yb,   sizeof(float) * (size_t)n * (size_t)ne);
    G71_MALLOC(b->Sg,   sizeof(float) * (size_t)n * (size_t)nsh);
    G71_MALLOC(b->Su,   sizeof(float) * (size_t)n * (size_t)nsh);
    G71_MALLOC(b->Sd,   sizeof(float) * (size_t)n * (size_t)ne);
    G71_MALLOC(b->Smsg, sizeof(float) * (size_t)n);
    if (!b->cnt || !b->off || !b->cur || !b->h_cnt || !b->tok || !b->slot ||
        !b->w || !b->ridx || !b->lidx || !b->rw || !b->Yb || !b->Sg ||
        !b->Su || !b->Sd || !b->Smsg || !b->pad || !b->pdst ||
        !b->h_pad || !b->h_off) {
        b->nrow = 0;
        return -1;
    }
    b->nrow = n;
    return 0;
}

/* The row-dependent group: the gathered activation rows of both MoE GEMMs.
 * G73: `rows` is the REAL total of the per-expert padded prefixes
 * (padoff[nex_c]), not "cap slabs of 128".  The name b->cap is kept for the
 * allocation high-water mark only. */
static int g71_alloc_cap(g71_buf *b, int rows, int nf, int ne)
{
    const int cap = rows;
    if (b->cap >= cap && b->Gg) return 0;
    if (rows < b->cap) return 0;                 /* grow only, never shrink  */
    if (b->Gg) { cudaFree(b->Gg); b->Gg = 0; }
    if (b->Ug) { cudaFree(b->Ug); b->Ug = 0; }
    if (b->Dg) { cudaFree(b->Dg); b->Dg = 0; }
    const size_t rows_ = (size_t)rows;           /* G73: exact, no 128 factor */
    G71_MALLOC(b->Gg, sizeof(float) * rows_ * (size_t)nf);
    G71_MALLOC(b->Ug, sizeof(float) * rows_ * (size_t)nf);
    G71_MALLOC(b->Dg, sizeof(float) * rows_ * (size_t)ne);
    b->cap = cap;
    if (!b->Gg || !b->Ug || !b->Dg) { b->cap = 0; return -1; }
    return 0;
}

/* plain M-row GEMM against one slab (N rows of the weight, K deep) */
static int g71_gemm(const void *W, int type, int wrow_blocks, const float *X,
                    float *Y, int M, int N, int K)
{
    if (type == 12)
        return orn_gemm_q4k_ex(W, wrow_blocks, X, Y, M, N, K, 0);
    if (type == 14)
        return orn_gemm_q6k_ex(W, wrow_blocks, X, Y, M, N, K, 0);
    return -1;
}

/* token-gathered / expert-batched GEMM: ONE grid covers all 128 local experts */
static int g71_gemm_rows(const void *W, int type, int wrow_blocks, const float *X,
                         float *Y, const int32_t *tok, const int32_t *off,
                         const int32_t *cnt, int ne, int rows, const int32_t *pad,
                         int mtiles, int N, int K)
{
    if (type == 12)
        return orn_gemm_q4k_rows_pad(W, wrow_blocks, X, Y, tok, off, cnt,
                                     ne, rows, mtiles, N, K, pad, 0);
    if (type == 14)
        return orn_gemm_q6k_rows_pad(W, wrow_blocks, X, Y, tok, off, cnt,
                                     ne, rows, mtiles, N, K, pad, 0);
    return -1;
}

/* Can this layer's tensors be served by the batched path at all?  Checked
 * BEFORE any work is issued, so the answer is a clean per-layer choice between
 * the batched path and the untouched per-position loop. */
static int g71_layer_ok(orn_gpu2_model *g, int il)
{
    static const int sid[6] = { T_GE, T_UE, T_DE, T_GSH, T_USH, T_DSH };
    const g6_slot *s = g->d[0].sl[il];
    const int ne = g->hp.n_embd, nf = g->hp.n_ff_exp, nsh = g->hp.n_ff_shexp / 2;
    const int expect[6][2] = {                    /* rows, ncols per slot    */
        { nf, ne }, { nf, ne }, { ne, nf },
        { nsh, ne }, { nsh, ne }, { ne, nsh }
    };
    int t[6];
    int ok = 1;
    for (int i = 0; i < 6; i++) t[i] = s[sid[i]].type;
    for (int i = 0; i < 6 && ok; i++) {
        if (t[i] != 12 && t[i] != 14) ok = 0;
        else if (s[sid[i]].rows != expect[i][0] ||
                 s[sid[i]].ncols != expect[i][1]) ok = 0;
        /* the three expert tensors carry slab != 0; the shared ones are single
         * tensors and the driver does not see their bytes, so their shape is
         * the whole check.  A slab must be exactly rows x ncols of the plain
         * K-quant layout, which is what makes the e-th slab addressable as
         * e*rows*(ncols/256) blocks -- the G6 packer's invariant. */
        else if (i < 3 &&
                 s[sid[i]].slab != (size_t)g6_blk_bytes(t[i]) *
                                   (size_t)expect[i][0] *
                                   ((size_t)expect[i][1] / 256u)) ok = 0;
    }
    if (t[0] != 12 || t[1] != 12) ok = 0;      /* gate/up must be Q4_K       */
    /* both cards must agree, or EP2's half of the work moves */
    for (int c = 1; c < 2 && ok; c++)
        for (int i = 0; i < 6 && ok; i++) {
            const g6_slot *p = &g->d[c].sl[il][sid[i]];
            if (p->type != t[i] || p->rows != s[sid[i]].rows ||
                p->ncols != s[sid[i]].ncols ||
                p->slab != s[sid[i]].slab || p->bytes != s[sid[i]].bytes) ok = 0;
        }
    if (!ok && il == 0) {
        fprintf(stderr, "G71_TENSOR|L=%02d|status=REFUSE|", il);
        for (int i = 0; i < 6; i++)
            fprintf(stderr, "%s{t=%d,rows=%d,ncols=%d,slab=%zu,bytes=%zu,want=%zu}",
                    g6_slot_name[sid[i]], t[i], s[sid[i]].rows,
                    s[sid[i]].ncols, s[sid[i]].slab, s[sid[i]].bytes,
                    (size_t)g6_blk_bytes(t[i]) * (size_t)s[sid[i]].rows *
                    ((size_t)s[sid[i]].ncols / 256u));
        fprintf(stderr, "\n");
        fflush(stderr);
    }
    return ok;
}

/* one per-position routing: the same two (or one) kernels, in the same order,
 * as the router block of g6_layer_moe(), writing this card's OWN top-k into
 * ridx[i*k ..] and its weights into rw[i*k ..]. */
static int g71_route_pos(orn_gpu2_model *g, int il, int i, g71_buf *b)
{
    const int ne = g->hp.n_embd;
    const int k  = g->hp.n_expert_used;
    int rerr = 0;
    for (int c = 0; c < 2 && rerr == 0; c++) {
        g6_card *cc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        int32_t *idx = b[c].ridx + (size_t)i * (size_t)k;
        float   *gw  = b[c].rw   + (size_t)i * (size_t)k;
        if (orn_moe_route_fused(cc->pn, (const float *)G6_SL(g, c, il, T_GINP),
                                g->hp.n_expert, ne, k, cc->mlogits, idx, gw) == 0) {
            orn_moe_route_mv(cc->pn, (const float *)G6_SL(g, c, il, T_GINP),
                             g->hp.n_expert, ne, cc->mlogits);
            orn_moe_route_topk(cc->mlogits, g->hp.n_expert, k, idx, gw);
        }
        if (cudaGetLastError() != cudaSuccess) rerr = -6;
    }
    if (rerr) g6_err(g, -6, "L%02d batch route pos %d failed", il, i);
    return rerr;
}

/* The whole batched MoE of one layer, both cards.  x0/x1 are the n x n_embd
 * MoE inputs of card 0 / card 1 (G70's lp[]), contiguous and device-resident.
 * Leaves the result in b[c].Yb[0 .. n-1]. */
static int g6_moe_batch(orn_gpu2_model *g, int il, float *x0, float *x1, int n,
                        g71_buf *b)
{
    const int ne   = g->hp.n_embd;
    const int nf   = g->hp.n_ff_exp;
    const int nsh  = g->hp.n_ff_shexp / 2;
    const int k    = g->hp.n_expert_used;
    const int nex_c = g->nex_c;
    const int nk   = n * k;
    float *X[2] = { x0, x1 };
    int mtiles = 1;
    int lrows[2] = { 0, 0 };
    int maxcnt = 0;
    long long pairs = 0;

    /* ---- 1. count each card, then a HOST-side padded prefix --------------
     * The row of expert e inside Gg/Ug/Dg is now padoff[e] + r with
     *   padoff[e] = sum_{f<e} ceil(cnt[f]/128) * 128,  padoff[nex_c] = rows.
     * The G71/G72 layout was e * cap + r, i.e. EVERY expert was padded to the
     * busiest expert's occupancy maxcnt (~0.96*n for this router): at n=4096
     * that is 3968*128 rows = 6.2 GB of Gg+Ug+Dg against 5.89 GB free, which
     * is the OOM.  With the padded prefix the buffer carries the routed pairs
     * plus <128 slack rows per expert -- 0.60 GB at n=4096, the same order as
     * n=512 -- and its size no longer depends on how lopsided the router is.
     * cnt[] has to be read back before the buffers can be sized; that 512-byte
     * readback is one this function already paid for the tile count. */
    for (int c = 0; c < 2; c++) {
        g71_buf *bb = &b[c];
        if (g6_use(g, c) != 0) return -2;
        const int thr = 256;
        int bl = (nk + thr - 1) / thr;
        if (bl > 4096) bl = 4096;
        if (bl < 1) bl = 1;
        g71_ep2_local_kernel<<<bl, thr, 0, 0>>>(bb->ridx, nk, c, bb->lidx);
        if (cudaGetLastError() != cudaSuccess) {
            g6_err(g, -6, "L%02d card %d: batch remap launch failed", il, c);
            return -6;
        }
        if (orn_moe_count(bb->lidx, n, k, 0, nex_c, bb->cnt, 0) != 0) {
            g6_err(g, -6, "L%02d card %d: batch MoE count refused (n=%d k=%d)",
                   il, c, n, k);
            return -6;
        }
        if (cudaMemcpyAsync(bb->h_cnt, bb->cnt,
                            sizeof(int32_t) * (size_t)nex_c,
                            cudaMemcpyDeviceToHost, 0) != cudaSuccess ||
            cudaStreamSynchronize(0) != cudaSuccess) {
            g6_err(g, -9, "L%02d card %d: batch cnt readback failed", il, c);
            return -9;
        }
        int csum = 0;
        for (int e = 0; e < nex_c; e++) {
            if (bb->h_cnt[e] > maxcnt) maxcnt = bb->h_cnt[e];
            csum += bb->h_cnt[e];
        }
        pairs += csum;
        /* 2. padoff[] / off[] on the HOST from that readback, then the ONE
         *    allocation this layer needs: no estimate, no retry loop. */
        if (orn_moe_pad_off(bb->h_cnt, nex_c, bb->h_pad, bb->h_off,
                            &lrows[c]) != 0) {
            g6_err(g, -6, "L%02d card %d: batch pad prefix refused", il, c);
            return -6;
        }
        if (cudaMemcpyAsync(bb->pad, bb->h_pad,
                            sizeof(int32_t) * (size_t)(nex_c + 1),
                            cudaMemcpyHostToDevice, 0) != cudaSuccess ||
            cudaMemcpyAsync(bb->off, bb->h_off,
                            sizeof(int32_t) * (size_t)(nex_c + 1),
                            cudaMemcpyHostToDevice, 0) != cudaSuccess) {
            g6_err(g, -9, "L%02d card %d: batch pad upload failed", il, c);
            return -9;
        }
        if (g71_alloc_cap(bb, lrows[c], nf, ne) != 0) {
            g6_err(g, -2, "L%02d card %d: batch MoE alloc (rows=%d) failed",
                   il, c, lrows[c]);
            return -2;
        }
        /* 3. counting-sort scatter into the padded per-expert segments, and
         *    the pair -> row map the ordered epilogue walks. */
        if (orn_moe_fill_pad(bb->lidx, bb->rw, n, k, 0, nex_c, bb->off, bb->pad,
                             bb->cur, bb->tok, bb->slot, bb->pdst, bb->w,
                             0) != 0) {
            g6_err(g, -6, "L%02d card %d: orn_moe_fill_pad refused "
                          "(n=%d k=%d rows=%d)", il, c, n, k, lrows[c]);
            return -6;
        }
        if (getenv("G71_DBG"))
            fprintf(stderr, "G71_C|L=%02d|c=%d|pairs_c=%d|cnt0=%d|cnt1=%d|"
                            "cnt127=%d|maxcnt=%d|rows=%d\n",
                    il, c, csum, bb->h_cnt[0], bb->h_cnt[1],
                    bb->h_cnt[nex_c - 1], maxcnt, lrows[c]);
    }
    mtiles = (maxcnt + 127) / 128;
    if (mtiles < 1) mtiles = 1;
    if (getenv("G71_DBG"))
        fprintf(stderr, "G71_B|L=%02d|n=%d|nk=%d|pairs=%lld|maxcnt=%d|"
                        "mtiles=%d|rows0=%d|rows1=%d|Gg_B=%zu|Ug_B=%zu|"
                        "Dg_B=%zu|Yb_B=%zu|pad_B=%zu\n",
                il, n, nk, pairs, maxcnt, mtiles, lrows[0], lrows[1],
                sizeof(float) * (size_t)lrows[0] * (size_t)nf,
                sizeof(float) * (size_t)lrows[0] * (size_t)nf,
                sizeof(float) * (size_t)lrows[0] * (size_t)ne,
                sizeof(float) * (size_t)n * (size_t)ne,
                sizeof(int32_t) * (size_t)(nex_c + 1));

    /* 3. the experts: one grid over all 128 local experts per launch */
    for (int c = 0; c < 2; c++) {
        g71_buf *bb = &b[c];
        g6_card *dc = &g->d[c];
        if (g6_use(g, c) != 0) return -2;
        const g6_slot *sl = dc->sl[il];
        const int wr_g = ne / 256;               /* gate/up rows: K = n_embd */
        const int wr_d = nf / 256;               /* down rows:     K = n_ff   */
        const size_t rows = (size_t)lrows[c];   /* G73: padded rows, exact */

        if (g71_gemm_rows(G6_SL(g, c, il, T_GE), sl[T_GE].type, wr_g, X[c],
                          bb->Gg, bb->tok, bb->off, bb->cnt, nex_c,
                          lrows[c], bb->pad, mtiles, nf, ne) != 0) {
            g6_err(g, -6, "L%02d card %d: batch gate GEMM refused", il, c);
            return -6;
        }
        if (g71_gemm_rows(G6_SL(g, c, il, T_UE), sl[T_UE].type, wr_g, X[c],
                          bb->Ug, bb->tok, bb->off, bb->cnt, nex_c,
                          lrows[c], bb->pad, mtiles, nf, ne) != 0) {
            g6_err(g, -6, "L%02d card %d: batch up GEMM refused", il, c);
            return -6;
        }
        if (orn_moe_swiglu(bb->Gg, bb->Ug, bb->Gg, rows * (size_t)nf, 0) != 0) {
            g6_err(g, -6, "L%02d card %d: batch swiglu refused", il, c);
            return -6;
        }
        /* down, addressed through slot[] so the A rows are the padded expert
         * rows of the activation buffer -- no gather between the two GEMMs. */
        if (g71_gemm_rows(G6_SL(g, c, il, T_DE), sl[T_DE].type, wr_d, bb->Gg,
                          bb->Dg, bb->slot, bb->off, bb->cnt, nex_c,
                          lrows[c], bb->pad, mtiles, ne, nf) != 0) {
            g6_err(g, -6, "L%02d card %d: batch down GEMM refused", il, c);
            return -6;
        }
        /* 4. back onto token rows, in ASCENDING top-k order.
         * Y[t] = sum_j fmaf(w[t*k+j], Dg[row_j][:]) for j = 0..k-1, skipping
         * the pairs the other card owns -- the association order g6_moe() uses
         * (it walks the top-k ids ascending), so this token's routed partial is
         * the reference's and only the two-card reduction is left.
         * The atomicAdd scatter this replaces summed the k terms in whatever
         * order the atomic tickets came out; at n=2048 that fp32 difference was
         * amplified by the delta-net recurrence and flipped GEN32 at pos 4.
         * Now the pair index fixes the loop order, so the ticket order cannot
         * reach the arithmetic at all -- deterministic by construction. */
        if (orn_moe_acc_rows(bb->Yb, bb->Dg, bb->pdst, bb->rw, n, k, ne,
                             0) != 0) {
            g6_err(g, -6, "L%02d card %d: batch accumulate refused", il, c);
            return -6;
        }

        /* 5. the shared expert, batched too: sigmoid gate per row, one 256-wide
         *    gate/up GEMM over all n rows, swiglu, one 2048-wide down GEMM, and
         *    the same fmaf accumulate into the partial. */
        g71_dot_sigmoid_rows_kernel<<<n, 256, 0, 0>>>(
            X[c], (const float *)G6_SL(g, c, il, T_GINP_SH), ne, n, bb->Smsg);
        if (g71_gemm(G6_SL(g, c, il, T_GSH), sl[T_GSH].type, ne / 256, X[c],
                     bb->Sg, n, nsh, ne) != 0 ||
            g71_gemm(G6_SL(g, c, il, T_USH), sl[T_USH].type, ne / 256, X[c],
                     bb->Su, n, nsh, ne) != 0) {
            g6_err(g, -6, "L%02d card %d: shared gate/up GEMM refused", il, c);
            return -6;
        }
        if (orn_moe_swiglu(bb->Sg, bb->Su, bb->Sg, (size_t)n * (size_t)nsh,
                           0) != 0) {
            g6_err(g, -6, "L%02d card %d: shared swiglu refused", il, c);
            return -6;
        }
        if (g71_gemm(G6_SL(g, c, il, T_DSH), sl[T_DSH].type, nsh / 256, bb->Sg,
                     bb->Sd, n, ne, nsh) != 0) {
            g6_err(g, -6, "L%02d card %d: shared down GEMM refused", il, c);
            return -6;
        }
        g71_wacc_rows_kernel<<<g6_grid(n * ne), 256, 0, 0>>>(
            bb->Yb, bb->Sd, bb->Smsg, n, ne);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            g6_err(g, -6, "L%02d card %d: batch shared-expert emitters: %s",
                   il, c, cudaGetErrorString(e));
            return -6;
        }
    }
    return 0;
}

/* Per position: point dc->part at row i of the batched result and run the
 * UNCHANGED reduction + residual add.  Nothing is copied -- part is a pointer,
 * exactly like the x / pn hoist G70 uses. */
static int g71_moe_tail(orn_gpu2_model *g, int il, int i, g71_buf *b)
{
    const int ne = g->hp.n_embd;
    float *saved[2];
    for (int c = 0; c < 2; c++) {
        saved[c] = g->d[c].part;
        g->d[c].part = b[c].Yb + (size_t)i * (size_t)ne;
    }
    int rc = 0;
    if (g6_reduce(g, il, "moe", 1) != 0) rc = -9;
    if (rc == 0)
        for (int c = 0; c < 2; c++) {
            g6_card *dc = &g->d[c];
            if (g6_use(g, c) != 0) { rc = -2; break; }
            orn_add(dc->x, dc->part, dc->x, ne);     /* residual 2 */
        }
    for (int c = 0; c < 2; c++) g->d[c].part = saved[c];
    return rc;
}

static int g71_cmp_layer(void)
{
    static int v = -2;
    if (v == -2) { const char *e = getenv("G71_CMP"); v = e && e[0] ? atoi(e) : -1; }
    return v;
}

/* The switch.  Refused (with a line, and a per-position fallback) in every
 * configuration whose semantics this path would change: --moe-ab compares the
 * two MoE paths, the per-position profiler windows belong to g6_moe's kernel
 * sequence, and the dump tags are per token. */
static int g71_batch_moe_on(orn_gpu2_model *g)
{
    static int cached = -1;
    if (cached >= 0) return cached;
    const char *e = getenv("ORNITH_PREFILL_BATCH_MOE");
    /* G74: SHIPS ON.  ORNITH_PREFILL_BATCH_MOE=0 is the reference path
     * (per-position g6_moe); the acceptance was measured against exactly that
     * on a 1414-token natural-text prompt: top-1 1414/1414, top-5 99.86%,
     * mutual-in-top-5 1414/1414, ppl rel 2.0e-4, both paths bit-deterministic. */
    int want = e ? atoi(e) : 1;
    if (!want) {
        cached = 0;
        fprintf(stderr, "PREFILL_BATCH_MOE|on=0|note=per-position g6_moe (unchanged)\n");
        fflush(stderr);
        return cached;
    }
    const char *why = 0;
    /* the same predicate g6_layer_moe() uses for "both cards route themselves,
     * the ids stay on the device" -- the batched path needs each card's own
     * top-k in device memory, and nothing else. */
    const int devsel = !g->ab_on &&
                       ((g->opt.moe_fused && g->devroute) ||
                        (!g->opt.moe_fused && g->legacy_ind));
    if (g->ab_on) why = "moe_ab";
    else if (!devsel) why = "host-side routing (no ORNITH_LEGACY_IND/DEVROUTE)";
    else if (g->ta_on) why = "time-account windows";
    else if (g->dump_on) why = "dump on";
    if (why) {
        fprintf(stderr, "PREFILL_BATCH_MOE|on=0|rejected=%s|fallback=per-position\n", why);
        fflush(stderr);
        cached = 0;
        return cached;
    }
    cached = 1;
    fprintf(stderr, "PREFILL_BATCH_MOE|on=1|devsel=%d|fused=%d|legacy_ind=%d|"
                    "note=one batched MoE per (layer,card)\n",
            devsel, g->opt.moe_fused, g->legacy_ind);
    fflush(stderr);
    return cached;
}

/* ============================ G70: LAYER-MAJOR PREFILL SKELETON ============
 * ORNITH_PREFILL_LAYERMAJOR=0 (default) is the token-major loop below,
 * byte-for-byte as it was.  =1 runs this sweep instead.
 *
 * WHAT IT DOES: for each layer, every prompt position's attention sub-layer,
 * then every prompt position's MoE sub-layer, on rows that live in ONE
 * cudaMalloc'ed buffer per card:
 *
 *     lx[c][i]   position i's residual stream (that layer's x)
 *     lp[c][i]   position i's post_attention_norm output (that layer's MoE input)
 *
 * 2 x n x n_embd x 4 B per card = 67 MiB per card at n=4096.
 *
 * WHAT IT DOES NOT DO: change any arithmetic.  Attention and delta-net stay
 * per-position calls (causal; and delta-net owns a carried state that this
 * sweep touches in the same 0..n-1 order it saw before), routing stays
 * per-position, every reduction is the same call with the same rseq, and the
 * MoE still goes through g6_moe() row by row.  The ONLY new thing is that all
 * rows of one layer are addressable at the same time.
 *
 * WHAT THAT BUYS (next unit, not this one): g6_moe_batch() can read lp[0..n-1]
 * as mtiles straight out of these buffers -- orn_gemm_q4k_rows already has
 * grid.y for it and one grid covers all 128 experts -- with no re-gather.
 *
 * The G55 per-token two-card rendezvous is kept where it belongs, at the
 * moment a position is COMPLETE (after its last layer's MoE), so the number
 * and the meaning of the barriers is the token-major one.
 */
/* ============================================= G74: logits acceptance =======
 * G74: the ruler changed.  Bit-identical generation is not reachable on a path
 * that crosses the delta-net recurrence 40 times, so acceptance is expressed
 * as agreement of the DISTRIBUTION: top-1 / top-5 of argmax over every prompt
 * position, and the perplexity of the same text.  This routine only writes the
 * per-position numbers down; it feeds nothing back into the model.
 *   P|pos|nv|has_tgt|tgt|argmax|argmax_v|top5_idx|top5_v|tgt_logit|logZ|sum_v|sum_exp
 */
static int g74_logits_row(FILE *f, int32_t pos, const float *lg, int nv,
                          int has_tgt, int32_t tgt)
{
    if (!f || !lg || nv <= 0) return -1;
    int   bi[5]; float bv[5];
    for (int s = 0; s < 5; s++) { bi[s] = -1; bv[s] = -1.0e30f; }
    double m = -1.0e30;
    for (int v = 0; v < nv; v++) if ((double)lg[v] > m) m = (double)lg[v];
    double se = 0.0, sv = 0.0;
    for (int v = 0; v < nv; v++) {
        se += exp((double)lg[v] - m);
        sv += (double)lg[v];
    }
    const double logZ = m + log(se);
    for (int v = 0; v < nv; v++) {
        const float x = lg[v];
        for (int s = 0; s < 5; s++) {
            if (x > bv[s]) {
                for (int t = 4; t > s; t--) { bv[t] = bv[t - 1]; bi[t] = bi[t - 1]; }
                bv[s] = x; bi[s] = v;
                break;
            }
        }
    }
    const int has = (has_tgt && tgt >= 0 && tgt < nv);
    const double tgtl = has ? (double)lg[tgt] : 0.0;
    fprintf(f, "P|%d|%d|%d|%d|%d|%.9e|%d,%d,%d,%d,%d|"
               "%.9e,%.9e,%.9e,%.9e,%.9e|%.9e|%.9e|%.9e|%.9e\n",
            (int)pos, nv, has_tgt, (int)tgt, bi[0], (double)bv[0],
            bi[0], bi[1], bi[2], bi[3], bi[4],
            (double)bv[0], (double)bv[1], (double)bv[2], (double)bv[3], (double)bv[4],
            tgtl, logZ, sv, se);
    static int g74_done = 0;
    if (++g74_done % 64 == 0) {
        fflush(f);
        fprintf(stderr, "G74_LOGITS|pos=%d|done\n", (int)pos);
        fflush(stderr);
    }
    return ferror(f) ? -1 : 0;
}

/* ==================== G75: BATCHED DENSE PROJECTIONS ======================
 * G74 batched the MoE of a layer, and G69's extrapolation says the MoE is now
 * at its ceiling (zero MoE cost would still cap the run at 126 tok/s).  What is
 * left is the DENSE sublayer, which still does n separate GEMVs per projection.
 *
 * THIS UNIT replaces the PROJECTION calls of a layer with one M = n GEMM each
 * and leaves everything that owns a sequential dependency exactly where it was:
 *
 *   batched, one orn_gemm_q4k/q6k_ex per weight over all n rows:
 *     full attention   B1 attn_norm, B2 wq, B4 q-head norm, B5 wv, B6 k norm,
 *                      B7 wk, B11 wo
 *     delta-net        A1 attn_norm, A2 w_qkv, A3 w_gate, beta/alpha, A15 w_out
 *   NOT batched, one row at a time, in position order:
 *     orn_attn_core    iMRoPE + KV append + causal scores/softmax/PV + the gate
 *     orn_dn_core      conv1d + q/k norm + THE STATE SCAN + norm_gated
 *     g6_reduce, the residual add and post_attention_norm stay per position
 *
 * The two cores are called through the SAME entry points the decode path uses;
 * not one statement of either arithmetic is retyped here.  The delta-net scan
 * therefore still walks positions 0..n-1 in order with its carried conv_state
 * and state, which is the only thing that must not be reordered.
 *
 * Switch: ORNITH_PREFILL_BATCH_PROJ, DEFAULT 0 (=0 is the G74 path, unchanged).
 * =1 needs ORNITH_PREFILL_LAYERMAJOR=1, because the row bank this fills is the
 * same lx[]/lp[] hoist G70 built; with LAYERMAJOR=0 the variable is reported as
 * ignored rather than silently doing nothing.
 * ========================================================================= */
typedef struct {
    float *hn;    /* n x n_embd            attn_norm / dn attn_norm out        */
    float *big;   /* n x w_big             qg (2*nhd) or qkv (2*kd+vd)         */
    float *a1;    /* n x w_a               q (nhd) or z-in (vd, batched norm)  */
    float *a2;    /* n x w_a               z (nhd) or tz (vd)                  */
    float *a3;    /* n x w_a               att (nhd) or o gathered (vd)        */
    float *kb;    /* n x n_kv_c*head_dim                                        */
    float *vb;    /* n x n_kv_c*head_dim                                        */
    float *out;   /* n x n_embd            this card's dense partial           */
    float *sc;    /* n x S                 per-position delta-net scratch rows  */
    float *ba;    /* n x n_v_c             beta_raw                            */
    float *bb;    /* n x n_v_c             alpha                               */
    int    n;     /* rows allocated                                            */
    int    S;     /* delta-net scratch floats per row                          */
} g75_buf;

/* Mirror of dn_layout() in deltanet.cu: same order, same pad-to-4 rule, so the
 * batched rows can be carved WITHOUT opening that frozen TU.  g75_alloc asserts
 * the total against the exported orn_deltanet_scratch_floats() before use. */
static size_t g75_pad4(int x) { return ((size_t)x + 3u) & ~(size_t)3u; }

typedef struct { size_t qkv, z, g, beta, o, total; } g75_dnoff;

static g75_dnoff g75_dn_off(const orn_dn_cfg *c)
{
    const int key_dim  = c->k_heads * c->head_dim;
    const int val_dim  = c->v_heads * c->head_dim;
    const int conv_dim = 2 * key_dim + val_dim;
    g75_dnoff o;
    size_t off = 0;
    off       += g75_pad4(c->n_embd);        /* hn                     */
    o.qkv = off; off += g75_pad4(conv_dim);  /* qkv                    */
    o.z   = off; off += g75_pad4(val_dim);   /* z                      */
    off += g75_pad4(c->v_heads);             /* beta_raw               */
    off += g75_pad4(c->v_heads);             /* alpha                  */
    o.g    = off; off += g75_pad4(c->v_heads); /* g                    */
    o.beta = off; off += g75_pad4(c->v_heads); /* beta                 */
    off += g75_pad4(conv_dim);               /* conv                   */
    o.o   = off; off += g75_pad4(val_dim);   /* o                      */
    off += g75_pad4(val_dim);                /* tmp                    */
    o.total = off;
    return o;
}

/* The two gating scalars of dn_gate_kernel, same formulas (G75 duplicates five
 * lines rather than reach into a frozen TU, exactly as deltanet.cu duplicates
 * gating.cu's). */
__device__ __forceinline__ float g75_sigmoid(float x)
{
    if (x >= 0.f) { const float e = expf(-x); return 1.f / (1.f + e); }
    const float e = expf(x);
    return e / (1.f + e);
}
__device__ __forceinline__ float g75_softplus(float x)
{
    const float ax = fabsf(x);
    return (x > 0.f ? x : 0.f) + log1pf(expf(-ax));
}

/* dn_gate_kernel for all n rows in ONE launch: row i writes g/beta straight
 * into row i of the strided scratch bank, where orn_dn_core() reads them. */
__global__ void g75_dn_gate_rows_kernel(const float *__restrict__ alpha,
                                        const float *__restrict__ beta_raw,
                                        const float *__restrict__ dt_bias,
                                        const float *__restrict__ ssm_a,
                                        float *__restrict__ g,
                                        float *__restrict__ beta,
                                        int nv, int stride)
{
    const int i = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= nv) return;
    const size_t k = (size_t)i * (size_t)nv + (size_t)j;
    const size_t d = (size_t)i * (size_t)stride + (size_t)j;
    g[d]    = g75_softplus(alpha[k] + dt_bias[j]) * ssm_a[j];
    beta[d] = g75_sigmoid(beta_raw[k]);
}

static void g75_free(g75_buf *b)
{
    if (b->hn)  cudaFree(b->hn);
    if (b->big) cudaFree(b->big);
    if (b->a1)  cudaFree(b->a1);
    if (b->a2)  cudaFree(b->a2);
    if (b->a3)  cudaFree(b->a3);
    if (b->kb)  cudaFree(b->kb);
    if (b->vb)  cudaFree(b->vb);
    if (b->out) cudaFree(b->out);
    if (b->sc)  cudaFree(b->sc);
    if (b->ba)  cudaFree(b->ba);
    if (b->bb)  cudaFree(b->bb);
    memset(b, 0, sizeof(*b));
}

static int g75_alloc(orn_gpu2_model *g, int c, g75_buf *b, int n)
{
    const int ne  = g->hp.n_embd;
    const int nhd = g->n_head_c * g->hd;
    const int nkd = g->n_kv_c * g->hd;
    const int kd  = g->nk_c * g->ssm_hd;
    const int vd  = g->nv_c * g->ssm_hd;
    const int cvd = 2 * kd + vd;
    const int nv  = g->nv_c;
    const g75_dnoff d = g75_dn_off(&g->d[c].dn_cfg);
    const size_t S = d.total;
    const int wbig = (2 * nhd > cvd) ? 2 * nhd : cvd;
    const int wa   = (nhd > vd) ? nhd : vd;
    const size_t rows = (size_t)n;
    size_t total = 0;

    memset(b, 0, sizeof(*b));
    if (S != orn_deltanet_scratch_floats(&g->d[c].dn_cfg)) {
        fprintf(stderr, "PREFILL_BATCH_PROJ|layout=REFUSE|card=%d|S=%zu|exported=%zu\n",
                c, S, orn_deltanet_scratch_floats(&g->d[c].dn_cfg));
        return -1;
    }
#define G75_M(p_, cnt_)                                                        \
    do {                                                                       \
        const size_t nb_ = sizeof(float) * (size_t)(cnt_);                      \
        if (cudaMalloc((void **)&(p_), nb_) != cudaSuccess) { (p_) = 0;         \
            g6_err(g, -2, "proj batch: cudaMalloc %.1f MiB (card %d) failed",   \
                   (double)nb_ / 1048576.0, c);                                \
            return -2; }                                                       \
        total += nb_;                                                          \
    } while (0)
    G75_M(b->hn,  rows * (size_t)ne);
    G75_M(b->big, rows * (size_t)wbig);
    G75_M(b->a1,  rows * (size_t)wa);
    G75_M(b->a2,  rows * (size_t)wa);
    G75_M(b->a3,  rows * (size_t)wa);
    G75_M(b->kb,  rows * (size_t)nkd);
    G75_M(b->vb,  rows * (size_t)nkd);
    G75_M(b->out, rows * (size_t)ne);
    G75_M(b->sc,  rows * S);
    G75_M(b->ba,  rows * (size_t)nv);
    G75_M(b->bb,  rows * (size_t)nv);
#undef G75_M
    b->n = n;
    b->S = (int)S;
    fprintf(stderr, "PREFILL_BATCH_PROJ|alloc|card=%d|rows=%d|per_card_MiB=%.1f|"
                    "dn_row_floats=%zu\n", c, n, (double)total / 1048576.0, S);
    fflush(stderr);
    return 0;
}

/* One slab against one shape, both cards, plain K-quant layout only: that is
 * what makes row r of the local copy addressable at r*(ncols/256) blocks, which
 * is what wrow_blocks = ncols/256 tells the GEMM. */
static int g75_slot_ok(const orn_gpu2_model *g, int c, int il, int slot,
                       int rows, int ncols)
{
    const g6_slot *s = &g->d[c].sl[il][slot];
    if (s->type != 12 && s->type != 14) return 0;
    if (s->rows != rows || s->ncols != ncols) return 0;
    if (ncols <= 0 || (ncols % 256) != 0) return 0;
    /* expert tensors are addressed through their slab, not here */
    if (s->slab != 0) return 0;
    /* some slots (the four attention projections) do not record `bytes`;
     * g6_pack() reserves exactly rows*(ncols/256) blocks for the rest, so
     * the check is applied wherever the number exists and skipped where
     * the packer left it at 0.  A non-zero value must still agree. */
    if (s->bytes != 0 &&
        s->bytes != g6_blk_bytes(s->type) * (size_t)rows *
                    ((size_t)ncols / 256u))
        return 0;
    if ((s->rows % 8) != 0) {
        if (getenv("G75_DBG"))
            fprintf(stderr, "G75_SLOT|il=%d|slot=%d|rows=%d|note=odd rows\n",
                    il, slot, s->rows);
    }
    return 1;
}

static int g75_layer_ok(orn_gpu2_model *g, int il)
{
    const int ne  = g->hp.n_embd;
    const int nhd = g->n_head_c * g->hd;
    const int nkd = g->n_kv_c * g->hd;
    const int kd  = g->nk_c * g->ssm_hd;
    const int vd  = g->nv_c * g->ssm_hd;
    const int cvd = 2 * kd + vd;
    const int nv  = g->nv_c;
    for (int c = 0; c < 2; c++) {
        if (g6_is_full_attn(il)) {
            if (!g75_slot_ok(g, c, il, T_WQ, 2 * nhd, ne)) return 0;
            if (!g75_slot_ok(g, c, il, T_WK, nkd, ne))     return 0;
            if (!g75_slot_ok(g, c, il, T_WV, nkd, ne))     return 0;
            if (!g75_slot_ok(g, c, il, T_WO, ne, nhd))     return 0;
        } else {
            if (!g75_slot_ok(g, c, il, T_QKV, cvd, ne))    return 0;
            if (!g75_slot_ok(g, c, il, T_GZ,  vd, ne))     return 0;
            if (!g75_slot_ok(g, c, il, T_BETA, nv, ne))    return 0;
            if (!g75_slot_ok(g, c, il, T_ALPHA, nv, ne))   return 0;
            if (!g75_slot_ok(g, c, il, T_OUT, ne, vd))     return 0;
        }
    }
    return 1;
}

static void g75_dn_weights(orn_gpu2_model *g, int c, int il, orn_dn_weights *w)
{
    const g6_slot *sl = g->d[c].sl[il];
    memset(w, 0, sizeof(*w));
    w->type_qkv   = sl[T_QKV].type;
    w->type_gate  = sl[T_GZ].type;
    w->type_beta  = sl[T_BETA].type;
    w->type_alpha = sl[T_ALPHA].type;
    w->type_out   = sl[T_OUT].type;
    w->w_qkv   = (const void *)G6_SL(g, c, il, T_QKV);
    w->w_gate  = (const void *)G6_SL(g, c, il, T_GZ);
    w->w_beta  = (const void *)G6_SL(g, c, il, T_BETA);
    w->w_alpha = (const void *)G6_SL(g, c, il, T_ALPHA);
    w->w_out   = (const void *)G6_SL(g, c, il, T_OUT);
    w->w_attn_norm = (const float *)G6_SL(g, c, il, T_ANORM);
    w->w_conv      = (const float *)G6_SL(g, c, il, T_CONV);
    w->w_ssm_a     = (const float *)G6_SL(g, c, il, T_SSM_A);
    w->w_dt_bias   = (const float *)G6_SL(g, c, il, T_DT_BIAS);
    w->w_ssm_norm  = (const float *)G6_SL(g, c, il, T_SSM_NORM);
}

/* The whole dense sublayer of one layer, all n rows, both cards.
 * xr[c]/pnr[c] are the n x n_embd residual / post-norm banks (G70's lx/lp).
 * On success every position's residual row is updated and pn row is filled,
 * exactly as n calls of g6_layer_attn() would have left them. */
static int g75_dense_batch(orn_gpu2_model *g, int il, int n, g75_buf *b,
                           float *const *xr, float *const *pnr, int32_t pos0)
{
    const int ne   = g->hp.n_embd;
    const int nhd  = g->n_head_c * g->hd;
    const int nkd  = g->n_kv_c * g->hd;
    const int kd   = g->nk_c * g->ssm_hd;
    const int vd   = g->nv_c * g->ssm_hd;
    const int cvd  = 2 * kd + vd;
    const int nv   = g->nv_c;
    const float eps = (float)g->hp.rms_eps;
    const int full = g6_is_full_attn(il);
    struct orn_attn_ws *ws[2];
    float *sv[2][5];
    float *sv_att[2];
    orn_dn_weights dw[2];
    orn_dn_cache dcc[2];
    int rc = 0;

    for (int c = 0; c < 2; c++) {
        ws[c] = g->d[c].ws;
        sv_att[c] = g->d[c].att;
        if (full && ws[c]) {
            if (orn_attn_ws_swap_rows(ws[c], 0, 0, 0, 0, 0,
                                      &sv[c][0], &sv[c][1], &sv[c][2],
                                      &sv[c][3], &sv[c][4]) != 0) return -2;
        }
    }

    /* ---------- (1) the projections: ONE M = n GEMM per weight ----------- */
    for (int c = 0; c < 2 && rc == 0; c++) {
        g6_card *dc = &g->d[c];
        const g6_slot *sl = dc->sl[il];
        g75_buf *bb = &b[c];
        if (g6_use(g, c) != 0) { rc = -2; break; }
        if (cudaSetDevice(dc->id) != cudaSuccess) { rc = -2; break; }

        /* ---- B1 / A1: the norm for all n rows, one launch --------------- */
        orn_rmsnorm(xr[c], (const float *)G6_SL(g, c, il, T_ANORM), bb->hn,
                    n, ne, eps);

        if (full) {
            /* ---- B2 wq (2*nhd rows), B3 split, B4 q heads --------------- */
            if (g71_gemm(G6_SL(g, c, il, T_WQ), sl[T_WQ].type, ne / 256,
                         bb->hn, bb->big, n, 2 * nhd, ne) != 0) { rc = -4; break; }
            for (int i = 0; i < n; i++)
                orn_attn_split_qgate(bb->big + (size_t)i * (size_t)(2 * nhd),
                                     bb->a1 + (size_t)i * (size_t)nhd,
                                     bb->a2 + (size_t)i * (size_t)nhd,
                                     g->n_head_c, g->hd);
            /* q head norm: n*n_head rows of head_dim in the same launch ---- */
            orn_rmsnorm(bb->a1, (const float *)G6_SL(g, c, il, T_QN), bb->a1,
                        n * g->n_head_c, g->hd, eps);
            /* ---- B5/B7 wk, wv, B6 k heads ------------------------------ */
            if (g71_gemm(G6_SL(g, c, il, T_WK), sl[T_WK].type, ne / 256,
                         bb->hn, bb->kb, n, nkd, ne) != 0) { rc = -4; break; }
            if (g71_gemm(G6_SL(g, c, il, T_WV), sl[T_WV].type, ne / 256,
                         bb->hn, bb->vb, n, nkd, ne) != 0) { rc = -4; break; }
            orn_rmsnorm(bb->kb, (const float *)G6_SL(g, c, il, T_KN), bb->kb,
                        n * g->n_kv_c, g->hd, eps);
        } else {
            const g75_dnoff d = g75_dn_off(&dc->dn_cfg);
            /* ---- A2 w_qkv, A3 w_gate, beta, alpha ---------------------- */
            if (g71_gemm(G6_SL(g, c, il, T_QKV), sl[T_QKV].type, ne / 256,
                         bb->hn, bb->big, n, cvd, ne) != 0) { rc = -5; break; }
            if (g71_gemm(G6_SL(g, c, il, T_GZ), sl[T_GZ].type, ne / 256,
                         bb->hn, bb->a2, n, vd, ne) != 0) { rc = -5; break; }
            if (g71_gemm(G6_SL(g, c, il, T_BETA), sl[T_BETA].type, ne / 256,
                         bb->hn, bb->ba, n, nv, ne) != 0) { rc = -5; break; }
            if (g71_gemm(G6_SL(g, c, il, T_ALPHA), sl[T_ALPHA].type, ne / 256,
                         bb->hn, bb->bb, n, nv, ne) != 0) { rc = -5; break; }
            /* ---- A5/A6: the gate for all rows, one launch, written into
             * the strided scratch bank where the core reads it ------------ */
            g75_dn_gate_rows_kernel<<<n, 32>>>(
                bb->bb, bb->ba, (const float *)G6_SL(g, c, il, T_DT_BIAS),
                (const float *)G6_SL(g, c, il, T_SSM_A),
                bb->sc + d.g, bb->sc + d.beta, nv, bb->S);
            if (cudaGetLastError() != cudaSuccess) { rc = -8; break; }
            /* ---- row gather: qkv and z into the per-position scratch rows.
             * The GEMM writes an M x N matrix; the core reads row i of a
             * stride-S bank, so this is the (contiguous -> strided) hop. ---- */
            if (cudaMemcpy2DAsync(bb->sc + d.qkv, (size_t)bb->S * sizeof(float),
                                  bb->big, (size_t)cvd * sizeof(float),
                                  (size_t)cvd * sizeof(float), (size_t)n,
                                  cudaMemcpyDeviceToDevice, 0) != cudaSuccess ||
                cudaMemcpy2DAsync(bb->sc + d.z, (size_t)bb->S * sizeof(float),
                                  bb->a2, (size_t)vd * sizeof(float),
                                  (size_t)vd * sizeof(float), (size_t)n,
                                  cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                rc = -9; break;
            }
        }
    }

    /* ---------- (2) the cores: one row at a time, position order --------- */
    for (int c = 0; c < 2 && rc == 0; c++) {
        if (full) continue;
        g75_dn_weights(g, c, il, &dw[c]);
        const int slot = g->d[c].dn_slot[il];
        const int conv_dim_c = 2 * g->nk_c * g->ssm_hd + g->nv_c * g->ssm_hd;
        dcc[c].conv_state = g->d[c].dn_conv + (size_t)slot *
                            (size_t)(g->hp.ssm_conv_kernel - 1) * (size_t)conv_dim_c;
        dcc[c].state = g->d[c].dn_state + (size_t)slot * (size_t)g->nv_c *
                       (size_t)g->ssm_hd * (size_t)g->ssm_hd;
    }
    for (int32_t i = 0; i < n && rc == 0; i++) {
        for (int c = 0; c < 2; c++) {
            g6_card *dc = &g->d[c];
            if (g6_use(g, c) != 0) { rc = -2; break; }
            if (cudaSetDevice(dc->id) != cudaSuccess) { rc = -2; break; }
            if (full) {
                /* B8..B10 in ONE row: iMRoPE, KV append at pos0+i, causal
                 * attention over 0..pos0+i, sigmoid gate.  The workspace is
                 * pointed at this row and put back at the end of the layer. */
                if (orn_attn_ws_swap_rows(ws[c],
                                          b[c].a1 + (size_t)i * (size_t)nhd,
                                          b[c].a2 + (size_t)i * (size_t)nhd,
                                          b[c].kb + (size_t)i * (size_t)nkd,
                                          b[c].vb + (size_t)i * (size_t)nkd,
                                          b[c].a3 + (size_t)i * (size_t)nhd,
                                          0, 0, 0, 0, 0) != 0) { rc = -2; break; }
                const int arc = orn_attn_core(dc->kv, il, (int)(pos0 + i), ws[c],
                                              g->n_head_c, g->n_kv_c, g->hd,
                                              g->hp.rope_dim);
                if (arc != 0) {
                    g6_err(g, -4, "batched attn core L%02d pos %d rc=%d",
                           il, (int)(pos0 + i), arc);
                    rc = -4;
                    break;
                }
            } else {
                /* A7..A14: conv1d+SiLU, q/k norm, THE SCAN, norm_gated.  The
                 * state pointers are the layer's own slots, so position i+1
                 * sees exactly the state position i left. */
                orn_dn_core(&dw[c], &dcc[c], &dc->dn_cfg,
                            b[c].sc + (size_t)i * (size_t)b[c].S);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    g6_err(g, -5, "batched dn core L%02d pos %d: %s", il,
                           (int)(pos0 + i), cudaGetErrorString(e));
                    rc = -5;
                    break;
                }
            }
        }
    }

    /* ---------- (3) the output projection: B11 wo / A15 w_out ------------ */
    for (int c = 0; c < 2 && rc == 0; c++) {
        g6_card *dc = &g->d[c];
        const g6_slot *sl = dc->sl[il];
        g75_buf *bb = &b[c];
        if (g6_use(g, c) != 0) { rc = -2; break; }
        if (cudaSetDevice(dc->id) != cudaSuccess) { rc = -2; break; }
        if (!full) {
            const g75_dnoff d = g75_dn_off(&dc->dn_cfg);
            if (cudaMemcpy2DAsync(bb->a3, (size_t)vd * sizeof(float),
                                  bb->sc + d.o, (size_t)bb->S * sizeof(float),
                                  (size_t)vd * sizeof(float), (size_t)n,
                                  cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                rc = -9; break;
            }
        }
        const int kin = full ? nhd : vd;
        const int tslot = full ? T_WO : T_OUT;
        if (g71_gemm(G6_SL(g, c, il, tslot), sl[tslot].type, kin / 256,
                     bb->a3, bb->out, n, ne, kin) != 0) { rc = -6; break; }
    }

    /* ---------- (4) reduce, residual 1, post_attention_norm, per position - */
    for (int32_t i = 0; i < n && rc == 0; i++) {
        for (int c = 0; c < 2; c++) {
            g->d[c].x   = xr[c] + (size_t)i * (size_t)ne;
            g->d[c].pn  = pnr[c] + (size_t)i * (size_t)ne;
            g->d[c].att = b[c].out + (size_t)i * (size_t)ne;
        }
        if (g6_reduce(g, il, "dense", 0) != 0) { rc = -9; break; }
        for (int c = 0; c < 2; c++) {
            g6_card *dc = &g->d[c];
            if (g6_use(g, c) != 0) { rc = -2; break; }
            if (cudaSetDevice(dc->id) != cudaSuccess) { rc = -2; break; }
            orn_add(dc->x, dc->att, dc->x, ne);          /* residual 1 */
        }
        if (rc != 0) break;
        if (g6_postnorm_both(g, il) != 0) { rc = -7; break; }
        G8_MARK(g);                                      /* dense_end */
    }

    /* ---- put every pointer back: the decode path owns these buffers ---- */
    for (int c = 0; c < 2; c++) {
        if (ws[c] && full)
            orn_attn_ws_swap_rows(ws[c], sv[c][0], sv[c][1], sv[c][2],
                                  sv[c][3], sv[c][4], 0, 0, 0, 0, 0);
        g->d[c].att = sv_att[c];
    }
    return rc;
}

/* The switch.  Read once; refused (with a line, and the per-position loop
 * happens anyway) in every configuration whose numbers it would change:
 * the per-token dump tags and the G31/TA profiling windows belong to the
 * per-token kernel order. */
static int g75_proj_on(orn_gpu2_model *g)
{
    static int cached = -1;
    if (cached >= 0) return cached;
    const char *e = getenv("ORNITH_PREFILL_BATCH_PROJ");
    const int want = e ? atoi(e) : 0;
    if (!want) {
        cached = 0;
        fprintf(stderr, "PREFILL_BATCH_PROJ|on=0|note=per-position dense "
                        "projections (G74 path, unchanged)\n");
        fflush(stderr);
        return cached;
    }
    if (g->dump_on) {
        cached = 0;
        fprintf(stderr, "PREFILL_BATCH_PROJ|on=0|reason=dump_on\n");
        fflush(stderr);
        return cached;
    }
    if (g->ta_on) {
        cached = 0;
        fprintf(stderr, "PREFILL_BATCH_PROJ|on=0|reason=attn-prof\n");
        fflush(stderr);
        return cached;
    }
    cached = 1;
    fprintf(stderr, "PREFILL_BATCH_PROJ|on=1|note=M=n GEMM for wq/wk/wv/wo, "
                    "w_qkv/w_gate/beta/alpha/w_out; cores stay per position\n");
    fflush(stderr);
    return cached;
}

static int g70_prefill_layer_major(orn_gpu2_model *g, const int32_t *ids, int32_t n,
                                  float *logits, int32_t logits_cap,
                                  int pf_align, double t_all,
                                  orn_gpu2_prefill_t *a)
{
    const int ne = g->hp.n_embd;
    const int nl = g->hp.n_layer;
    const int32_t pos0 = g->n_used;
    const size_t row_b = sizeof(float) * (size_t)ne;
    const size_t tot_b = row_b * (size_t)n;
    float *lx[2]  = { 0, 0 }, *lp[2]  = { 0, 0 };
    float *ox[2]  = { 0, 0 }, *opn[2] = { 0, 0 };
    g71_buf gb[2];
    int rc = 0;

    memset(gb, 0, sizeof(gb));
    const int bm_on = g71_batch_moe_on(g);
    /* G75: the batched dense-projection row bank. */
    const int pj_on = g75_proj_on(g);
    g75_buf bj[2];
    memset(bj, 0, sizeof(bj));

    for (int c = 0; c < 2; c++) {
        ox[c]  = g->d[c].x;
        opn[c] = g->d[c].pn;
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) { rc = -2; goto done; }
        if (cudaMalloc((void **)&lx[c], tot_b) != cudaSuccess ||
            cudaMalloc((void **)&lp[c], tot_b) != cudaSuccess) {
            g6_err(g, -2, "layermajor: cudaMalloc %.1f MiB x2 on card %d failed",
                   2.0 * (double)tot_b / 1048576.0, c);
            rc = -2; goto done;
        }
        /* G71: the per-position route results and the batched MoE scratch.  The
         * cap-dependent half is grown on demand inside g6_moe_batch(). */
        if (pj_on && g75_alloc(g, c, &bj[c], (int)n) != 0) {
            g6_err(g, -2, "layermajor: dense projection alloc "
                   "(n=%d) on card %d failed", (int)n, c);
            rc = -2; goto done;
        }
        if (bm_on && g71_alloc_rows(&gb[c], (int)n, g->hp.n_expert_used,
                                    ne, g->hp.n_ff_shexp / 2) != 0) {
            g6_err(g, -2, "layermajor: batch MoE row alloc (n=%d) on card %d failed",
                   (int)n, c);
            rc = -2; goto done;
        }
    }
    fprintf(stderr, "PREFILL_LAYERMAJOR|layout|rows=%d|row_bytes=%zu|per_card_MiB=%.1f\n",
            (int)n, row_b, 2.0 * (double)tot_b / 1048576.0);
    fflush(stderr);

    /* ONE timing window for the whole prompt.  The token-major path resets tm
     * per token and the caller sums those resets, so the totals this fills in
     * mean the same thing as the ones it fills in. */
    memset(&g->tm, 0, sizeof(g->tm));
    g8_prof_reset(g);
    g8_lin_reset(g);
    ta_tok_reset(g);
    if (g->ta_on)
        for (int c = 0; c < 2; c++) {
            if (g6_use(g, c) != 0) { rc = -2; goto done; }
            ta_tok_begin(g, c, t_all);
        }

    /* (1) embedding, every position into its own residual row.  Same kernel and
     * the same blocking H2D per position as the token-major path (that copy is
     * the cross-card rendezvous G28 pinned down), just all issued up front: the
     * count is unchanged, and nothing between them reads lx. */
    for (int32_t i = 0; i < n && rc == 0; i++) {
        for (int c = 0; c < 2; c++) {
            g->d[c].x = lx[c] + (size_t)i * (size_t)ne;
            if (g6_embed(g, c, ids[i]) != 0) { rc = -3; break; }
        }
    }

    /* (2) the sweep.  Layer outer, position inner, twice: attention for all
     * positions, then MoE for all positions. */
    for (int il = 0; il < nl && rc == 0; il++) {
        g->ta_il = il;
        /* G75: one batched projection pass for the whole layer when asked
         * for; otherwise the G70 per-position loop, untouched.  A layer
         * whose tensors are not plain K-quant at the expected shape keeps
         * the per-position path, and says so instead of failing. */
        const int pj_ok = (pj_on && g75_layer_ok(g, il));
        if (pj_on && !pj_ok) {
            fprintf(stderr, "PREFILL_BATCH_PROJ|L=%02d|fallback=per-position|"
                            "reason=tensor layout\n", il);
            fflush(stderr);
        }
        if (pj_ok) {
            float *xr[2] = { lx[0], lx[1] };
            float *pr[2] = { lp[0], lp[1] };
            const double td = g6_now();
            rc = g75_dense_batch(g, il, (int)n, bj, xr, pr, pos0);
            g->tm.dense_ms += (g6_now() - td) * 1e3;
        } else {
            for (int32_t i = 0; i < n; i++) {
                for (int c = 0; c < 2; c++) {
                    g->d[c].x  = lx[c] + (size_t)i * (size_t)ne;
                    g->d[c].pn = lp[c] + (size_t)i * (size_t)ne;
                }
                rc = g6_layer_attn(g, il, pos0 + i);
                if (rc != 0) break;
            }
        }
        /* G71: one batched MoE for the whole layer when asked for, otherwise
         * the G70 per-position loop, untouched. */
        const int batched = bm_on && g71_layer_ok(g, il);
        if (bm_on && !batched) {
            fprintf(stderr, "PREFILL_BATCH_MOE|L=%02d|fallback=per-position|"
                            "reason=tensor layout\n", il);
            fflush(stderr);
        }
        if (batched) {
            /* (a) routing, per position: the same kernels, the same order. */
            for (int32_t i = 0; i < n && rc == 0; i++) {
                for (int c = 0; c < 2; c++) {
                    g->d[c].x  = lx[c] + (size_t)i * (size_t)ne;
                    g->d[c].pn = lp[c] + (size_t)i * (size_t)ne;
                }
                rc = g71_route_pos(g, il, i, gb);
            }
            /* (b) the batched MoE itself: one pass over all n rows, both cards */
            if (rc == 0) {
                const double tb = g6_now();
                rc = g6_moe_batch(g, il, lp[0], lp[1], (int)n, gb);
                g->tm.moe_ms += (g6_now() - tb) * 1e3;
            }
            /* G71 diagnostic: per-card partial of position 0, batched vs the
             * reference g6_moe() on the very same ids.  Off unless G71_CMP. */
            if (rc == 0 && getenv("G71_CMP") &&
                (g71_cmp_layer() < 0 || il == g71_cmp_layer())) {
                const int kk = g->hp.n_expert_used;
                static float hb[2048], hr[2048];
                int nbad = 0;
                for (int32_t i = 0; i < n; i++) {
                    double relmax = 0.0;
                    for (int c = 0; c < 2; c++) {
                        if (g6_use(g, c) != 0) return -2;
                        g->d[c].pn = lp[c] + (size_t)i * (size_t)ne;
                        cudaMemcpy(hb, gb[c].Yb + (size_t)i * (size_t)ne,
                                   sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost);
                        cudaMemcpy(g->d[c].midx, gb[c].ridx + (size_t)i * (size_t)kk,
                                   sizeof(int32_t) * (size_t)kk, cudaMemcpyDeviceToDevice);
                        cudaMemcpy(g->d[c].mwsel, gb[c].rw + (size_t)i * (size_t)kk,
                                   sizeof(float) * (size_t)kk, cudaMemcpyDeviceToDevice);
                        if (g6_moe(g, c, il, g->pin_idx, kk) != 0) return -6;
                        cudaDeviceSynchronize();
                        cudaMemcpy(hr, g->d[c].part, sizeof(float) * (size_t)ne,
                                   cudaMemcpyDeviceToHost);
                        double nr = 0, dd = 0;
                        for (int j = 0; j < ne; j++) {
                            const double y = hr[j], d0 = hb[j] - y;
                            nr += y * y; dd += d0 * d0;
                        }
                        double nb = 0;
                        for (int j = 0; j < ne; j++) nb += (double)hb[j] * hb[j];
                        const double r = sqrt(dd / (nr + 1e-30));
                        if (r > 1e-4) {
                            nbad++;
                            /* G72 split: routed half vs shared half. */
                            {
                                int32_t hid[32];
                                float   hw[32];
                                static float hsd[2048], hsref[2048];
                                float hsm = 0.f;
                                int32_t neg[32];
                                cudaMemcpy(hid, g->d[c].midx,
                                           sizeof(int32_t) * (size_t)kk,
                                           cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw, g->d[c].mwsel,
                                           sizeof(float) * (size_t)kk,
                                           cudaMemcpyDeviceToHost);
                                cudaMemcpy(&hsm, gb[c].Smsg + (size_t)i,
                                           sizeof(float), cudaMemcpyDeviceToHost);
                                cudaMemcpy(hsd, gb[c].Sd + (size_t)i * (size_t)ne,
                                           sizeof(float) * (size_t)ne,
                                           cudaMemcpyDeviceToHost);
                                for (int q = 0; q < kk; q++) neg[q] = -1;
                                cudaMemcpy(g->d[c].midx, neg,
                                           sizeof(int32_t) * (size_t)kk,
                                           cudaMemcpyHostToDevice);
                                if (g6_moe(g, c, il, g->pin_idx, kk) != 0) return -6;
                                cudaDeviceSynchronize();
                                cudaMemcpy(hsref, g->d[c].part,
                                           sizeof(float) * (size_t)ne,
                                           cudaMemcpyDeviceToHost);
                                double nb_r = 0, nr_r = 0, dd_r = 0;
                                double nb_s = 0, nr_s = 0, dd_s = 0;
                                for (int j = 0; j < ne; j++) {
                                    const double bs = (double)hsm * hsd[j];
                                    const double rs = hsref[j];
                                    const double br = hb[j] - bs;
                                    const double rr = hr[j] - rs;
                                    nb_r += br * br; nr_r += rr * rr;
                                    dd_r += (br - rr) * (br - rr);
                                    nb_s += bs * bs; nr_s += rs * rs;
                                    dd_s += (bs - rs) * (bs - rs);
                                }
                                fprintf(stderr, "G72_SPLIT|L=%02d|pos=%d|c=%d|"
                                        "routed_rel=%.3e|routed_nb=%.4e|routed_nr=%.4e|"
                                        "shared_rel=%.3e|shared_nb=%.4e|shared_nr=%.4e|"
                                        "ids=%d,%d,%d,%d,%d,%d,%d,%d|"
                                        "w=%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                                        il, i, c,
                                        sqrt(dd_r / (nr_r + 1e-30)), sqrt(nb_r),
                                        sqrt(nr_r), sqrt(dd_s / (nr_s + 1e-30)),
                                        sqrt(nb_s), sqrt(nr_s),
                                        hid[0], hid[1], hid[2], hid[3], hid[4],
                                        hid[5], hid[6], hid[7],
                                        hw[0], hw[1], hw[2], hw[3], hw[4], hw[5],
                                        hw[6], hw[7]);
                                fflush(stderr);
                                /* one expert at a time through the reference */
                                {
                                    static float hc[2048], hres[2048];
                                    double nr2 = 0;
                                    for (int j = 0; j < ne; j++) {
                                        hres[j] = (float)((hr[j] - hsref[j]) -
                                                  (hb[j] - (double)hsm * hsd[j]));
                                        nr2 += (double)hres[j] * hres[j];
                                    }
                                    fprintf(stderr, "G72_RES|L=%02d|pos=%d|c=%d|"
                                            "nres=%.4e|", il, i, c, sqrt(nr2));
                                    int best_lo = -1;
                                    double best_r = 1e300;
                                    for (int q = 0; q < kk; q++) {
                                        int32_t one;
                                        float   wo;
                                        const int32_t gid = hid[q];
                                        if (gid < 0 || (gid & 1) != c) continue;
                                        one = gid; wo = hw[q];
                                        cudaMemcpy(g->d[c].midx, &one,
                                                   sizeof(int32_t),
                                                   cudaMemcpyHostToDevice);
                                        cudaMemcpy(g->d[c].mwsel, &wo,
                                                   sizeof(float),
                                                   cudaMemcpyHostToDevice);
                                        if (g6_moe(g, c, il, g->pin_idx, 1) != 0) return -6;
                                        cudaDeviceSynchronize();
                                        cudaMemcpy(hc, g->d[c].part,
                                                   sizeof(float) * (size_t)ne,
                                                   cudaMemcpyDeviceToHost);
                                        double nc = 0, nd = 0;
                                        for (int j = 0; j < ne; j++) {
                                            const double ce = hc[j] - hsref[j];
                                            const double d1 = hres[j] - ce;
                                            nc += ce * ce;
                                            nd += d1 * d1;
                                        }
                                        if (nd < best_r) {
                                            best_r = nd;
                                            best_lo = gid >> 1;
                                        }
                                        fprintf(stderr, "e[%d]=%d:wc=%.2e:r_c=%.3e:",
                                                q, gid, sqrt(nc),
                                                sqrt(nd / (nr2 + 1e-30)));
                                        fflush(stderr);
                                    }
                                    fprintf(stderr, "\n");
                                    fflush(stderr);
                                    /* the group itself + the missing expert */
                                    {
                                        static int32_t hoff[130], hcnt[130];
                                        cudaMemcpy(hcnt, gb[c].cnt,
                                                   sizeof(int32_t) * 128,
                                                   cudaMemcpyDeviceToHost);
                                        cudaMemcpy(hoff, gb[c].off,
                                                   sizeof(int32_t) * 129,
                                                   cudaMemcpyDeviceToHost);
                                        fprintf(stderr, "G72_CNT|L=%02d|c=%d|",
                                                il, c);
                                        for (int e = 0; e < 128; e++)
                                            if (hcnt[e])
                                                fprintf(stderr, "%d=%d,", e,
                                                        hcnt[e]);
                                        fprintf(stderr, "|end=%d|lo=%d\n",
                                                hoff[127] + hcnt[127], best_lo);
                                        fflush(stderr);
                                        if (best_lo >= 0 && hcnt[best_lo] > 0) {
                                            static float hrow[2048];
                                            for (int rr = 0; rr < hcnt[best_lo] &&
                                                            rr < 6; rr++) {
                                                int32_t hsl = 0, htk = -1;
                                                double ng = 0, nd2 = 0;
                                                cudaMemcpy(&hsl,
                                                    gb[c].slot + hoff[best_lo] + rr,
                                                    sizeof(int32_t),
                                                    cudaMemcpyDeviceToHost);
                                                cudaMemcpy(&htk,
                                                    gb[c].tok + hoff[best_lo] + rr,
                                                    sizeof(int32_t),
                                                    cudaMemcpyDeviceToHost);
                                                cudaMemcpy(hrow,
                                                    gb[c].Gg + (size_t)hsl *
                                                    (size_t)g->hp.n_ff_exp,
                                                    sizeof(float) *
                                                    (size_t)g->hp.n_ff_exp,
                                                    cudaMemcpyDeviceToHost);
                                                for (int j = 0;
                                                     j < g->hp.n_ff_exp; j++)
                                                    ng += (double)hrow[j] * hrow[j];
                                                cudaMemcpy(hrow,
                                                    gb[c].Dg + (size_t)hsl * (size_t)ne,
                                                    sizeof(float) * (size_t)ne,
                                                    cudaMemcpyDeviceToHost);
                                                for (int j = 0; j < ne; j++)
                                                    nd2 += (double)hrow[j] * hrow[j];
                                                fprintf(stderr,
                                                    "G72_ROW|L=%02d|c=%d|lo=%d|r=%d|"
                                                    "slot=%d|tok=%d|w=%.4f|nGg=%.4e|"
                                                    "nDg=%.4e\n",
                                                    il, c, best_lo, rr, (int)hsl,
                                                    (int)htk,
                                                    gb[c].h_cnt[best_lo] ? 0.f : 0.f,
                                                    sqrt(ng), sqrt(nd2));
                                                fflush(stderr);
                                            }
                                        }
                                    }
                                }
                            }
                            fprintf(stderr, "G71_CMP|L=%02d|pos=%d|card=%d|rel=%.3e|"
                                    "nbatch=%.4e|nref=%.4e|cntmax=%d\n",
                                    il, i, c, r, sqrt(nb), sqrt(nr), gb[c].h_cnt[0]);
                        }
                        if (r > relmax) relmax = r;
                    }
                    if (i < 3)
                        fprintf(stderr, "G71_CMP|L=%02d|pos=%d|relmax=%.3e\n", il, i, relmax);
                }
                fprintf(stderr, "G71_CMP|L=%02d|n=%d|nbad=%d|status=%s\n", il, (int)n, nbad,
                        nbad ? "MISMATCH" : "PASS");
                fflush(stderr);
            }
            /* (c) per position: the SAME reduce and residual add, on that
             * position's row of the batched result (dc->part points at it). */
            for (int32_t i = 0; i < n && rc == 0; i++) {
                for (int c = 0; c < 2; c++)
                    g->d[c].x = lx[c] + (size_t)i * (size_t)ne;
                rc = g71_moe_tail(g, il, i, gb);
                if (rc != 0) break;
                if (pf_align && il == nl - 1 && i < n - 1) {
                    const double ta = g6_now();
                    if (g6_token_align(g, "prefill") != 0) { rc = -11; break; }
                    a->align_ms += (g6_now() - ta) * 1e3;
                }
            }
        } else {
            for (int32_t i = 0; i < n && rc == 0; i++) {
                for (int c = 0; c < 2; c++) {
                    g->d[c].x  = lx[c] + (size_t)i * (size_t)ne;
                    g->d[c].pn = lp[c] + (size_t)i * (size_t)ne;
                }
                rc = g6_layer_moe(g, il);
                if (rc != 0) break;
                if (pf_align && il == nl - 1 && i < n - 1) {
                    const double ta = g6_now();
                    if (g6_token_align(g, "prefill") != 0) { rc = -11; break; }
                    a->align_ms += (g6_now() - ta) * 1e3;
                }
            }
        }
        /* G71 diagnostic: residual row 0 after this layer, so a divergence can
         * be attributed to a layer.  Off unless ORNITH_G71_XTRACE. */
        if (getenv("ORNITH_G71_XTRACE") && rc == 0) {
            float buf[2048];
            fprintf(stderr, "G71_X|L=%02d|", il);
            for (int32_t i = 0; i < n; i++) {
                double nn = 0;
                if (cudaSetDevice(g->d[0].id) != cudaSuccess) break;
                cudaMemcpy(buf, lx[0] + (size_t)i * (size_t)ne,
                           sizeof(float) * (size_t)ne, cudaMemcpyDeviceToHost);
                for (int j = 0; j < ne; j++) nn += (double)buf[j] * buf[j];
                fprintf(stderr, "%.7e%s", sqrt(nn), i + 1 < n ? "," : "\n");
            }
            fflush(stderr);
        }
    }

    for (int c = 0; c < 2; c++)
        g->d[c].x = lx[c] + (size_t)(n - 1) * (size_t)ne;
    g->n_used = pos0 + n;
    {
        const double th = g6_now();
        int hrc = g6_head_lm(g, t_all, logits, logits_cap);
        g->tm.head_ms += (g6_now() - th) * 1e3;
        if (hrc != 0) rc = hrc;
    }

    /* ---- G74: per-position logits, for the acceptance ruler only ---------
     * Same g6_head_lm() on every position's residual row.  Costs 512 head
     * GEMVs when asked for, so it is OFF unless ORNITH_PF_LOGITS names a file;
     * the numbers it writes are observations, never inputs. */
    if (rc == 0) {
        const char *g74p = getenv("ORNITH_PF_LOGITS");
        if (g74p && *g74p) {
            FILE *g74f = fopen(g74p, "w");
            if (!g74f) {
                g6_err(g, -12, "G74 logits: cannot open %s", g74p);
                rc = -12;
            } else {
                for (int32_t i = 0; i < n && rc == 0; i++) {
                    for (int c = 0; c < 2; c++)
                        g->d[c].x = lx[c] + (size_t)i * (size_t)ne;
                    const double th = g6_now();
                    const int hrc = g6_head_lm(g, t_all, logits, logits_cap);
                    g->tm.head_ms += (g6_now() - th) * 1e3;
                    if (hrc != 0) { rc = hrc; break; }
                    const int has = (i + 1 < n);
                    if (g74_logits_row(g74f, i, logits, g->hp.n_vocab, has,
                                       has ? ids[i + 1] : -1) != 0) {
                        g6_err(g, -12, "G74 logits: write failed at pos %d", (int)i);
                        rc = -12;
                        break;
                    }
                }
                fclose(g74f);
                for (int c = 0; c < 2; c++)
                    g->d[c].x = lx[c] + (size_t)(n - 1) * (size_t)ne;
                fprintf(stderr, "G74_LOGITS|file=%s|rows=%d|rc=%d\n",
                        g74p, (int)n, rc);
                fflush(stderr);
            }
        }
    }

    a->dense_ms   = g->tm.dense_ms;
    a->moe_ms     = g->tm.moe_ms;
    a->sync_ms    = g->tm.sync_ms;
    a->head_ms    = g->tm.head_ms;
    a->reduce_kib = g->tm.reduce_kib;
    a->n_reduce   = g->tm.n_reduce;
    a->n_launch   = g->tm.n_launch;

done:
    for (int c = 0; c < 2; c++) {
        if (ox[c])  g->d[c].x  = ox[c];
        if (opn[c]) g->d[c].pn = opn[c];
        if (cudaSetDevice(g->d[c].id) == cudaSuccess) {
            g71_buf_free(&gb[c]);
            if (bj[c].hn) g75_free(&bj[c]);
            if (lx[c]) cudaFree(lx[c]);
            if (lp[c]) cudaFree(lp[c]);
        }
    }
    cudaSetDevice(g->d[0].id);
    return rc;
}

/* ==================================================== G55: PREFILL =========
 * orn_prefill(ids, n): the prompt goes through the 40 layers in ONE call.
 *
 * WHAT IS BATCHED AND WHAT IS NOT, stated here because the numbers depend on it:
 *
 *   not batched (per-token loop, byte-for-byte the decode calls):
 *     attention (attn.cu orn_attn_layer_decode, incl. the KV append),
 *     delta-net (deltanet.cu orn_deltanet_token, incl. its carried state),
 *     routing (orn_moe_route_mv / _topk, once per token), the cross-card
 *     reduction (g6_reduce, once per sublayer per token), the MoE GEMVs
 *     (the _ind per-expert path), all norms and residual adds.
 *   dropped for prompt positions:
 *     output_norm + LM head + logits D2H (kept on the LAST position only).
 *
 * Every one of those "not batched" entries is a per-token sub-layer that owns a
 * sequential dependency (position, or carried recurrent state) or a frozen TU.
 * The 208 MiB of Q6_K head weights per card per position, on the other hand,
 * buy nothing at all for position i < n-1, and they were 65% of a decode token
 * on this box (G6 RESULT: head_ms=9.32 of ms_per_token=14.34).
 */
int orn_gpu2_prefill(orn_gpu2_model *g, const int32_t *ids, int32_t n,
                     float *logits, int32_t logits_cap, orn_gpu2_prefill_t *out)
{
    orn_gpu2_prefill_t a;
    memset(&a, 0, sizeof(a));
    if (!g || !ids || n <= 0) return -1;
    if (g->n_used + n > g->opt.n_ctx) {
        g6_err(g, -1, "prefill n=%d at pos=%d exceeds n_ctx=%d",
               n, g->n_used, g->opt.n_ctx);
        return -1;
    }
    if (!logits || logits_cap < g->hp.n_vocab) {
        g6_err(g, -1, "prefill needs a logits buffer: cap=%d need=%d",
               logits_cap, g->hp.n_vocab);
        return -1;
    }
    /* G55: the per-token rendezvous.  ON is the decode-equivalent behaviour
     * (the blocking logits D2H used to drain both cards once per token, and
     * that drain is what G31-A named).  This prefill path does not do a logits
     * D2H per position, so the same barrier has to be asked for by name -- and
     * the measurement says it is 83% of the whole prefill (align_ms 4431.9 of
     * wall 5355.0 at n=512), i.e. it buys ordering that G7's own rseq barrier
     * already provides.  Switchable so the two can be compared, and the KV /
     * gen_id equality is re-proved for whichever mode is used. */
    static int g55_pf_align = -1;
    if (g55_pf_align < 0) {
        const char *e = getenv("ORNITH_PREFILL_ALIGN");
        g55_pf_align = e ? atoi(e) : 1;
        fprintf(stderr, "PREFILL_ALIGN|on=%d|note=%s\n", g55_pf_align,
                g55_pf_align ? "per-token two-card rendezvous (decode-equivalent)"
                             : "off: the G7 zc-reduce rseq barrier is the only one");
        fflush(stderr);
    }
    /* G70: the layer-major switch.  G74 made it the default: the batched MoE
     * lives only inside this sweep, so BATCH_MOE=1 without it would be a no-op.
     * =0 still selects the token-major loop below, byte-for-byte as it was
     * (and the =0 red line -- KV md5 2f527fe7, GEN32 EQUAL -- is re-proved on
     * it after every landing). */
    static int g70_lm = -1;
    if (g70_lm < 0) {
        const char *e = getenv("ORNITH_PREFILL_LAYERMAJOR");
        g70_lm = e ? atoi(e) : 1;
        fprintf(stderr, "PREFILL_LAYERMAJOR|on=%d|note=%s\n", g70_lm ? 1 : 0,
                g70_lm ? "layer-major sweep (layout only, no batched MoE yet)"
                       : "token-major (default, unchanged)");
        fflush(stderr);
    }
    {
        /* G75: the batched dense projections live inside the layer-major
         * sweep, so =1 without it is a no-op.  Say so. */
        const char *pj = getenv("ORNITH_PREFILL_BATCH_PROJ");
        if (pj && atoi(pj) != 0 && !g70_lm) {
            fprintf(stderr, "PREFILL_BATCH_PROJ|ignored|"
                            "reason=ORNITH_PREFILL_LAYERMAJOR=0\n");
            fflush(stderr);
        }
    }
    int lm = g70_lm;
    if (lm && g->dump_on) {
        /* The per-layer dump tags are per-token; a layer-major sweep would
         * overwrite L%02d_* once per position.  Refuse rather than mislabel. */
        fprintf(stderr, "PREFILL_LAYERMAJOR|fallback=token-major|reason=dump_on\n");
        fflush(stderr);
        lm = 0;
    }
    const double t_all = g6_now();
    int rc = 0;
    if (lm) {
        rc = g70_prefill_layer_major(g, ids, n, logits, logits_cap,
                                    g55_pf_align, t_all, &a);
        a.wall_ms  = (g6_now() - t_all) * 1e3;
        a.n_tokens = g->n_used;
        if (out) *out = a;
        return rc;
    }
    for (int32_t i = 0; i < n && rc == 0; i++) {
        const int last = (i == n - 1);
        const double t0 = g6_now();
        rc = g6_eval_token_int(g, ids[i], g->n_used, logits, logits_cap, last);
        if (rc != 0) {
            g6_err(g, rc, "prefill token %d (pos %d)", i, g->n_used);
            break;
        }
        a.dense_ms   += g->tm.dense_ms;
        a.moe_ms     += g->tm.moe_ms;
        a.sync_ms    += g->tm.sync_ms;
        a.head_ms    += g->tm.head_ms;
        a.reduce_kib += g->tm.reduce_kib;
        a.n_reduce   += g->tm.n_reduce;
        a.n_launch   += g->tm.n_launch;
        if (!last && g55_pf_align) {
            /* The head's blocking D2H used to be the per-token rendezvous of
             * the two cards (G31-A).  Skipping the head removes the wall, not
             * a waste: the two timelines must still meet, or G7's rseq barrier
             * would be asked to bridge a gap it never had to bridge.  So the
             * barrier is called by name here, once per prompt position. */
            const double ta = g6_now();
            if (g6_token_align(g, "prefill") != 0) { rc = -11; break; }
            a.align_ms += (g6_now() - ta) * 1e3;
        }
        a.tok_wall_ms += (g6_now() - t0) * 1e3;
    }
    a.wall_ms  = (g6_now() - t_all) * 1e3;
    a.n_tokens = g->n_used;
    if (out) *out = a;
    return rc;
}

/* ---------------------------------------------------------- KV dump ----- */
int orn_gpu2_kv_dump(orn_gpu2_model *g, int32_t n_tokens, const char *path)
{
    if (!g || !path || n_tokens <= 0) return -1;
    if (!g->d[0].kv) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) { g6_err(g, -1, "kv dump: cannot open %s", path); return -1; }
    const int nl = g->hp.n_layer;
    const int re = orn_kv_row_elems(g->d[0].kv);
    const int eb = (orn_kv_type(g->d[0].kv) == ORN_KV_F16) ? 2 : 4;
    const size_t row = (size_t)re * (size_t)eb;
    const size_t nb  = row * (size_t)n_tokens;
    char *h = (char *)malloc(nb);
    if (!h) { fclose(f); return -1; }
    size_t wrote = 0;
    int nlay = 0;
    for (int c = 0; c < 2; c++) {
        if (cudaSetDevice(g->d[c].id) != cudaSuccess) { free(h); fclose(f); return -1; }
        for (int il = 0; il < nl; il++) {
            if (!g6_is_full_attn(il)) continue;
            for (int w = 0; w < 2; w++) {
                void *dp = w ? orn_kv_vptr(g->d[c].kv, il)
                             : orn_kv_kptr(g->d[c].kv, il);
                if (!dp) { free(h); fclose(f); return -1; }
                if (cudaMemcpy(h, dp, nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    free(h); fclose(f);
                    g6_err(g, -2, "kv dump card %d L%02d: %s", c, il,
                           cudaGetErrorString(cudaGetLastError()));
                    return -1;
                }
                if (fwrite(h, 1, nb, f) != nb) { free(h); fclose(f); return -1; }
                wrote += nb;
            }
            nlay++;
        }
    }
    /* ---- G55: the recurrent half of the carried state -------------------
     * Only the 10 full-attention layers have a KV cache; the other 30 carry a
     * delta-net state instead (16 v-head matrices + the conv ring).  A proof
     * that compares only the KV cache says nothing about 3/4 of the layers, so
     * both halves are dropped into the same file and compared byte for byte. */
    {
        int n_dn = 0;
        for (int il = 0; il < nl; il++) if (!g6_is_full_attn(il)) n_dn++;
        const size_t st_l = sizeof(float) * (size_t)g->nv_c * (size_t)g->ssm_hd *
                            (size_t)g->ssm_hd;
        const int conv_dim = 2 * g->nk_c * g->ssm_hd + g->nv_c * g->ssm_hd;
        const size_t cv_l = sizeof(float) * (size_t)(g->hp.ssm_conv_kernel - 1) *
                            (size_t)conv_dim;
        const size_t st_b = st_l * (size_t)n_dn, cv_b = cv_l * (size_t)n_dn;
        char *h2 = (char *)malloc(st_b > cv_b ? st_b : cv_b);
        if (!h2) { free(h); fclose(f); return -1; }
        for (int c = 0; c < 2; c++) {
            if (cudaSetDevice(g->d[c].id) != cudaSuccess) { free(h2); free(h); fclose(f); return -1; }
            if (cudaMemcpy(h2, g->d[c].dn_state, st_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
                free(h2); free(h); fclose(f); return -1;
            }
            if (fwrite(h2, 1, st_b, f) != st_b) { free(h2); free(h); fclose(f); return -1; }
            wrote += st_b;
            if (cudaMemcpy(h2, g->d[c].dn_conv, cv_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
                free(h2); free(h); fclose(f); return -1;
            }
            if (fwrite(h2, 1, cv_b, f) != cv_b) { free(h2); free(h); fclose(f); return -1; }
            wrote += cv_b;
        }
        free(h2);
        fprintf(stderr, "DN_DUMP|n_dn=%d|st_bytes=%zu|cv_bytes=%zu\n", n_dn, st_b, cv_b);
    }
    free(h);
    fclose(f);
    fprintf(stderr, "KV_DUMP|path=%s|tokens=%d|layers=%d|elem_bytes=%d|bytes=%zu\n",
            path, n_tokens, nlay / 2, eb, wrote);
    fflush(stderr);
    return 0;
}

/* Public wrapper: the decode entry point is unchanged for every other caller. */
int orn_gpu2_eval_token(orn_gpu2_model *g, int32_t token, int32_t pos,
                        float *logits, int32_t logits_cap)
{
    return g6_eval_token_int(g, token, pos, logits, logits_cap, 1);
}
