/* attn.cu -- G2 full-attention layer for the decode path (q_len = 1).
 *
 * Scope: one token at a time through one of the 10 full-attention layers
 * (3, 7, 11, 15, 19, 23, 27, 31, 35, 39).  The KV cache is written by the same
 * call, so "prefill" is simply this function applied at pos = 0, 1, ... n-1:
 * every step writes its own K/V row and attends over 0..pos.  That is the same
 * order the CPU oracle uses (forward.c layer_full_attn), which is what makes a
 * per-position comparison meaningful.
 *
 * Step order (docs/design/01-compute-graph.md s2.2, B1..B11).  The three items
 * that are easy to get silently wrong are marked !!!:
 *
 *   B1  h  = RMSNorm(x, attn_norm, 2048)                       [skip if x is
 *       already the dumped L%02d_norm row]
 *   B2  qg = attn_q . h                     8192 out
 *   B3  !!!  qg is HEAD-INTERLEAVED: head h owns qg[h*512, h*512+512), the
 *       first 256 rows are q_h and the next 256 are gate_h.  Splitting 8192
 *       into "first 4096 = q, last 4096 = gate" is wrong for 15 of the 16
 *       heads and produces a plausible-looking but garbage activation.
 *   B4  q_h = RMSNorm(q_h, attn_q_norm, 256)  per head, !!! BEFORE RoPE
 *   B5  k  = attn_k . h                     512 out  (2 KV heads x 256)
 *   B6  k_h = RMSNorm(k_h, attn_k_norm, 256)  per head, !!! BEFORE RoPE
 *   B7  v  = attn_v . h                     512 out, no norm
 *   B8  IMRoPE(q), IMRoPE(k)   first n_rot = 64 dims per head, NEOX half split
 *   B9  GQA: q head h uses kv head h / (n_head/n_head_kv)  (16/2 = 8:1)
 *       !!! scale = 1/sqrt(256) = 1/16.  head_dim is 256 for this template.
 *       delta-net also uses a 1/sqrt(128) scale; the two constants must never
 *       be shared.
 *   B10 !!! gate is sigmoid, applied elementwise: att *= sigmoid(z).
 *       (delta-net's z gate is SiLU -- different layer template, do not mix.)
 *   B11 attn_out = attn_output . att   [2048, 4096] . [4096]
 *
 * The result is the sublayer output BEFORE the residual add, i.e. the caller
 * does  x += attn_out  and only then  r = x; x += moe(post_norm(x)).
 *
 * Precision: every accumulator is fp32, one chain per lane plus a shfl
 * reduction; never half2 arithmetic, never a sequential half2 accumulator.
 * The only fp16 in this file is the KV *storage* format, chosen by kvcache.cu.
 *
 * Reuse policy: the GEMV (matvec.cu), RMSNorm (norm.cu), IMRoPE (rope.cu)
 * kernels are called as-is -- nothing is re-implemented here except the
 * attention core itself (scores / softmax / PV / gate), which G1 does not have.
 * The one exception is below: matvec.cu only instantiates NB = ncols/256 in
 * {1,2,4,8}, and attn_output is 4096 wide (NB = 16), so a reference-speed
 * warp-per-row GEMV lives here (see gemv_wide_*) instead of touching a file
 * that already passed 19/19.  Swap it for the tuned kernel once matvec.cu
 * grows an NB = 16 instantiation with R <= 4 (its shared-memory budget).
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <math.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "common.cuh"
#include "attn.cuh"
#include "attn_prof.cuh"   /* G15: sub-segment timeline inside TA_ATTN, opt-in */
#include "g21_rsel.cuh"     /* G21: ORNITH_ATTN_R override (unset = caller) */

#define ATTN_WARPS   8
#define ATTN_THREADS (ATTN_WARPS * 32)

/* G42 PV split (see the kernel comment before attn_pv_tile_kernel).  Declared
 * here because the workspace allocates the partials buffer. */
#define ATTN_PV_CHUNK_MIN   512   /* below this many tokens: one block, exact */
#define ATTN_PV_MAXCHUNKS   224   /* partials = MAXCHUNKS * n_head * hd fp32   */

/* G44 softmax split over the ctx axis (see the comment before
 * attn_sm_max_kernel).  Declared here because the workspace allocates the
 * per-(head, chunk) max/sum buffers. */
#define ATTN_SM_TILE     1024   /* tokens per chunk; ORNITH_ATTN_SM_TILE overrides */
#define ATTN_SM_MAXC       64   /* chunk cap per head => at most 64*n_head blocks */
#define ATTN_SM_MIN      1024   /* auto mode: split from this nt on              */

/* ==================================================== q / gate deinterleave */

__global__ void split_qgate_kernel(const float *__restrict__ qg,
                                   float *__restrict__ q, float *__restrict__ z,
                                   int head_dim)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int src = h * 2 * head_dim;
    q[h * head_dim + d] = qg[src + d];
    z[h * head_dim + d] = qg[src + head_dim + d];
}

extern "C" void orn_attn_split_qgate(const float *qg, float *q, float *z,
                                     int n_head, int head_dim)
{
    if (!qg || !q || !z || n_head <= 0 || head_dim <= 0 || head_dim > 1024) return;
    split_qgate_kernel<<<n_head, head_dim>>>(qg, q, z, head_dim);
}

/* ================================================ wide GEMV (NB = 16 path) ==
 * Reference-speed row dot: one warp per row, lane `lane` owns weight
 * (g*32 + lane) of every 32-weight group, so the element index inside a
 * 256-block is g*32 + lane for g = 0..7.  The 6-bit / 8-bit unpack uses the
 * scalar decode from common.cuh (get_scale_min_k4), i.e. the same formulas the
 * verified dequantize kernel mirrors, so this cannot drift from the layout.
 * It is only reached for ncols > 2048 (attn_output, 4096 wide).
 */

__device__ __forceinline__ float row_dot_wide(const uint8_t *row, int type,
                                              const float *__restrict__ x,
                                              int nb, int lane)
{
    float acc = 0.f;

    if (type == ORN_T_Q4K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = row + (size_t)b * 144;
            const float d    = __half2float(*reinterpret_cast<const __half *>(bp + 0));
            const float dmin = __half2float(*reinterpret_cast<const __half *>(bp + 2));
            const uint8_t *scales = bp + 4;
            const uint8_t *qs     = bp + 16;
            for (int g = 0; g < 8; ++g) {
                uint8_t sc, m;
                get_scale_min_k4(g, scales, &sc, &m);
                /* even group = low nibble, odd group = high nibble,
                 * pair index g/2 (32 qs bytes per pair) -- same as dequant */
                const uint8_t qv = qs[(g >> 1) * 32 + lane];
                const float nib = (float)((g & 1) ? (qv >> 4) : (qv & 0x0Fu));
                const float wv = (d * (float)sc) * nib - dmin * (float)m;
                acc = fmaf(wv, x[b * QK_K + g * 32 + lane], acc);
            }
        }
    } else if (type == ORN_T_Q6K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = row + (size_t)b * 210;
            const float d = __half2float(*reinterpret_cast<const __half *>(bp + 208));
            for (int g = 0; g < 8; ++g) {
                const int e   = g * 32 + lane;
                const int nh2 = e >> 7;             /* half 0 / 1 */
                const int p   = e & 127;
                const int q   = p >> 5;             /* quarter 0..3 */
                const int l   = p & 31;
                const int is  = l >> 4;
                const uint8_t bq = bp[nh2 * 64 + l + ((q & 1) ? 32 : 0)];
                const int nib = (q >= 2) ? (int)(bq >> 4) : (int)(bq & 0x0Fu);
                const int hi  = (int)((bp[128 + nh2 * 32 + l] >> (2 * q)) & 3u) << 4;
                const int qi  = (nib | hi) - 32;
                const int8_t *sc = reinterpret_cast<const int8_t *>(bp + 192) + nh2 * 8;
                const float wv = d * (float)(int)sc[is + 2 * q] * (float)qi;
                acc = fmaf(wv, x[b * QK_K + e], acc);
            }
        }
    }
    return acc;
}

/* fallback, unused when the native kernel covers the width: kept deliberately.
 * G1-FIX made matvec.cu instantiate Q4_K for NB <= 16, so this kernel now only
 * serves Q6_K with nb > 8 (no such tensor in this model) -- one path, one set of
 * numbers, is the point.  Do not delete it: it is the escape hatch if the native
 * NB = 16 kernel ever has to be backed out. */
__global__ void gemv_wide_kernel(const uint8_t *__restrict__ W, int type,
                                 const float *__restrict__ x,
                                 float *__restrict__ y, int nrows, int nb,
                                 size_t row_bytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ATTN_WARPS + warp;
    if (row >= nrows) return;

    float a = row_dot_wide(W + (size_t)row * row_bytes, type, x, nb, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;
}

/* One dispatch for every weight of the layer: the tuned G1 kernels when the
 * shape is instantiated there, the reference-speed warp kernel otherwise.
 * `tag` only feeds the failure line, so a bad type names the tensor. */
static int matvec_any(const void *W, int type, const float *x, float *y,
                      int nrows, int ncols, int rows_per_warp, const char *tag)
{
    if (!W || !x || !y || nrows <= 0 || ncols <= 0) {
        fprintf(stderr, "ATTN_ERR|code=-17|step=matvec_%s|null pointer or empty shape"
                        " W=%p x=%p y=%p nrows=%d ncols=%d\n",
                tag, W, (const void *)x, (void *)y, nrows, ncols);
        return -1;
    }

    if (type == ORN_T_F32) { orn_matvec_f32((const float *)W, x, y, nrows, ncols); return 0; }
    if (type == ORN_T_F16) { orn_matvec_f16(W, x, y, nrows, ncols); return 0; }
    if (type != ORN_T_Q4K && type != ORN_T_Q6K) {
        fprintf(stderr, "ATTN_ERR|code=-17|step=matvec_%s|unsupported ggml type %d"
                        " (want 12=Q4_K or 14=Q6_K)\n", tag, type);
        return -1;
    }
    if ((ncols % QK_K) != 0) {
        fprintf(stderr, "ATTN_ERR|code=-17|step=matvec_%s|ncols=%d is not a multiple"
                        " of 256\n", tag, ncols);
        return -1;
    }

    const int nb = ncols / QK_K;
    /* G1-FIX: matvec.cu now instantiates Q4_K up to NB = 16 (the 4096-wide
     * attn_output; rows_per_warp 8 is clamped to 4 there because NB = 16 doubles
     * the static shared stash), so the native kernel covers every Q4_K width in
     * this layer and the wide reference kernel is left as the Q6_K-only path
     * for nb > 8.  Before the fix `nb <= 8` sent a 4096-wide attn_output to
     * gemv_wide_kernel, and a silently-uninstantiated native call anywhere else
     * would have left y at 0. */
    /* A/B escape hatch for the 4096-wide path: ORNITH_ATTN_WO_WIDE=1 forces the
     * reference-speed warp GEMV below (verified against the CPU oracle at
     * vec_rel 2.2e-7 by tmp/g2_wide_mirror.c) so the native NB = 16 kernel and
     * the wide kernel can be compared inside one window. */
    static int wide_force = -1;
    if (wide_force < 0) wide_force = getenv("ORNITH_ATTN_WO_WIDE") ? 1 : 0;
    /* G21: the caller's rows_per_warp stays the default, so an unset
     * ORNITH_ATTN_R is a no-op; the knob exists because this wrapper is the
     * single place every attention projection passes through. */
    const int rpw = g21_attn_r(rows_per_warp);

    if (type == ORN_T_Q4K && nb <= 16 && !(wide_force && nb > 8)) {
        if (orn_matvec_q4k_w(W, x, y, nrows, ncols, rpw, g22_attn_wpb()) != 0) {
            fprintf(stderr, "ATTN_ERR|code=-17|step=matvec_%s|native Q4_K GEMV"
                            " refused ncols=%d\n", tag, ncols);
            return -1;
        }
        return 0;
    }
    if (nb <= 8) {
        if (orn_matvec_q6k_w(W, x, y, nrows, ncols, rpw, g22_attn_wpb()) != 0) {
            fprintf(stderr, "ATTN_ERR|code=-17|step=matvec_%s|native Q6_K GEMV"
                            " refused ncols=%d\n", tag, ncols);
            return -1;
        }
        return 0;
    }
    const size_t rb = (size_t)nb * (type == ORN_T_Q4K ? 144u : 210u);
    gemv_wide_kernel<<<(nrows + ATTN_WARPS - 1) / ATTN_WARPS, ATTN_THREADS>>>(
        (const uint8_t *)W, type, x, y, nrows, nb, rb);
    return 0;
}

/* ================================================================ workspace */

struct orn_attn_ws {
    int    n_ctx;
    int    n_head;
    int    n_head_kv;
    int    head_dim;
    int    n_embd;
    int    n_rot;
    int    invf_ready;   /* 1 once orn_attn_ws_set_inv_freq has uploaded a table */
    float *h;         /* [n_embd]                            */
    float *qg;        /* [2*n_head*head_dim]                 */
    float *q;         /* [n_head*head_dim]                   */
    float *z;         /* [n_head*head_dim]  (gate)           */
    float *kb;        /* [n_head_kv*head_dim]                */
    float *vb;        /* [n_head_kv*head_dim]                */
    float *att;       /* [n_head*head_dim]                   */
    float *att_pre;   /* [n_head*head_dim] att before the gate (debug only) */
    int    dbg;       /* 1 = snapshot att before the gate, see orn_attn_ws_peek */
    float *sc;        /* [n_head*n_ctx] scores/softmax       */
    float *pvpart;    /* G42 [ATTN_PV_MAXCHUNKS][n_head][head_dim] partials */
    float *sm_pm;     /* G44 [n_head][ATTN_SM_MAXC] per-chunk softmax maxima  */
    float *sm_ps;     /* G44 [n_head][ATTN_SM_MAXC] per-chunk softmax sums    */
    float *cs;        /* [n_rot] cos/sin pairs               */
    float *inv_freq;  /* [n_rot/2]                           */
    int32_t *pos4;    /* [4]                                 */
};

static float *ws_alloc(float **p, size_t n)
{
    if (cudaMalloc((void **)p, sizeof(float) * n) != cudaSuccess) { *p = 0; return 0; }
    return *p;
}

extern "C" struct orn_attn_ws *orn_attn_ws_new(int n_ctx, int n_head, int n_head_kv,
                                               int head_dim, int n_embd)
{
    if (n_ctx <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || n_embd <= 0)
        return 0;
    orn_attn_ws *ws = (orn_attn_ws *)calloc(1, sizeof(orn_attn_ws));
    if (!ws) return 0;
    ws->n_ctx = n_ctx; ws->n_head = n_head; ws->n_head_kv = n_head_kv;
    ws->head_dim = head_dim; ws->n_embd = n_embd; ws->n_rot = 64;

    const size_t nhd = (size_t)n_head * head_dim;
    const size_t nkd = (size_t)n_head_kv * head_dim;
    int ok = (ws_alloc(&ws->h, n_embd) && ws_alloc(&ws->qg, 2 * nhd) &&
              ws_alloc(&ws->q, nhd) && ws_alloc(&ws->z, nhd) &&
              ws_alloc(&ws->kb, nkd) && ws_alloc(&ws->vb, nkd) &&
              ws_alloc(&ws->att, nhd) && ws_alloc(&ws->att_pre, nhd) &&
              ws_alloc(&ws->sc, (size_t)n_head * n_ctx) &&
              ws_alloc(&ws->pvpart, (size_t)ATTN_PV_MAXCHUNKS * nhd) &&
              ws_alloc(&ws->sm_pm, (size_t)ATTN_SM_MAXC * n_head) &&
              ws_alloc(&ws->sm_ps, (size_t)ATTN_SM_MAXC * n_head) &&
              ws_alloc(&ws->cs, 64) && ws_alloc(&ws->inv_freq, 64));
    if (ok && cudaMalloc((void **)&ws->pos4, sizeof(int32_t) * 4) != cudaSuccess)
        ws->pos4 = 0;
    if (!ok || !ws->pos4) { orn_attn_ws_free(ws); return 0; }
    return ws;
}

extern "C" void orn_attn_ws_free(struct orn_attn_ws *ws)
{
    if (!ws) return;
    if (ws->h) cudaFree(ws->h);
    if (ws->qg) cudaFree(ws->qg);
    if (ws->q) cudaFree(ws->q);
    if (ws->z) cudaFree(ws->z);
    if (ws->kb) cudaFree(ws->kb);
    if (ws->vb) cudaFree(ws->vb);
    if (ws->att) cudaFree(ws->att);
    if (ws->att_pre) cudaFree(ws->att_pre);
    if (ws->sc) cudaFree(ws->sc);
    if (ws->pvpart) cudaFree(ws->pvpart);
    if (ws->sm_pm) cudaFree(ws->sm_pm);
    if (ws->sm_ps) cudaFree(ws->sm_ps);
    if (ws->cs) cudaFree(ws->cs);
    if (ws->inv_freq) cudaFree(ws->inv_freq);
    if (ws->pos4) cudaFree(ws->pos4);
    free(ws);
}

extern "C" int orn_attn_ws_set_inv_freq(struct orn_attn_ws *ws,
                                        const float *inv_freq, int n_rot)
{
    if (!ws || !inv_freq || n_rot <= 0 || (n_rot & 1) || n_rot > 64) return -1;
    ws->n_rot = n_rot;
    ws->invf_ready = 0;
    if (cudaMemcpy(ws->inv_freq, inv_freq, sizeof(float) * (n_rot / 2),
                   cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    ws->invf_ready = 1;
    return 0;
}

/* ================================================================ attention ==
 * Decode attention: q_len = 1, nt = pos+1 cached keys/values.
 *
 *   scores : one warp per token, 8 tokens per block.  G43 default: the block
 *            owns the whole GQA group, so the shared K row is read once for all
 *            NH q heads (grid (ceil(nt/8), n_head_kv)); ORNITH_ATTN_SC=0 falls
 *            back to the old grid (n_head, ceil(nt/8)), one block per q head.
 *            Lane i accumulates 8 of the 256 dims of one dot product in fp32.
 *   softmax: one block per head over the whole row (max, exp, sum, scale);
 *            runs on `sc` in place, exactly the CPU's max-subtract form.
 *            G44 default: the row of one head is cut into n_chunks tiles, one
 *            block per (head, chunk), three kernels; below ATTN_SM_MIN tokens
 *            one block per head runs the original kernel bit-identically.
 *   PV     : one block per head, thread = output dim, warp = token stripe;
 *            the 8 stripe partials are summed through shared memory in fp32.
 */

__global__ void attn_scores_kernel(const float *__restrict__ q,
                                   const void *__restrict__ K, int kvtype,
                                   int stride, float *__restrict__ sc,
                                   int nt, int grp, int head_dim, float scale)
{
    const int h    = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.y * ATTN_WARPS + warp;
    if (t >= nt) return;

    const int g = h / grp;
    const size_t base = (size_t)t * stride + (size_t)g * head_dim;
    const float *qh = q + (size_t)h * head_dim;

    float a = 0.f;
    if (kvtype == ORN_KV_F16) {
        const __half *Kp = (const __half *)K + base;
        for (int i = lane; i < head_dim; i += 32)
            a = fmaf(qh[i], __half2float(Kp[i]), a);
    } else {
        const float *Kp = (const float *)K + base;
        for (int i = lane; i < head_dim; i += 32)
            a = fmaf(qh[i], Kp[i], a);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (lane == 0) sc[(size_t)h * nt + t] = a * scale;
}

/* ============================== G43: scores, whole GQA group per block =======
 * G42 removed the redundant V read in PV (GQA 8:1 => the eight q heads of one kv
 * head were re-reading the same V head eight times).  The scores kernel had the
 * SAME disease: grid(n_head, ceil(nt/8)) launches one block per (q head, token
 * tile), so the eight q heads sharing kv head g all read the very same K row.
 * The ctx axis was already tiled there (32768 blocks at nt=32K), so the only
 * thing wrong was the redundancy in the *input*: every K byte left DRAM 8 times.
 *
 * This kernel keeps one warp per token -- the per-token dot products keep the
 * exact shape they had -- but gives a block the WHOLE GQA group: the warp pulls
 * its K row into registers ONCE (ATTN_SC_KMAX floats per lane) and then runs
 * NH = GQA group size dot products against the NH q heads that share that row.
 * Output stays sc[head][token]: the eight q heads each keep their own score row,
 * only the K input is shared (it is the traffic, not the flops, that is wrong).
 *
 * BIT EQUALITY: exact, unlike the PV split.  Per head this executes
 *     for (i = lane; i < head_dim; i += 32) a = fmaf(q[i], k[i], a);
 * i.e. the same addends in the same order as attn_scores_kernel, then the same
 * five shfl_down steps and the same `a * scale` store.  So the scores are
 * bit-identical to the old kernel, and the token stream cannot move.
 * ORNITH_ATTN_SC=0 keeps the old kernel as the A/B control.
 *
 * Side effect: this launch is 1-D in the token axis (gridDim.x), so the
 * documented pos <= 524279 ceiling that came from gridDim.y in the old
 * grid(n_head, ceil(nt/8)) launch no longer applies to this path.
 */
#define ATTN_SC_KMAX  8      /* head_dim <= 256 in the fast path (head_dim/32) */
#define ATTN_SC_MIN   1024   /* auto mode: below this nt the old launch is fine */

template <int NH>
__global__ void attn_scores_grp_kernel(const float *__restrict__ q,
                                       const void *__restrict__ K, int kvtype,
                                       int stride, float *__restrict__ sc,
                                       int nt, int grp, int head_dim, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.x * ATTN_WARPS + warp;
    if (t >= nt) return;

    const int g = blockIdx.y;                  /* one kv head per launch */
    (void)grp;                                 /* == NH, kept for signature */
    const size_t base = (size_t)t * stride + (size_t)g * head_dim;

    /* the shared K row, once */
    float k[ATTN_SC_KMAX];
    if (kvtype == ORN_KV_F16) {
        const __half *Kp = (const __half *)K + base;
#pragma unroll
        for (int r = 0; r < ATTN_SC_KMAX; ++r) {
            const int i = lane + 32 * r;
            k[r] = (i < head_dim) ? __half2float(Kp[i]) : 0.f;
        }
    } else {
        const float *Kp = (const float *)K + base;
#pragma unroll
        for (int r = 0; r < ATTN_SC_KMAX; ++r) {
            const int i = lane + 32 * r;
            k[r] = (i < head_dim) ? Kp[i] : 0.f;
        }
    }

    float a[NH];
#pragma unroll
    for (int j = 0; j < NH; ++j) a[j] = 0.f;

    const float *q0 = q + (size_t)g * NH * head_dim;
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        const float *qh = q0 + (size_t)j * head_dim;
#pragma unroll
        for (int r = 0; r < ATTN_SC_KMAX; ++r) {
            const int i = lane + 32 * r;
            if (i < head_dim) a[j] = fmaf(qh[i], k[r], a[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < NH; ++j) {
        float v = a[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sc[(size_t)(g * NH + j) * nt + t] = v * scale;
    }
}

__device__ __forceinline__ float block_reduce_max(float v, float *sh)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __syncthreads();                     /* sh may still be read by the caller
                                          * of the previous reduction */
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float m = sh[0];
    for (int i = 1; i < ATTN_WARPS; ++i) m = fmaxf(m, sh[i]);
    return m;
}

__device__ __forceinline__ float block_reduce_sum(float v, float *sh)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __syncthreads();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float m = sh[0];
    for (int i = 1; i < ATTN_WARPS; ++i) m += sh[i];
    return m;
}

__global__ void attn_softmax_kernel(float *__restrict__ sc, int nt)
{
    __shared__ float sh[ATTN_WARPS];
    const int h = blockIdx.x;
    float *p = sc + (size_t)h * nt;

    float mx = -INFINITY;
    for (int t = threadIdx.x; t < nt; t += blockDim.x) mx = fmaxf(mx, p[t]);
    mx = block_reduce_max(mx, sh);

    float sum = 0.f;
    for (int t = threadIdx.x; t < nt; t += blockDim.x) {
        const float e = expf(p[t] - mx);
        p[t] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum, sh);

    const float inv = (sum > 0.f) ? 1.f / sum : 0.f;
    for (int t = threadIdx.x; t < nt; t += blockDim.x) p[t] *= inv;
}

/* ================================ G44: softmax, split over the ctx axis =====
 * WHY.  attn_softmax_kernel above is launched <<<n_head, 256>>> -- 8 blocks on a
 * 56-SM P100 -- and each block walks the whole 0..nt-1 row three times (max,
 * exp+sum, scale).  That is exactly the shape G42 removed from PV: 8/56 of the
 * machine does the work, so at 32K the segment costs 0.106 ms of pure
 * context term.  Measured at G43: fn_softmax 0.1309 ms/call at pos=32768 vs
 * 0.0252 at pos=4096, i.e. 22 % of the whole context term of the layer.
 *
 * WHAT.  Same three passes, but the row of one head is cut into n_chunks
 * contiguous tiles and the block index is (head, chunk): grid(n_head, n_chunks),
 * so
 * 32K runs 8 x 8 = 64 blocks instead of 8.  Three small kernels, no atomics:
 *
 *   attn_sm_max_kernel    pm[h][c] = max over chunk c            (1 read)
 *   attn_sm_expsum_kernel mx = max_c pm[h][c]; sc[t] = exp(sc[t]-mx);
 *                         ps[h][c] = sum over chunk c            (read+write)
 *   attn_sm_scale_kernel  total = sum_c ps[h][c]; sc[t] *= 1/total (read+write)
 *
 * The max over the chunk maxima is exact (fmaxf is order-free), so `mx` and
 * therefore every exp() argument is BIT-IDENTICAL to the single-block kernel.
 * The one thing that does change above ATTN_SM_MIN is the fp32 ADDTION ORDER of
 * the denominator: the old kernel chains per-thread strided partials, then a
 * warp tree, then the 8 warp partials; here each chunk chains its own partials
 * and the chunks are then chained in ascending order.  A chunked sum cannot be
 * made bit-equal to a single chain -- a per-lane chain is sequential and the
 * chunk partials must start at 0 -- so this is NOT constructively bit-exact
 * (unlike the G43 scores de-duplication).  Handled the G42 way: below the
 * threshold the ORIGINAL kernel runs unchanged (so BARE / short-ctx decode is
 * bit-identical by construction), and above it the token sequence is gated with
 * an A/B run instead of the logits bits.
 *
 * ORNITH_ATTN_SM:      0 = old kernel (A/B control), 1 = split whenever
 *                      n_chunks >= 2, 2 = auto (default, nt >= ATTN_SM_MIN).
 * ORNITH_ATTN_SM_TILE: tokens per chunk (default ATTN_SM_TILE = 512); small
 *                      values exist so the split can be forced at the tiny nt
 *                      of a gate probe.
 */

static int attn_sm_chunks(int nt, int tile_in, int *chunk_out)
{
    int chunk = (tile_in > 0) ? tile_in : ATTN_SM_TILE;
    int n = (nt + chunk - 1) / chunk;
    if (n > ATTN_SM_MAXC) {
        chunk = (nt + ATTN_SM_MAXC - 1) / ATTN_SM_MAXC;
        n = (nt + chunk - 1) / chunk;
    }
    if (n < 1) n = 1;
    if (chunk_out) *chunk_out = chunk;
    return n;
}

__global__ void attn_sm_max_kernel(const float *__restrict__ sc,
                                   float *__restrict__ pm, int nt, int nch,
                                   int chunk)
{
    __shared__ float sh[ATTN_WARPS];
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    int lo = c * chunk;
    int hi = lo + chunk;
    if (hi > nt) hi = nt;
    const float *p = sc + (size_t)h * nt;

    float mx = -INFINITY;
    if (lo < hi)
        for (int t = lo + threadIdx.x; t < hi; t += ATTN_THREADS)
            mx = fmaxf(mx, p[t]);
    mx = block_reduce_max(mx, sh);
    if (threadIdx.x == 0) pm[(size_t)h * nch + c] = mx;
}

__global__ void attn_sm_expsum_kernel(float *__restrict__ sc,
                                      const float *__restrict__ pm,
                                      float *__restrict__ ps, int nt, int nch,
                                      int chunk)
{
    __shared__ float sh[ATTN_WARPS];
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    int lo = c * chunk;
    int hi = lo + chunk;
    if (hi > nt) hi = nt;

    /* the global max is order-free, so it is bit-identical to the old mx */
    const float *pmh = pm + (size_t)h * nch;
    float mx = -INFINITY;
    for (int i = 0; i < nch; ++i) mx = fmaxf(mx, pmh[i]);

    float *p = sc + (size_t)h * nt;
    float sum = 0.f;
    if (lo < hi)
        for (int t = lo + threadIdx.x; t < hi; t += ATTN_THREADS) {
            const float e = expf(p[t] - mx);
            p[t] = e;
            sum += e;
        }
    sum = block_reduce_sum(sum, sh);
    if (threadIdx.x == 0) ps[(size_t)h * nch + c] = sum;
}

__global__ void attn_sm_scale_kernel(float *__restrict__ sc,
                                     const float *__restrict__ ps, int nt,
                                     int nch, int chunk)
{
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    int lo = c * chunk;
    int hi = lo + chunk;
    if (hi > nt) hi = nt;

    /* every block recomputes the same total in the same chunk order, so they
     * all write the same `inv` -- no cross-block communication needed */
    const float *psh = ps + (size_t)h * nch;
    float total = 0.f;
    for (int i = 0; i < nch; ++i) total += psh[i];
    const float inv = (total > 0.f) ? 1.f / total : 0.f;

    float *p = sc + (size_t)h * nt;
    if (lo < hi)
        for (int t = lo + threadIdx.x; t < hi; t += ATTN_THREADS) p[t] *= inv;
}

/* One block per head, one thread per output dimension.  Every thread walks the
 * whole 0..nt-1 token range itself: no cross-thread reduction, no shared
 * memory.
 *
 * HISTORY -- do not "optimise" this back into warp stripes without doing the
 * arithmetic first.  The first version split the token axis over the 8 warps
 * and combined the 8 partial sums through shared memory:
 *
 *     for (t = warp; t < nt; t += 8) a = fmaf(w[t], v(t,d), a);
 *     sh[warp*blockDim.x + d] = a;  __syncthreads();
 *     s = sh[d] + sh[256+d] + ... ;
 *
 * That is impossible with one thread per dimension: thread d lives in warp
 * d/32, so `warp` is determined by d, not a token stripe.  Each thread therefore
 * only ever visited tokens {d/32, d/32+8, ...}, and the reduction read
 * sh[256+d] .. sh[1792+d], i.e. slots that no warp ever wrote -- uninitialised
 * shared memory.  att came out ~6x too small with no relation to the correct
 * value, which read exactly like a broken KV lookup and cost two windows.
 *
 * Four independent fp32 accumulator chains (like norm.cu) keep the dependency
 * chain short enough for a long context without changing the gate.
 */
__global__ void attn_pv_kernel(const void *__restrict__ V, int kvtype, int stride,
                               const float *__restrict__ sc,
                               float *__restrict__ out, int nt, int grp,
                               int head_dim)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int g = h / grp;
    const float *w = sc + (size_t)h * nt;
    const size_t base = (size_t)g * head_dim + d;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int t = 0;

    if (kvtype == ORN_KV_F16) {
        const __half *Vp = (const __half *)V + base;
        for (; t + 4 <= nt; t += 4) {
            a0 = fmaf(w[t + 0], __half2float(Vp[(size_t)(t + 0) * stride]), a0);
            a1 = fmaf(w[t + 1], __half2float(Vp[(size_t)(t + 1) * stride]), a1);
            a2 = fmaf(w[t + 2], __half2float(Vp[(size_t)(t + 2) * stride]), a2);
            a3 = fmaf(w[t + 3], __half2float(Vp[(size_t)(t + 3) * stride]), a3);
        }
        for (; t < nt; ++t) a0 = fmaf(w[t], __half2float(Vp[(size_t)t * stride]), a0);
    } else {
        const float *Vp = (const float *)V + base;
        for (; t + 4 <= nt; t += 4) {
            a0 = fmaf(w[t + 0], Vp[(size_t)(t + 0) * stride], a0);
            a1 = fmaf(w[t + 1], Vp[(size_t)(t + 1) * stride], a1);
            a2 = fmaf(w[t + 2], Vp[(size_t)(t + 2) * stride], a2);
            a3 = fmaf(w[t + 3], Vp[(size_t)(t + 3) * stride], a3);
        }
        for (; t < nt; ++t) a0 = fmaf(w[t], Vp[(size_t)t * stride], a0);
    }

    out[(size_t)h * head_dim + d] = (a0 + a1) + (a2 + a3);
}

/* ============================== G42: PV split over the ctx axis ============
 * WHY.  attn_pv_kernel above is launched <<<n_head, head_dim>>> -- 8 blocks on
 * a 56-SM P100 (per card the full-attention layers are 8 q heads / 1 kv head /
 * head_dim 256) -- and each block walks the WHOLE 0..nt-1 range serially with
 * thread d owning one output dimension.  G39 measured the logical scan at
 * 10.7 GB/s f32 / 4.9 GB/s f16 against a 243 GB/s reachable line, i.e. the scan
 * is occupancy bound: 8 of 56 SMs run, and each running SM holds 8 of 64 warps.
 *
 * WHAT.  Cut the token range into n_chunks contiguous tiles.  Block (chunk,
 * head group) accumulates its tile's partial output, and one small reduce
 * kernel sums the tiles:
 *
 *   O[hd] = sum_t p_t V_t = sum_chunk ( sum_{t in chunk} p_t V_t )
 *
 * The tiles are disjoint, so the two forms are algebraically equal and differ
 * only in fp32 summation order.  NH = heads per block is the second axis: with
 * GQA 8:1 the eight q heads of one kv head read the SAME V rows, so NH = 8
 * reads V once instead of eight times.  That redundancy, not the flops, is the
 * traffic term the measurement singled out.
 *
 * SAFETY / BIT EQUALITY.  nt <= ATTN_PV_CHUNK_MIN gives n_chunks == 1 and the
 * ORIGINAL kernel is called unchanged, so short-context decode -- the
 * `BARE 32 token EQUAL` gate -- is bit-identical by construction.  Above the
 * threshold only the summation order changes; that is gated on the generated
 * token sequence (ORNITH_ATTN_PV=0 old vs =2 new, same prompt), never on
 * logits bits.
 *
 * ORNITH_ATTN_PV: 0 = original single block per head, 1 = block per
 * (head, chunk) (no V de-duplication, L2 has to catch it), 2 = block per
 * (kv head, chunk) with the whole GQA group accumulated in one block (default).
 */
template <int NH>
__global__ void attn_pv_tile_kernel(const void *__restrict__ V, int kvtype,
                                    int stride, const float *__restrict__ sc,
                                    float *__restrict__ part, int t0, int chunk,
                                    int nt, int grp, int head_dim)
{
    const int bs = blockIdx.y;              /* head group                    */
    const int d  = threadIdx.x;             /* output dimension              */
    if (d >= head_dim) return;

    const int h0 = bs * NH;                 /* first q head of this block    */
    const int a  = t0 + (int)blockIdx.x * chunk;
    int b = a + chunk;
    if (b > nt) b = nt;
    if (a >= nt) b = a;                     /* empty tile: write zeros       */

    const size_t base = (size_t)(h0 / grp) * head_dim + d;
    const float *w0 = sc + (size_t)h0 * nt;

    float acc[NH][4];
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        acc[j][0] = 0.f; acc[j][1] = 0.f; acc[j][2] = 0.f; acc[j][3] = 0.f;
    }

    int t = a;
    if (kvtype == ORN_KV_F16) {
        const __half *Vp = (const __half *)V + base;
        for (; t + 4 <= b; t += 4) {
            const float v0 = __half2float(Vp[(size_t)(t + 0) * stride]);
            const float v1 = __half2float(Vp[(size_t)(t + 1) * stride]);
            const float v2 = __half2float(Vp[(size_t)(t + 2) * stride]);
            const float v3 = __half2float(Vp[(size_t)(t + 3) * stride]);
#pragma unroll
            for (int j = 0; j < NH; ++j) {
                const float *w = w0 + (size_t)j * nt;
                acc[j][0] = fmaf(w[t + 0], v0, acc[j][0]);
                acc[j][1] = fmaf(w[t + 1], v1, acc[j][1]);
                acc[j][2] = fmaf(w[t + 2], v2, acc[j][2]);
                acc[j][3] = fmaf(w[t + 3], v3, acc[j][3]);
            }
        }
        for (; t < b; ++t) {
            const float v = __half2float(Vp[(size_t)t * stride]);
#pragma unroll
            for (int j = 0; j < NH; ++j)
                acc[j][0] = fmaf((w0 + (size_t)j * nt)[t], v, acc[j][0]);
        }
    } else {
        const float *Vp = (const float *)V + base;
        for (; t + 4 <= b; t += 4) {
            const float v0 = Vp[(size_t)(t + 0) * stride];
            const float v1 = Vp[(size_t)(t + 1) * stride];
            const float v2 = Vp[(size_t)(t + 2) * stride];
            const float v3 = Vp[(size_t)(t + 3) * stride];
#pragma unroll
            for (int j = 0; j < NH; ++j) {
                const float *w = w0 + (size_t)j * nt;
                acc[j][0] = fmaf(w[t + 0], v0, acc[j][0]);
                acc[j][1] = fmaf(w[t + 1], v1, acc[j][1]);
                acc[j][2] = fmaf(w[t + 2], v2, acc[j][2]);
                acc[j][3] = fmaf(w[t + 3], v3, acc[j][3]);
            }
        }
        for (; t < b; ++t) {
            const float v = Vp[(size_t)t * stride];
#pragma unroll
            for (int j = 0; j < NH; ++j)
                acc[j][0] = fmaf((w0 + (size_t)j * nt)[t], v, acc[j][0]);
        }
    }

    float *p = part + ((size_t)blockIdx.x * gridDim.y + bs) *
                      (size_t)(NH * head_dim);
#pragma unroll
    for (int j = 0; j < NH; ++j)
        p[(size_t)j * head_dim + d] = (acc[j][0] + acc[j][1]) +
                                      (acc[j][2] + acc[j][3]);
}

__global__ void attn_pv_reduce_kernel(const float *__restrict__ part,
                                      float *__restrict__ out, int n_chunks,
                                      int nby, int NH, int head_dim)
{
    const int h  = blockIdx.x;
    const int d  = threadIdx.x;
    if (d >= head_dim) return;
    const int bs = h / NH;
    const int j  = h - bs * NH;
    const size_t row = (size_t)(NH * head_dim);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float v = part[(size_t)c * nby * row + (size_t)bs * row +
                             (size_t)j * head_dim + d];
        if ((c & 3) == 0)      s0 += v;
        else if ((c & 3) == 1) s1 += v;
        else if ((c & 3) == 2) s2 += v;
        else                   s3 += v;
    }
    out[(size_t)h * head_dim + d] = (s0 + s1) + (s2 + s3);
}

/* chunk count for a given nt: 1 below ATTN_PV_CHUNK_MIN so the caller can fall
 * back to the bit-identical single-block kernel. */
static int attn_pv_chunks(int nt, int *chunk_out)
{
    int chunk = ATTN_PV_CHUNK_MIN;
    if (nt > chunk * ATTN_PV_MAXCHUNKS)
        chunk = (nt + ATTN_PV_MAXCHUNKS - 1) / ATTN_PV_MAXCHUNKS;
    const int n = (nt + chunk - 1) / chunk;
    if (chunk_out) *chunk_out = chunk;
    return n;
}

__device__ __forceinline__ float dev_sigmoid_attn(float x)
{
    /* overflow-free 1/(1+e^-x); agrees with forward.c fsigmoid() to <= 1 ulp
     * and never returns inf/inf for a large |activation| */
    if (x >= 0.f) { const float e = expf(-x); return 1.f / (1.f + e); }
    const float e = expf(x);
    return e / (1.f + e);
}

__global__ void gate_mul_kernel(float *__restrict__ att,
                                const float *__restrict__ z, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        att[i] *= dev_sigmoid_attn(z[i]);
}

/* ====================================================== debug: stage peek ====
 * Copies one intermediate of the LAST orn_attn_layer_decode call back to the
 * host, so a failing layer can be attributed to a single kernel instead of the
 * whole chain.  The expected values come from the CPU replay
 * (tmp/g2_host_replay.c), which reproduces the G0 dump bit-exactly.
 *
 * stage 1 h (norm output; meaningless when pre_normalized == 1)
 *       2 qg (8192, head-interleaved)      3 q (post q-norm, post RoPE)
 *       4 kb (post k-norm, post RoPE)      5 vb (raw v projection)
 *       6 z (the gate)                     7 att after PV, before the gate
 *       8 att after the gate               9 sc (softmax rows, [h*nt + t])
 * Returns the element count copied, or -1 for a bad stage / cap.
 */
extern "C" int orn_attn_ws_peek(struct orn_attn_ws *ws, int stage, float *dst, int cap)
{
    if (!ws || !dst || cap <= 0) return -1;
    const int nhd = ws->n_head * ws->head_dim;
    const int nkd = ws->n_head_kv * ws->head_dim;
    const float *src = 0;
    int n = 0;
    switch (stage) {
        case 1: src = ws->h;       n = ws->n_embd; break;
        case 2: src = ws->qg;      n = 2 * nhd;    break;
        case 3: src = ws->q;       n = nhd;        break;
        case 4: src = ws->kb;      n = nkd;        break;
        case 5: src = ws->vb;      n = nkd;        break;
        case 6: src = ws->z;       n = nhd;        break;
        case 7: src = ws->att_pre; n = nhd;        break;
        case 8: src = ws->att;     n = nhd;        break;
        case 9: src = ws->sc;      n = ws->n_head * ws->n_ctx; break;
        default: return -1;
    }
    if (!src || n <= 0 || n > cap) return -1;
    if (cudaMemcpy(dst, src, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;
    return n;
}

extern "C" int orn_attn_ws_set_debug(struct orn_attn_ws *ws, int on)
{
    if (!ws) return -1;
    ws->dbg = on ? 1 : 0;
    return 0;
}
/* ============================================================ layer decode == */

/* Diagnostic helper.  The first G2 window reported a bare "-1 at pos 0" for all
 * ten layers, which hid ten candidate causes behind one value; every exit now
 * has its own code and prints one ATTN_ERR line.  Step names are stable, so a
 * later failure can be grepped and named without another guess.
 *
 *   0    ok
 *  -11  null pointer argument
 *  -12  invalid geometry (n_embd / n_head / n_head_kv / head_dim / n_rot)
 *  -13  workspace was built for a different geometry
 *  -14  pos outside the workspace n_ctx
 *  -15  pos outside the KV cache capacity
 *  -16  RoPE inv_freq table not uploaded for this n_rot
 *  -17  GEMV could not be dispatched (unsupported type or width)
 *  -18  pos / rope-table copy to the device failed
 *  -19  KV append rejected the slot
 *  -20  KV base pointer lookup failed
 *  -21  PV launch failed
 *  -22  softmax launch failed
 */
static int attn_fail(int code, const char *step, const char *detail)
{
    fprintf(stderr, "ATTN_ERR|code=%d|step=%s|detail=%s\n", code, step,
            detail ? detail : "");
    fflush(stderr);
    return code;
}

/* ============================== G13: IMRoPE position rows, no host upload ====
 * The four IMRoPE position rows are four COPIES of `pos`, so they never needed a
 * host->device copy at all.  A one-thread kernel writes them on the stream, and
 * `pos` travels as a KERNEL ARGUMENT -- the driver copies arguments into the
 * launch packet, so there is no host buffer that a later token could overwrite
 * while the copy is still in flight (the write-after-copy race that an
 * async-from-pinned upload would have introduced) and nothing to synchronise.
 * The bytes landing in ws->pos4 before orn_imrope_table runs are identical, so
 * the attention result is bit-identical.
 * ORNITH_ATTN_POS_BLOCKING=1 restores the old blocking upload. */
__global__ void attn_pos4_set_kernel(int32_t *__restrict__ d, int32_t p)
{
    if (threadIdx.x == 0) { d[0] = p; d[1] = p; d[2] = p; d[3] = p; }
}
/* ===================== G59: the split seam =================================
 * History: G57/G58 measured the per-token path at ~0.5 GB read per token per
 * card, 11.786 ms, i.e. ~44 GB/s effective -- the bound is 960 small GEMV
 * launches per token, not HBM.  The fix is to project M rows at once with the
 * Q4_K/Q6_K tile GEMM, which needs a call site that does not exist yet: this
 * whole TU was one entry point that ran rmsnorm -> QKV -> rope -> KV -> attn
 * -> gate -> Wo with no seam in it.
 *
 * G59 cuts exactly two seams and NOTHING else.  Three entry points:
 *
 *   orn_attn_proj_qkv()  B1 norm + B2..B5 wq/wk/wv GEMV + q norm + k norm
 *                        + the head-interleaved split_qgate       <- BATCHABLE
 *   orn_attn_core()      B8 iMRoPE + kv append + B9 scores/softmax/PV
 *                        + B10 sigmoid gate                       <- PER TOKEN
 *   orn_attn_proj_wo()   B11 wo GEMV                                <- BATCHABLE
 *
 * The gate sits at the END of core, not at the start of proj_wo, so that
 * proj_wo is a pure GEMV of one M-row matrix: [M][nhd] -> [M][n_embd].
 *
 * ORNITH_ATTN_SPLIT=0 (DEFAULT) runs the original monolithic body in
 * orn_attn_layer_decode(), byte for byte.  =1 runs the three-way composition.
 * Both must produce identical KV bytes; that is what makes this refactor
 * checkable before a single batched kernel is wired in (Stage C).
 *
 * Every arithmetic statement below is a COPY of the statement at the same
 * step of the monolithic body: same kernel, same buffer, same order, same fp32
 * accumulation.  Only the call boundary moved.  Nothing in the G42/G43/G44
 * PV/scores/softmax context tiling is touched -- those bodies were left where
 * they were and are simply now reached through orn_attn_core().
 * ========================================================================= */
extern "C" int orn_attn_proj_qkv(const orn_attn_w *w, const float *x,
                                 int pre_normalized, float *hn, float *qg,
                                 float *q, float *z, float *kb, float *vb,
                                 int n_embd, int n_head, int n_head_kv,
                                 int head_dim, float eps)
{
    char d[224];
    const int nhd = n_head * head_dim;
    const int nkd = n_head_kv * head_dim;

    if (!w || !x || !hn || !qg || !q || !z || !kb || !vb)
        return attn_fail(-11, "null_arg_qkv", "");

    /* ---- B1: attn_norm (same rule as the monolithic body: pre_normalized
     * means the caller already holds the norm row, so it is used in place) -- */
    const float *hin = x;
    if (!pre_normalized) {
        orn_ap_begin(AP_FN_NORM);
        orn_rmsnorm(x, w->attn_norm, hn, 1, n_embd, eps);
        orn_ap_end(AP_FN_NORM);
        hin = hn;
    }

    /* ---- B2/B3: QG projection + head-interleaved split -------------------- */
    orn_ap_begin(AP_FN_QKV);
    if (matvec_any(w->wq, w->type_q, hin, qg, 2 * nhd, n_embd, 8, "attn_q") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_q, 2 * nhd, n_embd);
        return attn_fail(-17, "matvec_attn_q", d);
    }
    orn_attn_split_qgate(qg, q, z, n_head, head_dim);

    /* ---- B4: per-head q norm, before RoPE --------------------------------- */
    orn_rmsnorm(q, w->q_norm, q, n_head, head_dim, eps);

    /* ---- B5..B7: K/V projections + per-head k norm ------------------------ */
    const int rpw_kv = (nkd >= 256) ? 2 : 1;
    if (matvec_any(w->wk, w->type_k, hin, kb, nkd, n_embd, rpw_kv, "attn_k") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_k, nkd, n_embd);
        return attn_fail(-17, "matvec_attn_k", d);
    }
    if (matvec_any(w->wv, w->type_v, hin, vb, nkd, n_embd, rpw_kv, "attn_v") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_v, nkd, n_embd);
        return attn_fail(-17, "matvec_attn_v", d);
    }
    orn_rmsnorm(kb, w->k_norm, kb, n_head_kv, head_dim, eps);
    orn_ap_end(AP_FN_QKV);

    return 0;
}

extern "C" int orn_attn_core(void *kvp, int layer, int pos,
                             struct orn_attn_ws *ws, int n_head, int n_head_kv,
                             int head_dim, int n_rot)
{
    char d[224];
    const int nhd = n_head * head_dim;
    const int nkd = n_head_kv * head_dim;
    const int grp = n_head / n_head_kv;
    const int ktype = orn_kv_type(kvp);
    const int nt = pos + 1;

    if (!kvp || !ws)
        return attn_fail(-11, "null_arg_core", "");

    /* ---- B8: IMRoPE on q and k (text-only: 4 position rows all = pos) ------ */
    orn_ap_begin(AP_FN_ROPE);
    {
        static int attn_pos_blocking = -1;
        if (attn_pos_blocking < 0) {
            const char *e = getenv("ORNITH_ATTN_POS_BLOCKING");
            attn_pos_blocking = (e && e[0] == '1') ? 1 : 0;
        }
        if (attn_pos_blocking) {
            const int32_t pos4[4] = { (int32_t)pos, (int32_t)pos,
                                      (int32_t)pos, (int32_t)pos };
            if (cudaMemcpy(ws->pos4, pos4, sizeof(pos4), cudaMemcpyHostToDevice) != cudaSuccess) {
                snprintf(d, sizeof(d), "pos=%d cudaMemcpy: %s", pos,
                         cudaGetErrorString(cudaGetLastError()));
                return attn_fail(-18, "pos4_upload", d);
            }
        } else {
            attn_pos4_set_kernel<<<1, 32>>>(ws->pos4, (int32_t)pos);
            const cudaError_t e4 = cudaGetLastError();
            if (e4 != cudaSuccess) {
                snprintf(d, sizeof(d), "pos=%d pos4_set: %s", pos,
                         cudaGetErrorString(e4));
                return attn_fail(-18, "pos4_set", d);
            }
        }
        orn_imrope_table(ws->cs, ws->pos4, ws->inv_freq, 1, n_rot);
        orn_imrope_apply(ws->q, ws->cs, 1, n_head, head_dim, n_rot);
        orn_imrope_apply(ws->kb, ws->cs, 1, n_head_kv, head_dim, n_rot);
    }
    orn_ap_end(AP_FN_ROPE);

    /* ---- KV write at slot pos, then attend over 0..pos -------------------- */
    orn_ap_begin(AP_FN_KVW);
    if (orn_kv_append(kvp, layer, pos, ws->kb, ws->vb) != 0) {
        snprintf(d, sizeof(d), "layer=%d pos=%d kv_n_ctx=%d kv=%p", layer, pos,
                 orn_kv_n_ctx(kvp), kvp);
        return attn_fail(-19, "kv_append", d);
    }

    const void *K = orn_kv_kptr(kvp, layer);
    const void *V = orn_kv_vptr(kvp, layer);
    if (!K || !V) {
        snprintf(d, sizeof(d), "layer=%d K=%p V=%p", layer, K, V);
        return attn_fail(-20, "kv_ptr", d);
    }
    const int stride = nkd;
    orn_ap_end(AP_FN_KVW);

    /* ---- B9: GQA scores / softmax / PV, scale = 1/sqrt(head_dim) ---------- */
    const float scale = 1.0f / sqrtf((float)head_dim);
    const dim3 sgrid(n_head, (nt + ATTN_WARPS - 1) / ATTN_WARPS);
    orn_ap_begin(AP_FN_SC);
    {
        static int sc_mode = -1;
        if (sc_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_SC");
            sc_mode = e ? atoi(e) : 2;
            if (sc_mode < 0 || sc_mode > 2) sc_mode = 2;
        }
        const int sc_grp = (grp >= 1 && grp <= 8) ? grp : 0;
        const int sc_ok  = (sc_grp > 0) && (head_dim % 32) == 0 &&
                           head_dim <= 32 * ATTN_SC_KMAX;
        int sc_use = 0;
        if (sc_mode == 1)      sc_use = sc_ok;
        else if (sc_mode == 2) sc_use = (sc_ok && nt >= ATTN_SC_MIN);
        if (!sc_use) {
            attn_scores_kernel<<<sgrid, ATTN_THREADS>>>(ws->q, K, ktype, stride,
                                                       ws->sc, nt, grp, head_dim,
                                                       scale);
        } else {
            const dim3 ggrid((nt + ATTN_WARPS - 1) / ATTN_WARPS, n_head_kv);
            switch (sc_grp) {
                case 8: attn_scores_grp_kernel<8><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                case 4: attn_scores_grp_kernel<4><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                case 2: attn_scores_grp_kernel<2><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                default: attn_scores_grp_kernel<1><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
            }
        }
    }
    orn_ap_end(AP_FN_SC);
    orn_ap_begin(AP_FN_SM);
    {
        static int sm_mode = -1, sm_tile = -1;
        if (sm_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_SM");
            sm_mode = e ? atoi(e) : 2;
            if (sm_mode < 0 || sm_mode > 2) sm_mode = 2;
        }
        if (sm_tile < 0) {
            const char *e = getenv("ORNITH_ATTN_SM_TILE");
            sm_tile = e ? atoi(e) : ATTN_SM_TILE;
            if (sm_tile < 1) sm_tile = ATTN_SM_TILE;
        }
        int chunk = 0;
        const int nsm = attn_sm_chunks(nt, sm_tile, &chunk);
        int sm_use = 0;
        if (sm_mode == 1)      sm_use = (nsm >= 2);
        else if (sm_mode == 2) sm_use = (nsm >= 2 && nt >= ATTN_SM_MIN);
        if (!sm_use) {
            attn_softmax_kernel<<<n_head, ATTN_THREADS>>>(ws->sc, nt);
        } else {
            const dim3 sg(n_head, nsm);
            attn_sm_max_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_pm, nt, nsm,
                                                     chunk);
            attn_sm_expsum_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_pm,
                                                        ws->sm_ps, nt, nsm,
                                                        chunk);
            attn_sm_scale_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_ps, nt, nsm,
                                                       chunk);
        }
        const cudaError_t esm = cudaGetLastError();
        if (esm != cudaSuccess) {
            snprintf(d, sizeof(d), "softmax nt=%d n_chunks=%d chunk=%d: %s", nt,
                     nsm, chunk, cudaGetErrorString(esm));
            return attn_fail(-22, "attn_softmax_launch", d);
        }
    }
    orn_ap_end(AP_FN_SM);
    orn_ap_begin(AP_FN_PV);
    {
        static int pv_mode = -1;
        if (pv_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_PV");
            pv_mode = e ? atoi(e) : 2;
            if (pv_mode < 0 || pv_mode > 2) pv_mode = 2;
        }
        int chunk = 0;
        const int n_chunks = attn_pv_chunks(nt, &chunk);
        const int nhb = (pv_mode == 2 && grp <= 8) ? grp : 1;
        if (pv_mode == 0 || n_chunks <= 1 || nhb > n_head) {
            attn_pv_kernel<<<n_head, head_dim>>>(V, ktype, stride, ws->sc,
                                                 ws->att, nt, grp, head_dim);
        } else {
            const dim3 pg(n_chunks, n_head / nhb);
            switch (nhb) {
                case 8: attn_pv_tile_kernel<8><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                case 4: attn_pv_tile_kernel<4><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                case 2: attn_pv_tile_kernel<2><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                default: attn_pv_tile_kernel<1><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
            }
            attn_pv_reduce_kernel<<<n_head, head_dim>>>(ws->pvpart, ws->att,
                                                       n_chunks, n_head / nhb,
                                                       nhb, head_dim);
        }
        const cudaError_t epv = cudaGetLastError();
        if (epv != cudaSuccess) {
            snprintf(d, sizeof(d), "pv nt=%d n_chunks=%d nhb=%d: %s", nt,
                     n_chunks, nhb, cudaGetErrorString(epv));
            return attn_fail(-21, "attn_pv_launch", d);
        }
    }
    orn_ap_end(AP_FN_PV);

    if (ws->dbg)
        cudaMemcpyAsync(ws->att_pre, ws->att, sizeof(float) * (size_t)nhd,
                        cudaMemcpyDeviceToDevice);

    /* ---- B10: sigmoid gate, elementwise ---------------------------------- */
    orn_ap_begin(AP_FN_GATE);
    gate_mul_kernel<<<(nhd + 255) / 256, 256>>>(ws->att, ws->z, nhd);
    orn_ap_end(AP_FN_GATE);

    return 0;
}

/* G75: the row swap the batched dense driver needs.  It moves no arithmetic:
 * it makes ws->q / ws->z / ws->kb / ws->vb / ws->att name a row of an M x K
 * matrix instead of the single row orn_attn_ws_new() allocated.  Nulls are
 * 'leave alone' on the way in and 'do not report' on the way out. */
extern "C" int orn_attn_ws_swap_rows(struct orn_attn_ws *ws, float *q,
                                     float *z, float *kb, float *vb,
                                     float *att, float **oq, float **oz,
                                     float **okb, float **ovb, float **oat)
{
    if (!ws) return -1;
    if (oq)  *oq  = ws->q;
    if (oz)  *oz  = ws->z;
    if (okb) *okb = ws->kb;
    if (ovb) *ovb = ws->vb;
    if (oat) *oat = ws->att;
    if (q)   ws->q   = q;
    if (z)   ws->z   = z;
    if (kb)  ws->kb  = kb;
    if (vb)  ws->vb  = vb;
    if (att) ws->att = att;
    return 0;
}

extern "C" int orn_attn_proj_wo(const orn_attn_w *w, const float *att,
                                float *attn_out, int n_embd, int n_head,
                                int head_dim)
{
    char d[224];
    const int nhd = n_head * head_dim;

    if (!w || !att || !attn_out)
        return attn_fail(-11, "null_arg_wo", "");

    /* ---- B11: attn_output GEMV, 4096 -> 2048 ----------------------------- */
    orn_ap_begin(AP_FN_WO);
    if (matvec_any(w->wo, w->type_o, att, attn_out, n_embd, nhd, 8, "attn_output") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_o, n_embd, nhd);
        return attn_fail(-17, "matvec_attn_output", d);
    }
    orn_ap_end(AP_FN_WO);

    return 0;
}

extern "C" int orn_attn_layer_decode(const orn_attn_w *w,
                                     const float *x, int pre_normalized,
                                     float *attn_out, void *kvp, int layer,
                                     int pos, struct orn_attn_ws *ws,
                                     int n_embd, int n_head, int n_head_kv,
                                     int head_dim, int n_rot,
                                     const float *inv_freq, float eps)
{
    char d[224];

    if (!w || !x || !attn_out || !kvp || !ws || !inv_freq) {
        snprintf(d, sizeof(d), "w=%p x=%p out=%p kv=%p ws=%p inv_freq=%p",
                 (const void *)w, (const void *)x, (void *)attn_out, kvp,
                 (void *)ws, (const void *)inv_freq);
        return attn_fail(-11, "null_arg", d);
    }
    if (n_embd <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 ||
        head_dim > 1024 || (n_head % n_head_kv) != 0 ||
        n_rot <= 0 || (n_rot & 1) || n_rot > head_dim) {
        snprintf(d, sizeof(d), "n_embd=%d n_head=%d n_head_kv=%d head_dim=%d n_rot=%d",
                 n_embd, n_head, n_head_kv, head_dim, n_rot);
        return attn_fail(-12, "geometry", d);
    }
    if (ws->n_head != n_head || ws->n_head_kv != n_head_kv ||
        ws->head_dim != head_dim || ws->n_embd != n_embd) {
        snprintf(d, sizeof(d),
                 "ws(n_head=%d n_head_kv=%d head_dim=%d n_embd=%d) call(n_head=%d"
                 " n_head_kv=%d head_dim=%d n_embd=%d)",
                 ws->n_head, ws->n_head_kv, ws->head_dim, ws->n_embd,
                 n_head, n_head_kv, head_dim, n_embd);
        return attn_fail(-13, "ws_geometry", d);
    }
    if (pos < 0 || pos >= ws->n_ctx) {
        snprintf(d, sizeof(d), "pos=%d ws->n_ctx=%d", pos, ws->n_ctx);
        return attn_fail(-14, "pos_vs_ws", d);
    }
    if (pos >= orn_kv_n_ctx(kvp)) {
        snprintf(d, sizeof(d), "pos=%d kv_n_ctx=%d (kv=%p)", pos,
                 orn_kv_n_ctx(kvp), kvp);
        return attn_fail(-15, "pos_vs_kv", d);
    }
    /* the RoPE frequency table must have been uploaded, otherwise the rotate
     * would run on uninitialised device memory */
    if (!ws->invf_ready || ws->n_rot != n_rot) {
        snprintf(d, sizeof(d), "invf_ready=%d ws->n_rot=%d n_rot=%d",
                 ws->invf_ready, ws->n_rot, n_rot);
        return attn_fail(-16, "inv_freq", d);
    }

    const int nhd = n_head * head_dim;
    const int nkd = n_head_kv * head_dim;
    const int grp = n_head / n_head_kv;
    const int ktype = orn_kv_type(kvp);
    const int nt = pos + 1;

    /* ---- G59 seam selection ----------------------------------------------
     * 0 (default) = the original monolithic body, unchanged, right below.
     * 1           = the same nine steps as three composed calls.  Read once,
     *               so the hot path costs one load and one compare. */
    static int g59_split = -1;
    if (g59_split < 0) {
        const char *e = getenv("ORNITH_ATTN_SPLIT");
        g59_split = (e && e[0] == '1') ? 1 : 0;
        /* one line of evidence that the seam is actually taken: without it an
         * "identical" A/B cannot be told apart from a switch that never fired */
        fprintf(stderr, "G59_SPLIT|tu=attn|mode=%d\n", g59_split);
        fflush(stderr);
    }
    if (g59_split) {
        int rc = orn_attn_proj_qkv(w, x, pre_normalized, ws->h, ws->qg, ws->q,
                                   ws->z, ws->kb, ws->vb, n_embd, n_head,
                                   n_head_kv, head_dim, eps);
        if (rc) return rc;
        rc = orn_attn_core(kvp, layer, pos, ws, n_head, n_head_kv, head_dim,
                           n_rot);
        if (rc) return rc;
        rc = orn_attn_proj_wo(w, ws->att, attn_out, n_embd, n_head, head_dim);
        if (rc) return rc;
        return 0;
    }

    /* ---- B1: attn_norm ----------------------------------------------------
     * pre_normalized == 1 means the caller already holds the norm output (the
     * dumped L%02d_norm row), so it is used in place -- no copy.  NOTE: x must
     * be DEVICE memory either way; the first G2 window lost a whole run to a
     * cudaMemcpyDeviceToDevice out of a host buffer right here. */
    const float *hin = x;
    if (!pre_normalized) {
        /* x == ws->h is legal: rmsnorm computes the scale from the whole row
         * before the first store, and a warp owns its row throughout. */
        orn_ap_begin(AP_FN_NORM);
        orn_rmsnorm(x, w->attn_norm, ws->h, 1, n_embd, eps);
        orn_ap_end(AP_FN_NORM);
        hin = ws->h;
    }

    /* ---- B2/B3: QG projection + head-interleaved split -------------------- */
    orn_ap_begin(AP_FN_QKV);
    if (matvec_any(w->wq, w->type_q, hin, ws->qg, 2 * nhd, n_embd, 8, "attn_q") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_q, 2 * nhd, n_embd);
        return attn_fail(-17, "matvec_attn_q", d);
    }
    orn_attn_split_qgate(ws->qg, ws->q, ws->z, n_head, head_dim);

    /* ---- B4: per-head q norm, before RoPE --------------------------------- */
    orn_rmsnorm(ws->q, w->q_norm, ws->q, n_head, head_dim, eps);

    /* ---- B5..B7: K/V projections + per-head k norm ------------------------ */
    const int rpw_kv = (nkd >= 256) ? 2 : 1;
    if (matvec_any(w->wk, w->type_k, hin, ws->kb, nkd, n_embd, rpw_kv, "attn_k") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_k, nkd, n_embd);
        return attn_fail(-17, "matvec_attn_k", d);
    }
    if (matvec_any(w->wv, w->type_v, hin, ws->vb, nkd, n_embd, rpw_kv, "attn_v") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_v, nkd, n_embd);
        return attn_fail(-17, "matvec_attn_v", d);
    }
    orn_rmsnorm(ws->kb, w->k_norm, ws->kb, n_head_kv, head_dim, eps);
    orn_ap_end(AP_FN_QKV);

    /* ---- B8: IMRoPE on q and k (text-only: 4 position rows all = pos) ------ */
    orn_ap_begin(AP_FN_ROPE);
    {
        /* G13: no per-token host copy.  `pos4` was always {pos,pos,pos,pos}; a
         * blocking 16-byte cudaMemcpy here DRAINED card 0's whole queue once per
         * layer per token (that was the ~10 ms starv inside the attn segment,
         * the third time this exact mechanism moved house: reduce -> moe_route
         * -> attn).  A one-thread kernel writes the same four ints on the
         * stream, with `pos` passed as a kernel argument. */
        static int attn_pos_blocking = -1;
        if (attn_pos_blocking < 0) {
            const char *e = getenv("ORNITH_ATTN_POS_BLOCKING");
            attn_pos_blocking = (e && e[0] == '1') ? 1 : 0;
        }
        if (attn_pos_blocking) {
            const int32_t pos4[4] = { (int32_t)pos, (int32_t)pos,
                                      (int32_t)pos, (int32_t)pos };
            if (cudaMemcpy(ws->pos4, pos4, sizeof(pos4), cudaMemcpyHostToDevice) != cudaSuccess) {
                snprintf(d, sizeof(d), "pos=%d cudaMemcpy: %s", pos,
                         cudaGetErrorString(cudaGetLastError()));
                return attn_fail(-18, "pos4_upload", d);
            }
        } else {
            attn_pos4_set_kernel<<<1, 32>>>(ws->pos4, (int32_t)pos);
            const cudaError_t e4 = cudaGetLastError();
            if (e4 != cudaSuccess) {
                snprintf(d, sizeof(d), "pos=%d pos4_set: %s", pos,
                         cudaGetErrorString(e4));
                return attn_fail(-18, "pos4_set", d);
            }
        }
        orn_imrope_table(ws->cs, ws->pos4, ws->inv_freq, 1, n_rot);
        orn_imrope_apply(ws->q, ws->cs, 1, n_head, head_dim, n_rot);
        orn_imrope_apply(ws->kb, ws->cs, 1, n_head_kv, head_dim, n_rot);
    }
    orn_ap_end(AP_FN_ROPE);

    /* ---- KV write at slot pos, then attend over 0..pos -------------------- */
    orn_ap_begin(AP_FN_KVW);
    if (orn_kv_append(kvp, layer, pos, ws->kb, ws->vb) != 0) {
        snprintf(d, sizeof(d), "layer=%d pos=%d kv_n_ctx=%d kv=%p", layer, pos,
                 orn_kv_n_ctx(kvp), kvp);
        return attn_fail(-19, "kv_append", d);
    }

    const void *K = orn_kv_kptr(kvp, layer);
    const void *V = orn_kv_vptr(kvp, layer);
    if (!K || !V) {
        snprintf(d, sizeof(d), "layer=%d K=%p V=%p", layer, K, V);
        return attn_fail(-20, "kv_ptr", d);
    }
    const int stride = nkd;
    orn_ap_end(AP_FN_KVW);

    /* ---- B9: GQA scores / softmax / PV, scale = 1/sqrt(head_dim) ---------- */
    const float scale = 1.0f / sqrtf((float)head_dim);
    const dim3 sgrid(n_head, (nt + ATTN_WARPS - 1) / ATTN_WARPS);
    orn_ap_begin(AP_FN_SC);
    {
        /* G43: see the comment before attn_scores_grp_kernel.  Static so the
         * env read happens once.  ORNITH_ATTN_SC: 0 = old launch (A/B control),
         * 1 = force the group kernel, 2 = auto (default: group kernel from
         * ATTN_SC_MIN tokens on).  Both paths are bit-identical by construction,
         * so the default only ever chooses speed. */
        static int sc_mode = -1;
        if (sc_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_SC");
            sc_mode = e ? atoi(e) : 2;
            if (sc_mode < 0 || sc_mode > 2) sc_mode = 2;
        }
        const int sc_grp = (grp >= 1 && grp <= 8) ? grp : 0;
        const int sc_ok  = (sc_grp > 0) && (head_dim % 32) == 0 &&
                           head_dim <= 32 * ATTN_SC_KMAX;
        int sc_use = 0;
        if (sc_mode == 1)      sc_use = sc_ok;
        else if (sc_mode == 2) sc_use = (sc_ok && nt >= ATTN_SC_MIN);
        if (!sc_use) {
            attn_scores_kernel<<<sgrid, ATTN_THREADS>>>(ws->q, K, ktype, stride,
                                                       ws->sc, nt, grp, head_dim,
                                                       scale);
        } else {
            const dim3 ggrid((nt + ATTN_WARPS - 1) / ATTN_WARPS, n_head_kv);
            switch (sc_grp) {
                case 8: attn_scores_grp_kernel<8><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                case 4: attn_scores_grp_kernel<4><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                case 2: attn_scores_grp_kernel<2><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
                default: attn_scores_grp_kernel<1><<<ggrid, ATTN_THREADS>>>(
                            ws->q, K, ktype, stride, ws->sc, nt, grp, head_dim,
                            scale); break;
            }
        }
    }
    orn_ap_end(AP_FN_SC);
    orn_ap_begin(AP_FN_SM);
    {
        /* G44: see the comment before attn_sm_max_kernel.  Static so the env
         * read happens once.  ORNITH_ATTN_SM: 0 = the original single-block
         * kernel (A/B control), 1 = split whenever n_chunks >= 2, 2 = auto
         * (default: split from ATTN_SM_MIN tokens on).  Whenever the row is not
         * split (fewer than 2 chunks) the old kernel runs unchanged, so
         * short-context decode stays bit-identical by construction. */
        static int sm_mode = -1, sm_tile = -1;
        if (sm_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_SM");
            sm_mode = e ? atoi(e) : 2;
            if (sm_mode < 0 || sm_mode > 2) sm_mode = 2;
        }
        if (sm_tile < 0) {
            const char *e = getenv("ORNITH_ATTN_SM_TILE");
            sm_tile = e ? atoi(e) : ATTN_SM_TILE;
            if (sm_tile < 1) sm_tile = ATTN_SM_TILE;
        }
        int chunk = 0;
        const int nsm = attn_sm_chunks(nt, sm_tile, &chunk);
        int sm_use = 0;
        if (sm_mode == 1)      sm_use = (nsm >= 2);
        else if (sm_mode == 2) sm_use = (nsm >= 2 && nt >= ATTN_SM_MIN);
        if (!sm_use) {
            attn_softmax_kernel<<<n_head, ATTN_THREADS>>>(ws->sc, nt);
        } else {
            const dim3 sg(n_head, nsm);
            attn_sm_max_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_pm, nt, nsm,
                                                     chunk);
            attn_sm_expsum_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_pm,
                                                        ws->sm_ps, nt, nsm,
                                                        chunk);
            attn_sm_scale_kernel<<<sg, ATTN_THREADS>>>(ws->sc, ws->sm_ps, nt, nsm,
                                                       chunk);
        }
        const cudaError_t esm = cudaGetLastError();
        if (esm != cudaSuccess) {
            snprintf(d, sizeof(d), "softmax nt=%d n_chunks=%d chunk=%d: %s", nt,
                     nsm, chunk, cudaGetErrorString(esm));
            return attn_fail(-22, "attn_softmax_launch", d);
        }
    }
    orn_ap_end(AP_FN_SM);
    orn_ap_begin(AP_FN_PV);
    {
        /* G42: see the kernel comment.  Static so the env read happens once and
         * the hot path is a load + compare.  Default 2 = kv head group per
         * block (V de-duplicated); 0 restores the pre-G42 single block per
         * head with no extra allocation use, which is also what nt below the
         * chunk threshold gets regardless of the knob. */
        static int pv_mode = -1;
        if (pv_mode < 0) {
            const char *e = getenv("ORNITH_ATTN_PV");
            pv_mode = e ? atoi(e) : 2;
            if (pv_mode < 0 || pv_mode > 2) pv_mode = 2;
        }
        int chunk = 0;
        const int n_chunks = attn_pv_chunks(nt, &chunk);
        const int nhb = (pv_mode == 2 && grp <= 8) ? grp : 1;
        if (pv_mode == 0 || n_chunks <= 1 || nhb > n_head) {
            attn_pv_kernel<<<n_head, head_dim>>>(V, ktype, stride, ws->sc,
                                                 ws->att, nt, grp, head_dim);
        } else {
            const dim3 pg(n_chunks, n_head / nhb);
            switch (nhb) {
                case 8: attn_pv_tile_kernel<8><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                case 4: attn_pv_tile_kernel<4><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                case 2: attn_pv_tile_kernel<2><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
                default: attn_pv_tile_kernel<1><<<pg, head_dim>>>(
                            V, ktype, stride, ws->sc, ws->pvpart, 0, chunk, nt,
                            grp, head_dim); break;
            }
            attn_pv_reduce_kernel<<<n_head, head_dim>>>(ws->pvpart, ws->att,
                                                       n_chunks, n_head / nhb,
                                                       nhb, head_dim);
        }
        const cudaError_t epv = cudaGetLastError();
        if (epv != cudaSuccess) {
            snprintf(d, sizeof(d), "pv nt=%d n_chunks=%d nhb=%d: %s", nt,
                     n_chunks, nhb, cudaGetErrorString(epv));
            return attn_fail(-21, "attn_pv_launch", d);
        }
    }
    orn_ap_end(AP_FN_PV);

    /* debug snapshot: att AFTER the PV sum and BEFORE the gate, so a mismatch
     * can be attributed to the attention core or to the gate/wo half */
    if (ws->dbg)
        cudaMemcpyAsync(ws->att_pre, ws->att, sizeof(float) * (size_t)nhd,
                        cudaMemcpyDeviceToDevice);

    /* ---- B10: sigmoid gate, elementwise ---------------------------------- */
    orn_ap_begin(AP_FN_GATE);
    gate_mul_kernel<<<(nhd + 255) / 256, 256>>>(ws->att, ws->z, nhd);
    orn_ap_end(AP_FN_GATE);

    /* ---- B11: attn_output GEMV, 4096 -> 2048 ----------------------------- */
    orn_ap_begin(AP_FN_WO);
    if (matvec_any(w->wo, w->type_o, ws->att, attn_out, n_embd, nhd, 8, "attn_output") != 0) {
        snprintf(d, sizeof(d), "type=%d nrows=%d ncols=%d", w->type_o, n_embd, nhd);
        return attn_fail(-17, "matvec_attn_output", d);
    }
    orn_ap_end(AP_FN_WO);

    return 0;
}

