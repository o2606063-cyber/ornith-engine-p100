/* deltanet_chunk.cu -- G104: chunked delta-net, block-to-block state passing
 * and the output projection, FP32 only, CS = 32.
 *
 * This file is NEW.  It does not touch deltanet.cu: md5 of deltanet.cu is
 * unchanged before and after this ticket (see tmp/g104/), and with
 * ORNITH_DN_CHUNK unset (== 0, the default) nothing in here is reachable from
 * orn_dn_core()/orn_deltanet_token(), so the existing per-token path is byte
 * and SASS identical.
 *
 * ---------------------------------------------------------------------------
 * 1. THE ALGEBRA (derived from _refsrc/llamasrc/src/models/delta-net-base.cpp)
 * ---------------------------------------------------------------------------
 * Reference: build_delta_net_chunking(), the `for (chunk)` loop at :235-274.
 * Notation: one chunk covers tokens t = 0 .. T-1 (T <= CS).  For one head,
 *
 *   gc[t]   = gcum[t] = sum_{u<=t} g_u       log-domain INCLUSIVE prefix sum
 *                                            (delta-net-base.cpp:87-90)
 *   g_last  = gc[T-1]                        (extracted at :201-209)
 *   e0      = exp(g_last)                    (:212, :269-271)
 *   e1[t]   = exp(g_last - gc[t])            (:216-223, the `kg` decay)
 *   Qge[t][s] = q[s][t] * exp(gc[t])         (:174,:187-188  `q_g_exp`)
 *   S       [s][sv]                          s = k/q axis (row), sv = v axis
 *
 * The five quantities the loop needs, in reference operation order:
 *
 *   A) intra-chunk key/query Gram, decayed, causal   (:143-147)
 *        Kq[u][t] = (K_u . q_t) * exp(gc[t]-gc[u])      for u <= t, else 0
 *      ("tri LOWER_DIAG": delta-net-base.cpp:147 + tri.cu:56-57.)
 *      Written with the interface's already-gated Qge:
 *        sum_s K[u][s]*Qge[t][s] = (K_u . q_t) * exp(gc[t])
 *        Kq[u][t] = ( sum_s K[u][s]*Qge[t][s] ) * exp(-gc[u]).
 *
 *   B) state correction of v                        (:243-248)
 *        vn[t][sv] = Vraw[t][sv] - sum_s Kcd[t][s] * S[s][sv]
 *      Kcd[t][s] = k_cumdecay[s][t] (:183-184); `Vraw` is the solve_tri path's
 *      v_new = (b*v) (I+A_s)^{-1} (:171).  If the caller has already applied
 *      B, pass kcd = NULL and Vraw = vn.
 *
 *   C) output                                       (:251-260)
 *        out[t][sv] = sum_s S[s][sv] * Qge[t][s]            (attn_inter, :255)
 *                   + sum_{u<=t} vn[u][sv] * Kq[u][t]        (v_attn,     :251)
 *      Two independent sums, added once at the end -- :259 does exactly one
 *      ggml_add of attn_inter and v_attn, so the split matters for rounding.
 *      *** YES, the (Q K^T decayed) @ V term is required. ***  It is not
 *      optional and it is not in G98's one-line summary.
 *
 *   D) state passing                                (:266-273)
 *        S'[s][sv] = S[s][sv] * e0 + sum_t (K[t][s]*e1[t]) * vn[t][sv]
 *      The product K[t][s]*e1[t] is materialised (kg, :221-223) BEFORE the
 *      multiplication by vn, exactly like the reference.
 *
 * Reduction orders, all ascending and all fp32:
 *   Kq u-t dot: s = 0..D-1 ascending.        vn correction: s ascending.
 *   out term 1: s = 0..D-1 ascending.        out term 2: u = 0..T-1 ascending.
 *   state sum:  t = 0..T-1 ascending.
 * The chunk recurrence itself is sequential over chunks (S in = chunk start,
 * S out = chunk end), which is the whole point of the ticket.
 *
 * T = 1 check: gc[0] = g_last, so e1[0] = 1, Kq[0][0] = k.q,
 *   vn = Vraw - (k*exp(g)) S  =  beta*(v - exp(g) S^T k)   [Vraw = beta*v,
 *   and k_cd = beta*k*exp(g) when CS = 1 because (I+A_s)^{-1} = I],
 *   out = exp(g) (S^T q) + vn (k.q)  ==  sum_i S'[i][j] q[i]  after the update,
 *   S'  = exp(g) S + k vn^T          ==  the AR step of deltanet.cu:375-397.
 * Same maths, not the same rounding: Qge arrives pre-rounded and the AR kernel
 * folds the two output terms into one ascending chain over i.  tmp/g104/unit.py
 * measures the gap.
 *
 * ---------------------------------------------------------------------------
 * 2. MAPPING
 * ---------------------------------------------------------------------------
 * State is [H][D][D] with H = H_v = 32 value heads (H_k = 16 is only the
 * k/q grouping; k and q reach this kernel already expanded to the 32 v heads
 * by the hk = h/2 interleave), D = 128, so one state is
 *   32*128*128*4 B = 2 MiB per layer, one head is 64 KiB.
 * sm_60 allows 48 KiB of dynamic shared memory per block, so a head's state
 * cannot live in shared memory.  Mapping chosen: keep the *column* ownership
 * of the existing AR kernel (thread <-> value column sv, so both contractions
 * run along s with no cross-thread reduction -- the property deltanet.cu:14-19
 * relies on) and slice the state by columns:
 *
 *   grid  = H * (D / JC) blocks,  JC = 32 columns per block  (128 blocks at H=32)
 *   block = JC threads (one warp), thread t owns column sv = c0 + t
 *   shared: the block's D x JC slab of S -- 16 KiB, filled once, walked five
 *           times, written back once.  That is the only per-thread data.
 *
 * Everything else is *warp-uniform* on the inner access and therefore a
 * broadcast load through L1/L2 rather than a staged array:
 *   K[t][h*D+s], Kcd[t][h*D+s], Qge[t][h*D+s]  -> same address for all JC lanes
 *   Vraw[t][h*D+sv]                            -> coalesced across the lanes
 * so K / Qge / Kcd are never staged and the 48 KiB budget is not spent on them.
 * S itself is re-read by the 4 column blocks of a head (4 x 16 KiB) and stays
 * hot in L2 (1 MiB of state), which is the "S in global, rely on L2" route the
 * ticket suggests.
 *
 * Cost per head per chunk (D=128, T=32): 4 * O(T*D*D) MACs (correction, out
 * inter, state) plus O(T^2 D/2).  The FLOP count matches the AR scan (the
 * serial chain over tokens is what disappears, not the MACs).
 *
 * Shared memory (JC=32, TMAX=32):  (128*32 + 2*32*32 + 32*32) * 4 B = 28 KiB.
 * Registers: measured, see tmp/g104/ (cuobjdump -res-usage).
 *
 * All fp32, no half, no bf16 staging, no fast-math, no ftz.
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <math.h>

#include <cuda_runtime.h>

#define G104_D    128
#define G104_TMAX 32
#define G104_JC   32
#define G104_CS   32

/* ======================================================= the state kernel ==
 * One block = (head h, column tile c0..c0+JC-1).
 * Phase -1: the CS x CS decayed Gram Kq (per block; 4 blocks per head redo it,
 *           which costs ~1/8 of the block's own work and saves a second
 *           kernel plus a global scratch buffer).
 * Phase 0 : load the S column slab.
 * Phase 1 : state-correct v  (skipped when kcd == NULL).
 * Phase 2 : output (inter + intra, two sums, one add).
 * Phase 3 : state passing, ascending over t.
 * Phase 4 : store S and out.
 */
template <int JC>
__global__ void __launch_bounds__(JC, 4)
g104_state_prop_kernel(float *__restrict__ S,
                       const float *__restrict__ gc,
                       const float *__restrict__ K,
                       const float *__restrict__ Vraw,
                       const float *__restrict__ Kcd,
                       const float *__restrict__ Qge,
                       const float *__restrict__ qraw,
                       float *__restrict__ out,
                       int T, int H)
{
    extern __shared__ float sm[];
    float *sS   = sm;                          /* [D][JC]   */
    float *sVn  = sS   + G104_D  * JC;         /* [TMAX][JC]*/
    float *sOut = sVn  + G104_TMAX * JC;       /* [TMAX][JC]*/
    float *sKq  = sOut + G104_TMAX * JC;       /* [TMAX][TMAX] */

    const int ntc = G104_D / JC;
    const int h   = blockIdx.x / ntc;
    const int c0  = (blockIdx.x % ntc) * JC;
    const int t   = threadIdx.x;
    const int j   = c0 + t;                    /* value column sv */

    const float *gcH  = gc   + h;              /* [T][H] -> stride H */
    const float *Kh   = K    + (size_t)h * G104_D;
    const float *Vh   = Vraw + (size_t)h * G104_D;
    const float *Qh   = Qge  + (size_t)h * G104_D;
    const float *Ch   = (Kcd != NULL) ? (Kcd + (size_t)h * G104_D) : NULL;
    float       *Oh   = out  + (size_t)h * G104_D;
    float       *Sw   = S    + (size_t)h * G104_D * G104_D;

    const float glast = gcH[(size_t)(T - 1) * H];
    const float e0    = expf(glast);                 /* exp(g_last), :212 */

    /* ---- phase -1: Kq = (K_u . q_t) exp(gc_t - gc_u), u <= t ------------
     * MASK FIRST, EXP SECOND.  With a real ssm_a a chunk's gcum can fall by
     * ~3600, so exp(gc) underflows to 0 and any exp(+|gc|) is +inf; forming
     * exp(gc_t)*exp(-gc_u) is exactly the nan gate that killed G100 v1.  The
     * difference exponent is bounded by 1 for u <= t and is masked away for
     * u > t, so nothing overflows here.
     *
     * That is also why qraw exists:  q_g_exp = q*exp(gc) has already lost the
     * intra-chunk information when gcum is strongly negative (Qge == 0 while
     * exp(gc_t - gc_u) is still O(1) for u ~ t), and it cannot be factored
     * back out.  qraw = the scaled q WITHOUT the gate gives the exact
     * reference expression.  qraw == NULL falls back to the Qge
     * factorisation, which is only valid in the mild-gate regime. */
    {
        const int np = T * T;
        for (int p = t; p < np; p += JC) {
            const int u = p / T;
            const int v = p - u * T;
            float acc = 0.f;
            if (v >= u) {
                const float *ku = Kh + (size_t)u * H * G104_D;
                const float *qv = (qraw != NULL) ? (qraw + (size_t)v * H * G104_D)
                                                 : (Qh   + (size_t)v * H * G104_D);
                for (int s = 0; s < G104_D; s++)
                    acc = fmaf(ku[s], qv[s], acc);      /* ascending s */
                float ex = gcH[(size_t)v * H] - gcH[(size_t)u * H];
                if (ex > 0.f) ex = 0.f;                 /* tri, then exp */
                if (qraw == NULL) {                     /* d = (k.q) exp(gc_t) */
                    float neg = -gcH[(size_t)u * H];
                    if (neg > 80.f) neg = 80.f;
                    ex += neg;
                    if (ex > 0.f) ex = 0.f;
                }
                acc *= expf(ex);
            }
            sKq[p] = acc;
        }
    }
    __syncthreads();

    /* ---- phase 0: the S slab ------------------------------------------- */
    for (int s = 0; s < G104_D; s++)
        sS[s * JC + t] = Sw[(size_t)s * G104_D + j];

    /* ---- phase 1: vn = Vraw - Kcd^T S  (ascending s) ------------------- */
    for (int v = 0; v < T; v++) {
        float acc = 0.f;
        if (Ch != NULL) {
            const float *cu = Ch + (size_t)v * H * G104_D;
            for (int s = 0; s < G104_D; s++)
                acc = fmaf(cu[s], sS[s * JC + t], acc);
        }
        sVn[v * JC + t] = Vh[(size_t)v * H * G104_D + j] - acc;
    }

    /* ---- phase 2: out = inter + intra --------------------------------- */
    for (int v = 0; v < T; v++) {
        const float *qv = Qh + (size_t)v * H * G104_D;
        float ai = 0.f;
        for (int s = 0; s < G104_D; s++)
            ai = fmaf(sS[s * JC + t], qv[s], ai);        /* ascending s */
        float av = 0.f;
        for (int u = 0; u <= v; u++)
            av = fmaf(sVn[u * JC + t], sKq[u * T + v], av); /* ascending u */
        sOut[v * JC + t] = ai + av;                      /* ONE add, like :259 */
    }

    /* ---- phase 3: S = S*e0 + sum_t (K[t]*e1[t]) vn[t]  (ascending t) --- */
    for (int s = 0; s < G104_D; s++) {
        float acc = sS[s * JC + t] * e0;
        for (int v = 0; v < T; v++) {
            const float w = Kh[(size_t)v * H * G104_D + s] *
                            expf(glast - gcH[(size_t)v * H]);   /* kg, :221-223 */
            acc = fmaf(w, sVn[v * JC + t], acc);
        }
        sS[s * JC + t] = acc;
    }

    /* ---- phase 4: store ------------------------------------------------ */
    __syncthreads();
    for (int s = 0; s < G104_D; s++)
        Sw[(size_t)s * G104_D + j] = sS[s * JC + t];
    for (int v = 0; v < T; v++)
        Oh[(size_t)v * H * G104_D + j] = sOut[v * JC + t];
}

/* ===================================================== host side ========= */

/* ORNITH_DN_CHUNK, default 0.  Read once; 0 keeps the per-token path. */
extern "C" int orn_dn_chunk_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("ORNITH_DN_CHUNK");
        cached = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return cached;
}

extern "C" size_t orn_dn_chunk_smem_bytes(void)
{
    return (size_t)(G104_D * G104_JC + 2 * G104_TMAX * G104_JC +
                    G104_TMAX * G104_TMAX) * sizeof(float);
}

/*  Launch the whole chunk.  Returns 0 on success, <0 on a shape error.
 *    S    [H][D][D]      in = chunk-start state, out = chunk-end state
 *                        (H = H_v = 32 value heads; H_k = 16 only matters when
 *                         the caller builds K/Qge by the hk = h/2 interleave)
 *    gc   [T][H]         log-domain inclusive cumsum of the gate (G101)
 *    K    [T][H][D]      this chunk's k, already expanded to the v heads
 *    Vraw [T][H][D]      v after the in-chunk solve; state-corrected if kcd==NULL
 *    Kcd  [T][H][D]      k_cumdecay (token-major), or NULL
 *    Qge  [T][H][D]      q * exp(gcum)   (the state read)
 *    qraw [T][H][D]      the scaled q with NO gate, or NULL -> mild-gate only
 *    out  [T][H][D]      (== the documented [T][H*D])
 *  fp32 throughout, one stream, no P2P, no allocation.
 */
extern "C" int orn_dn_chunk_prop(const float *gc, const float *K, const float *Vraw,
                                 const float *kcd, const float *Qge, const float *qraw,
                                 float *S, float *out, int T, int H,
                                 cudaStream_t st)
{
    if (S == NULL || gc == NULL || K == NULL || Vraw == NULL || Qge == NULL ||
        out == NULL) return -1;
    if (T < 1 || T > G104_CS) return -2;
    if (H < 1) return -3;
    if (G104_D % G104_JC != 0) return -4;

    const size_t smem = orn_dn_chunk_smem_bytes();
    const dim3 grd((unsigned)(H * (G104_D / G104_JC)));
    g104_state_prop_kernel<G104_JC><<<grd, G104_JC, smem, st>>>(
        S, gc, K, Vraw, kcd, Qge, qraw, out, T, H);
    return 0;
}
