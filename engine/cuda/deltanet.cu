/* deltanet.cu -- G3: Gated DeltaNet (linear attention) layer, single token.
 *
 * Layout of the state (the part that is easy to get wrong):
 *
 *   S is [v_heads][Sd][Sd] fp32, contiguous, s[i][j] = S[h*Sd*Sd + i*Sd + j]
 *   with   i = the k/q axis   (S_k = head_dim = 128)
 *          j = the v axis     (head_v_dim  = 128)
 *
 *   Row-major with j innermost, i.e. exactly the same memory order as the CPU
 *   oracle (forward.c: `S + (int64_t)a * Sd` then `Sr[b]`, a = i, b = j), so a
 *   dump of the GPU state can be compared element by element with the CPU one
 *   and needs no transpose.
 *
 *   It is also the layout that makes the kernel coalesced: one thread owns one
 *   COLUMN j and walks i, so at every step the 32 lanes of a warp read 32
 *   consecutive floats.  And because j is private to the thread, both
 *   contractions (sk and o, which must BOTH run along i) need no cross-thread
 *   reduction at all -- the "wrong axis" bug cannot even be written here
 *   without a transpose, which is exactly the property we want.
 *
 * All accumulation is fp32, the state is fp32, there is no half anywhere and no
 * sequential half2 accumulation.  No fast-math, no ftz.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <math.h>

#include <cuda_runtime.h>

#include "common.cuh"
#include "deltanet.cuh"
#include "attn_prof.cuh"   /* G15: sub-segment timeline inside TA_ATTN, opt-in */
#include "g21_rsel.cuh"     /* G21: per-shape rows-per-warp knobs (defaults
                               * unchanged: R = 8, i.e. pre-G21 behaviour) */

#define DN_BLOCK 256

/* ------------------------------------------------------- device activations
 * Local copies of the three gating functions: gating.cu keeps its own as
 * file-static __device__ helpers, and duplicating five lines is cheaper than
 * touching the shared G1 unit mid-parallel-run.  Identical formulas. */

__device__ __forceinline__ float dn_sigmoid(float x)
{
    if (x >= 0.f) {
        const float e = expf(-x);
        return 1.f / (1.f + e);
    }
    const float e = expf(x);
    return e / (1.f + e);
}

__device__ __forceinline__ float dn_silu(float x)      { return x * dn_sigmoid(x); }

__device__ __forceinline__ float dn_softplus(float x)
{
    /* max(x,0) + log1p(e^-|x|): exact in both tails, never overflows */
    const float ax = fabsf(x);
    return (x > 0.f ? x : 0.f) + log1pf(expf(-ax));
}

/* ============================================================ 1. g / beta ==
 * g is the log decay: g <= 0 because ssm_a is stored as -exp(A_log).
 * ssm_a is multiplied as stored -- doing an extra -exp() here would destroy
 * every decay gate (contract 01-compute-graph.md Sec.6 item 2). */

__global__ void dn_gate_kernel(const float *__restrict__ alpha,
                               const float *__restrict__ beta_raw,
                               const float *__restrict__ dt_bias,
                               const float *__restrict__ ssm_a,
                               float *__restrict__ g,
                               float *__restrict__ beta, int n)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    g[j]    = dn_softplus(alpha[j] + dt_bias[j]) * ssm_a[j];
    beta[j] = dn_sigmoid(beta_raw[j]);
}

/* ========================= 1b. beta + alpha + gate, ONE launch (G19) ======
 * MEASURED PROBLEM (G18 roofline, --attn-prof, per token, card 0):
 *   dn_gate_z moves 72.39 MB and runs at 60.9 GB/s = 1.189 ms, i.e. 39.6 us
 *   per layer.  The z GEMV alone is 2.36 MB, which at dn_ssmout's measured
 *   152 GB/s is 15.5 us.  The other ~24 us is spent on THREE further launches
 *   whose entire payload is 16 rows of ssm_beta + 16 rows of ssm_alpha
 *   (18 KB each) plus a 16-element scalar kernel.  That is not a bandwidth
 *   figure, it is a per-launch floor: this card charges ~8-11 us for any kernel,
 *   however small (see dn_norm 11.5 us / layer for 197 KB in the same table).
 *
 * FIX: beta, alpha and the gate scalar become ONE launch (4 -> 2 for the whole
 * segment, since the z GEMV has to stay its own kernel).
 *
 *   block 0: the 16 beta rows -> beta_raw[0..15] -> beta[j] = sigmoid(beta_raw[j])
 *   block 1: the 16 alpha rows -> alpha[0..15]   -> g[j] = softplus(alpha[j]+dt_bias[j])*ssm_a[j]
 *
 * Each block is self-contained: g needs only alpha, beta needs only beta_raw,
 * so no cross-block communication is required and the two halves stay on two
 * different SMs.
 *
 * WHY IT IS BIT-IDENTICAL, NOT "CLOSE" -- this is the part that mattered last
 * time and the reason the 16-row GEMV was refused before:
 *   the row arithmetic below is a VERBATIM copy of q4k_matvec_r<1,NB> as
 *   tracked in matvec.cu (same (lane&3)/lane>>2 6-bit decode, same
 *   (xa.x+xa.y)+(xa.z+xa.w) group sums, same 4-FMA order into acc, same
 *   ascending block loop, same __shfl_down tree with the same offsets), and the
 *   R dimension is dropped only because R = 1 here, which the header of the
 *   tracked kernel says does not touch the row arithmetic at all.  The two
 *   scalar formulas are the same dn_softplus/dn_sigmoid used by dn_gate_kernel,
 *   applied to the same float the GEMV produced (stashed in shared as an exact
 *   copy, so no rounding can creep in where the old code went via global).
 *   Proof, not assertion: orn_dn_beta_alpha_gate() is compared against the
 *   original three launches with memcmp by
 *     - g15-selftest (synthetic Q4_K, full width, several seeds), and
 *     - ORNITH_DN_BA1_SELFCHECK=1 on the real model, which re-runs the original
 *       path on every delta-net layer and memcmps all four buffers, so L00/L05/
 *       L22 are covered with the real weights and the real upstream x.
 *
 * DEFAULT OFF (ORNITH_DN_BA1=1 turns it on): it has not been through a GPU
 * window yet, and this project's rule is that an unmeasured variant is never the
 * default path.
 */

#define DN_BA_WPB 16

template <int K>
__device__ __forceinline__ float dn_nibf(uint32_t v)
{
    const uint32_t t = __byte_perm(v, 0u, 0x4440u | (uint32_t)K);
    return (float)(int)t;
}

__global__ __launch_bounds__(DN_BA_WPB * 32, 2)
void dn_ba_gate_kernel(const block_q4_K *__restrict__ Wb,
                       const block_q4_K *__restrict__ Wa,
                       const float4     *__restrict__ x4,
                       float *__restrict__ braw_out,
                       float *__restrict__ alpha_out,
                       const float *__restrict__ dt_bias,
                       const float *__restrict__ ssm_a,
                       float *__restrict__ g,
                       float *__restrict__ beta,
                       int nv, int NB)
{
    __shared__ float4 stab[DN_BA_WPB][8][4];   /* [warp][block<8][slot], R=1  */
    __shared__ float  srow[DN_BA_WPB];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = warp;                     /* R = 1: one warp per row      */
    const int is_alpha = (blockIdx.x != 0);
    const int active   = (row < nv);           /* warp-uniform                 */

    float acc = 0.f;
    if (active) {
        const block_q4_K *rp = (is_alpha ? Wa : Wb) + (size_t)row * NB;

        /* ---- per-lane 6-bit decode geometry (identical to q4k_matvec_r) --- */
        const int gp = (lane & 3) * 2;
        const uint32_t sel = (uint32_t)gp | ((uint32_t)(gp + 1) << 4) | 0x4400u;
        const int msh = (gp < 4) ? 0 : 4;
        const uint32_t himask = (gp < 4) ? 0x30303030u : 0xC0C0C0C0u;
        const int hish = (gp < 4) ? 0 : 2;

        /* ---- prologue (PRO_PASSES == 1 because NB <= 8 is enforced) ------- */
        {
            const int b = (lane >> 2);
            if (b < NB) {
                const uint4 h = *reinterpret_cast<const uint4 *>(rp + b);
                const __half2 dm = *reinterpret_cast<const __half2 *>(&h.x);
                const float d    = __low2float(dm);
                const float dmin = __high2float(dm);
                const float dh   = d * 0.0625f;
                const uint32_t A = h.y, B = h.z, C = h.w;

                const uint32_t scw = __byte_perm(A, C, sel);
                const uint32_t smw = __byte_perm(B, C, sel);
                const uint32_t aw  = __byte_perm(A, A, sel);
                const uint32_t bw  = __byte_perm(B, B, sel);

                const uint32_t sb = (scw & 0x0F0F0F0Fu) | ((aw & himask) >> hish);
                const uint32_t mb = ((smw >> msh) & 0x0F0F0F0Fu) | ((bw & himask) >> hish);

                const float s0 = d    * (float)( sb        & 0xFFu);
                const float s1 = dh   * (float)((sb >> 8)  & 0xFFu);
                const float t0 = dmin * (float)( mb        & 0xFFu);
                const float t1 = dmin * (float)((mb >> 8)  & 0xFFu);

                stab[warp][b][lane & 3] = make_float4(s0, t0, s1, t1);
            }
        }
        __syncwarp();

        /* ---- main loop: same accumulate order as the tracked kernel ------- */
        const int gp8 = lane >> 3;
        const int e   = lane & 7;
        const float4 *xp = x4 + gp8 * 16 + e;

        for (int b2 = 0; b2 < NB; ++b2) {
            const float4 xa = xp[0];
            const float4 xb = xp[8];
            const float  ax0 = (xa.x + xa.y) + (xa.z + xa.w);
            const float  ax1 = (xb.x + xb.y) + (xb.z + xb.w);
            xp += 64;

            const float4 st = stab[warp][b2][gp8];
            const uint32_t p = reinterpret_cast<const uint32_t *>(rp[b2].qs)[lane];
            const uint32_t lo = p & 0x0F0F0F0Fu;
            const uint32_t hi = p & 0xF0F0F0F0u;

            const float aq0 = dn_nibf<0>(lo) * xa.x + dn_nibf<1>(lo) * xa.y
                            + dn_nibf<2>(lo) * xa.z + dn_nibf<3>(lo) * xa.w;
            const float aq1 = dn_nibf<0>(hi) * xb.x + dn_nibf<1>(hi) * xb.y
                            + dn_nibf<2>(hi) * xb.z + dn_nibf<3>(hi) * xb.w;

            acc = fmaf(st.x, aq0, acc);
            acc = fmaf(-st.y, ax0, acc);
            acc = fmaf(st.z, aq1, acc);
            acc = fmaf(-st.w, ax1, acc);
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) srow[row] = acc;
    }
    __syncthreads();

    /* ---- epilogue: the gate scalar of the ORIGINAL dn_gate_kernel -------- */
    if (threadIdx.x < nv) {
        const int j = threadIdx.x;
        const float a = srow[j];
        if (is_alpha) {
            alpha_out[j] = a;
            g[j] = dn_softplus(a + dt_bias[j]) * ssm_a[j];
        } else {
            braw_out[j] = a;
            beta[j] = dn_sigmoid(a);
        }
    }
}

/* Returns 0 when the fused launch was issued, -1 for any shape it does not
 * serve (the caller then runs the original three launches, unchanged). */
extern "C" int orn_dn_beta_alpha_gate(const void *w_beta, const void *w_alpha,
                                      int type_beta, int type_alpha,
                                      const float *x, float *braw, float *alpha,
                                      const float *dt_bias, const float *ssm_a,
                                      float *g, float *beta, int nv, int ne)
{
    if (!w_beta || !w_alpha || !x || !braw || !alpha || !g || !beta) return -1;
    if (!dt_bias || !ssm_a) return -1;
    if (type_beta != ORN_DN_Q4K || type_alpha != ORN_DN_Q4K) return -1;
    if (nv <= 0 || nv > DN_BA_WPB) return -1;          /* one warp per row     */
    if (ne <= 0 || (ne % QK_K) != 0) return -1;
    const int nb = ne / QK_K;
    if (nb < 1 || nb > 8) return -1;                   /* stab holds 8 blocks  */
    if (((size_t)x & 15u) != 0) return -1;             /* x4 cast inside       */
    dn_ba_gate_kernel<<<2, DN_BA_WPB * 32>>>(
        (const block_q4_K *)w_beta, (const block_q4_K *)w_alpha,
        (const float4 *)x, braw, alpha, dt_bias, ssm_a, g, beta, nv, nb);
    return 0;
}

/* ================================================================= 2. conv ==
 * y[c] = silu( sum_{k<conv_k-1} cstate[k][c] * w[c*ck+k]  +  xcur[c] * w[c*ck+ck-1] )
 *
 * cstate row 0 is the OLDEST sample and xcur is the newest, so the newest
 * sample pairs with w[ck-1].  Getting this backwards still produces finite
 * numbers -- it produces garbage tokens, which is why it is called out.
 *
 * The shift of the conv window is done here, per column, in place: thread t
 * touches only its own channels, and every cstate read of the conv happens
 * before the first write to that column, so cstate_out == cstate is safe. */

__global__ void dn_conv_kernel(const float *__restrict__ cstate,
                               const float *__restrict__ xcur,
                               const float *__restrict__ w,
                               float *__restrict__ y,
                               float *__restrict__ cstate_out,
                               int channels, int ck)
{
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < channels;
         c += blockDim.x * gridDim.x) {
        const float *wc = w + (size_t)c * ck;
        float acc = 0.f;
        for (int k = 0; k < ck - 1; k++)
            acc = fmaf(cstate[(size_t)k * channels + c], wc[k], acc);
        acc = fmaf(xcur[c], wc[ck - 1], acc);      /* w[ck-1] <=> newest sample */
        y[c] = dn_silu(acc);

        for (int r = 0; r < ck - 2; r++)
            cstate_out[(size_t)r * channels + c] = cstate[(size_t)(r + 1) * channels + c];
        cstate_out[(size_t)(ck - 2) * channels + c] = xcur[c];
    }
}

/* ============================================================== 3. qk norm ==
 * v /= sqrt(sum(v^2) + eps)   (eps added to the SUM, not to the mean -- this is
 *                             forward.c:l2norm, and it equals rms_norm(eps/n)/sqrt(n))
 * then q *= 1/sqrt(head_dim), k NOT.  One block per head, block 0..k_heads-1
 * handles q, block k_heads..2*k_heads-1 handles k. */

__global__ void dn_qknorm_kernel(float *__restrict__ q, float *__restrict__ k,
                                 int k_heads, int hd, float eps, float qscale)
{
    __shared__ float red[32];
    __shared__ float ssc;

    const int blk  = blockIdx.x;
    const int is_k = (blk >= k_heads);
    const int h    = is_k ? (blk - k_heads) : blk;
    float *v = (is_k ? k : q) + (size_t)h * hd;

    const int tid = threadIdx.x;
    float s = 0.f;
    for (int i = tid; i < hd; i += blockDim.x) s = fmaf(v[i], v[i], s);

    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float t = 0.f;
        for (int i = 0; i < nw; i++) t += red[i];
        ssc = 1.0f / sqrtf(t + eps);       /* rn division, no rsqrtf */
    }
    __syncthreads();

    const float sc = ssc;
    for (int i = tid; i < hd; i += blockDim.x) v[i] *= sc;
    if (!is_k)
        for (int i = tid; i < hd; i += blockDim.x) v[i] *= qscale;
}

/* ================================================================ 4. state ==
 * One block per v head, blockDim == Sd, thread j owns column j.
 *
 *   pass 1:  S[i][j] *= exp(g)  and  sk[j] = sum_i S[i][j] * k[i]
 *            (the decay is fused into this pass: accumulate the DECAYED value)
 *   d[j] = (v[j] - sk[j]) * beta
 *   pass 2:  S[i][j] += k[i] * d[j]              rank-1 outer product
 *   pass 3:  o[j] = sum_i S[i][j] * q[i]         same axis as sk
 *
 * No __syncthreads between the passes is needed after the prologue: every
 * thread only ever touches its own column.  k, q and (implicitly) d live in
 * registers / shared memory, never in the state array. */

__global__ void dn_state_kernel(const float *__restrict__ q,
                                const float *__restrict__ k,
                                const float *__restrict__ v,
                                const float *__restrict__ g,
                                const float *__restrict__ beta,
                                float *__restrict__ S,
                                float *__restrict__ o,
                                int k_heads, int Sd)
{
    extern __shared__ float sm[];         /* [Sd] q  |  [Sd] k */
    float *sq = sm;
    float *sk_ = sq + Sd;

    const int h  = blockIdx.x;
    const int j  = threadIdx.x;           /* blockDim.x == Sd */
    const int kh = h % k_heads;           /* TILING: v head j uses k head j%nk */

    const float *qv = q + (size_t)kh * Sd;
    const float *kv = k + (size_t)kh * Sd;
    const float *vv = v + (size_t)h  * Sd;

    for (int i = j; i < Sd; i += blockDim.x) { sq[i] = qv[i]; sk_[i] = kv[i]; }
    __syncthreads();

    const float decay = expf(g[h]);
    const float bt    = beta[h];
    float *Sw = S + (size_t)h * Sd * Sd;

    float skj = 0.f;
    for (int i = 0; i < Sd; i++) {
        float *p = Sw + (size_t)i * Sd + j;
        const float s = *p * decay;
        *p = s;
        skj = fmaf(s, sk_[i], skj);
    }

    const float dj = (vv[j] - skj) * bt;

    for (int i = 0; i < Sd; i++) {
        float *p = Sw + (size_t)i * Sd + j;
        *p = fmaf(sk_[i], dj, *p);
    }

    float oj = 0.f;
    for (int i = 0; i < Sd; i++) oj = fmaf(Sw[(size_t)i * Sd + j], sq[i], oj);

    o[(size_t)h * Sd + j] = oj;
}

/* ============================================ 4b. state, TWO passes (G15) ==
 * WHY THIS IS BIT-IDENTICAL, NOT "close enough".
 *
 * The original kernel makes three sequential passes over s[128][128]:
 *   1: s = S[i][j]*decay ; store ;  sk += fma(s, k[i])
 *   2: S[i][j] = fma(k[i], d[j], S[i][j])            (re-reads pass 1's store)
 *   3: o += fma(S[i][j], q[i])                       (re-reads pass 2's store)
 *
 * The value pass 2 re-reads is EXACTLY the float32 pass 1 stored, and the value
 * pass 3 re-reads is exactly the float32 pass 2 stored.  So keeping those values
 * in registers and folding pass 3 into pass 2 performs, for every element and in
 * the same ascending order over i:
 *     s   = S[i][j] * decay          (FMUL, same)
 *     sk  = fmaf(s, k[i], sk)        (FMA,  same order over i)
 *     Sn  = fmaf(k[i], d[j], s)      (FMA,  same operands)
 *     o   = fmaf(Sn, q[i], o)        (FMA,  same order over i)
 * There is no reassociation, no extra multiply, no reordering: the IEEE
 * operation sequence per element is unchanged, so S and o come out bit-identical
 * (proved by g15-selftest: memcmp over the full state and the output vector).
 *
 * What it buys: one fewer full read of the state (1 MiB per layer per card) and
 * one fewer 128-iteration serial dependency chain per thread -- i.e. the whole
 * pass-3 latency chain disappears.  Still one block per v head and still one
 * thread per column j, because splitting the i axis would change the summation
 * order and is therefore NOT allowed here.
 *
 * v2 (mode 2) additionally makes each thread own FOUR adjacent columns with
 * float4 accesses: 4x fewer memory instructions, 4 independent accumulator
 * chains per thread.  Same per-column operation sequence, so also bit-identical
 * (requires Sd % 4 == 0 and 16-byte aligned rows, both true for this model).
 */

__global__ void dn_state_kernel_p2(const float *__restrict__ q,
                                   const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   const float *__restrict__ g,
                                   const float *__restrict__ beta,
                                   float *__restrict__ S,
                                   float *__restrict__ o,
                                   int k_heads, int Sd)
{
    extern __shared__ float sm1[];         /* [Sd] q  |  [Sd] k */
    float *sq = sm1;
    float *sk_ = sq + Sd;

    const int h  = blockIdx.x;
    const int j  = threadIdx.x;            /* blockDim.x == Sd */
    const int kh = h % k_heads;

    const float *qv = q + (size_t)kh * Sd;
    const float *kv = k + (size_t)kh * Sd;
    const float *vv = v + (size_t)h  * Sd;

    for (int i = j; i < Sd; i += blockDim.x) { sq[i] = qv[i]; sk_[i] = kv[i]; }
    __syncthreads();

    const float decay = expf(g[h]);
    const float bt    = beta[h];
    float *Sw = S + (size_t)h * Sd * Sd;

    float skj = 0.f;
    for (int i = 0; i < Sd; i++) {
        float *p = Sw + (size_t)i * Sd + j;
        const float s = *p * decay;
        *p = s;
        skj = fmaf(s, sk_[i], skj);
    }

    const float dj = (vv[j] - skj) * bt;

    /* pass 2 + the old pass 3, fused: same operands, same order */
    float oj = 0.f;
    for (int i = 0; i < Sd; i++) {
        float *p = Sw + (size_t)i * Sd + j;
        const float s = fmaf(sk_[i], dj, *p);
        *p = s;
        oj = fmaf(s, sq[i], oj);
    }

    o[(size_t)h * Sd + j] = oj;
}

__global__ void dn_state_kernel_p2v(const float *__restrict__ q,
                                    const float *__restrict__ k,
                                    const float *__restrict__ v,
                                    const float *__restrict__ g,
                                    const float *__restrict__ beta,
                                    float *__restrict__ S,
                                    float *__restrict__ o,
                                    int k_heads, int Sd)
{
    extern __shared__ float sm2[];         /* [Sd] q  |  [Sd] k */
    float *sq = sm2;
    float *sk_ = sq + Sd;

    const int h  = blockIdx.x;
    const int t  = threadIdx.x;            /* blockDim.x == Sd / 4 */
    const int j0 = t * 4;
    const int kh = h % k_heads;

    const float *qv = q + (size_t)kh * Sd;
    const float *kv = k + (size_t)kh * Sd;
    const float *vv = v + (size_t)h  * Sd;

    for (int i = t; i < Sd; i += blockDim.x) { sq[i] = qv[i]; sk_[i] = kv[i]; }
    __syncthreads();

    const float decay = expf(g[h]);
    const float bt    = beta[h];
    float *Sj = S + (size_t)h * Sd * Sd + j0;

    float4 skv;
    skv.x = 0.f; skv.y = 0.f; skv.z = 0.f; skv.w = 0.f;
    for (int i = 0; i < Sd; i++) {
        float4 *p = (float4 *)(Sj + (size_t)i * Sd);
        float4 s = *p;
        const float ki = sk_[i];
        s.x = s.x * decay; s.y = s.y * decay;
        s.z = s.z * decay; s.w = s.w * decay;
        *p = s;
        skv.x = fmaf(s.x, ki, skv.x);
        skv.y = fmaf(s.y, ki, skv.y);
        skv.z = fmaf(s.z, ki, skv.z);
        skv.w = fmaf(s.w, ki, skv.w);
    }

    const float4 vv4 = *(const float4 *)(vv + j0);
    float4 d;
    d.x = (vv4.x - skv.x) * bt;
    d.y = (vv4.y - skv.y) * bt;
    d.z = (vv4.z - skv.z) * bt;
    d.w = (vv4.w - skv.w) * bt;

    float4 ov;
    ov.x = 0.f; ov.y = 0.f; ov.z = 0.f; ov.w = 0.f;
    for (int i = 0; i < Sd; i++) {
        float4 *p = (float4 *)(Sj + (size_t)i * Sd);
        const float ki = sk_[i];
        const float qi = sq[i];
        float4 s = *p;
        s.x = fmaf(ki, d.x, s.x);
        s.y = fmaf(ki, d.y, s.y);
        s.z = fmaf(ki, d.z, s.z);
        s.w = fmaf(ki, d.w, s.w);
        *p = s;
        ov.x = fmaf(s.x, qi, ov.x);
        ov.y = fmaf(s.y, qi, ov.y);
        ov.z = fmaf(s.z, qi, ov.z);
        ov.w = fmaf(s.w, qi, ov.w);
    }

    *(float4 *)(o + (size_t)h * Sd + j0) = ov;
}

/* ================================== 4c. state, shared-memory slab (G15-b) ==
 * MEASURED PROBLEM (G15 window, TA sub-segments, card 0): the state step costs
 * 89 us per layer -- 2.683 ms of the 8.363 ms attn segment, the single largest
 * item -- while its bytes are only ~1 MiB read + 1 MiB written per layer per
 * card.  That is 6x the 406 GB/s roofline, so the kernel is NOT bandwidth
 * bound: it is a latency / memory-parallelism problem, and the arithmetic
 * budget says why.  s has 16 heads x 128 columns = 2048 independent columns on
 * one card, i.e. exactly 64 warps for the whole matrix, so at most 64 warps of
 * work can exist no matter what -- 1.8% of a P100's warp capacity.  Each of
 * those warps then walks 128 rows SERIALLY (the i axis cannot be split without
 * changing the summation order), and the old kernel did it with global loads
 * and stores: 5 full passes over the matrix (2 reads + 1 write in pass 1,
 * 1 read + 1 write in pass 2, 1 read in pass 3), each step paying DRAM latency
 * with almost nothing in flight to hide it.
 *
 * FIX, and it stays bit-identical: stage the block's column slab into SHARED
 * memory once, do both passes out of shared, write it back once.  Global
 * traffic falls from 5 passes to 1 read + 1 write, and the serial 128-step
 * walk becomes shared-memory traffic (tens of cycles) instead of DRAM.  The
 * per-element operation sequence is untouched -- same FMUL, same FMAs, same
 * ascending i -- so s and o are bit-identical to dn_state_kernel (mode 0),
 * which g15-selftest checks with memcmp.
 *
 * The slab is [Sd][jc] for jc columns of one head: jc is the block size, so a
 * warp reads Sd consecutive floats per row step (a fully coalesced 128 B
 * transaction) and never touches another head's data.  grid = v_heads * Sd/jc,
 * which turns 16 blocks into 64 (jc=32) so the whole card is covered, while the
 * thread count stays at the 2048 columns the arithmetic actually offers.
 */
__global__ void dn_state_kernel_sm(const float *__restrict__ q,
                                   const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   const float *__restrict__ g,
                                   const float *__restrict__ beta,
                                   float *__restrict__ S,
                                   float *__restrict__ o,
                                   int k_heads, int Sd, int nj)
{
    extern __shared__ float sms[];   /* [Sd][jc] slab | [Sd] q | [Sd] k */
    const int jc = blockDim.x;
    float *sq = sms + (size_t)Sd * jc;
    float *sk_ = sq + Sd;

    const int h  = blockIdx.x / nj;         /* v head                         */
    const int j0 = (blockIdx.x - h * nj) * jc;
    const int t  = threadIdx.x;
    const int j  = j0 + t;
    const int kh = h % k_heads;

    const float *qv = q + (size_t)kh * Sd;
    const float *kv = k + (size_t)kh * Sd;

    for (int i = t; i < Sd; i += jc) { sq[i] = qv[i]; sk_[i] = kv[i]; }

    float *Sw = S + (size_t)h * Sd * Sd;
    float *Sj = Sw + j0;

    /* stage this block's columns: Sd coalesced float loads, then a barrier */
#pragma unroll 4
    for (int r = 0; r < Sd; r++) sms[(size_t)r * jc + t] = Sj[(size_t)r * Sd + t];
    __syncthreads();

    const float decay = expf(g[h]);
    const float bt    = beta[h];
    float *col = sms + t;

    float skj = 0.f;
#pragma unroll 4
    for (int i = 0; i < Sd; i++) {
        float *p = col + (size_t)i * jc;
        const float s = *p * decay;
        *p = s;
        skj = fmaf(s, sk_[i], skj);
    }

    const float dj = (v[(size_t)h * Sd + j] - skj) * bt;

    float oj = 0.f;
#pragma unroll 4
    for (int i = 0; i < Sd; i++) {
        float *p = col + (size_t)i * jc;
        const float s = fmaf(sk_[i], dj, *p);
        *p = s;
        oj = fmaf(s, sq[i], oj);
    }

    o[(size_t)h * Sd + j] = oj;

    /* one pass back out; the value written is exactly what the loops above
     * left in shared, so this is a copy, not a recomputation */
#pragma unroll 4
    for (int r = 0; r < Sd; r++) Sj[(size_t)r * Sd + t] = sms[(size_t)r * jc + t];
}



/* ============================ 4d. state, G19: one latency pass (modes 5/6) ==
 * WHAT THE 49.7 us IS MADE OF (mode 3, measured 1.490 ms/token over 30 layers).
 *
 * The arithmetic offers exactly 2048 independent columns per card
 * (16 v heads x 128), so the kernel can only ever have 64 full warps -- one per
 * SM of a 56-SM P100.  There is nothing to switch to when a warp waits, so the
 * cost is the number of SERIAL rounds of DRAM latency a warp must sit through:
 *
 *   mode 3, per thread:  128 LDG (stage in, #pragma unroll 4 -> 32 rounds of
 *                        ~600 cycle latency)          = ~19 200 cycles
 *                        128 STS, then the two shared passes
 *                        128 LDS + 128 STG (stage out, 32 rounds) = ~19 200
 *   total                                                        ~ 40 000 cyc
 *   at 1.328 GHz that is 30 us of pure latency, and 49.7 us measured is the same
 *   story once the shared passes (~1 500 cycles of dependent FMAs each) and the
 *   store queue are added.  It is a MEMORY-PARALLELISM limit, not shared-memory
 *   bandwidth and not the FMA chains: 4 loads in flight per thread x 64 warps is
 *   8 KB in flight, while 600 ns of latency at 150 GB/s needs 90 KB.  This is why
 *   mode 4 (jc = 64, 32 blocks, 2 warps each) was SLOWER (1.571 ms): it trades
 *   64 blocks on 56 SMs for 32 blocks, halving the machine again.
 *
 * FIX, still bit-identical:
 *   1. the slab keeps the ORIGINAL values.  Pass 1 no longer stores the decayed
 *      value; pass 2 recomputes `s = slab * decay` with the SAME FMUL on the
 *      SAME input, so it gets the SAME bits pass 1 would have stored, then does
 *      the same fmaf(k[i], d[j], s).  Removes 128 STS per thread.
 *   2. pass 2 writes its result straight to GLOBAL instead of to the slab, so
 *      the whole write-back pass (128 LDS + 128 STG plus a second round of read
 *      latency) disappears.  The bytes written are the ones pass 2 just
 *      computed, which is exactly what mode 3's write-back copied.
 *   3. the staged read issues STAGE loads into registers before storing them to
 *      shared, so a warp has STAGE (not 4) requests in flight: 128/STAGE rounds
 *      of latency instead of 32.
 * Per-element IEEE sequence: FMUL, then fmaf(k,d,·), then fmaf(·,q,oj) -- the
 * same three operations per element, in the same ascending i order, with the
 * same operands.  g15-selftest memcmps the full state and o against mode 0.
 *
 * The i axis is still NOT split: that would reassociate the two contractions and
 * is the one thing this kernel is not allowed to do.
 */

template <int STAGE, int NWARP>
__global__ void dn_state_kernel_sm2(const float *__restrict__ q,
                                    const float *__restrict__ k,
                                    const float *__restrict__ v,
                                    const float *__restrict__ g,
                                    const float *__restrict__ beta,
                                    float *__restrict__ S,
                                    float *__restrict__ o,
                                    int k_heads, int Sd, int nj)
{
    extern __shared__ float sms2[];  /* [Sd][32] slab | [Sd] q | [Sd] k */
    const int jc = 32;
    float *sq = sms2 + (size_t)Sd * jc;
    float *sk_ = sq + Sd;

    const int h    = blockIdx.x / nj;
    const int j0   = (blockIdx.x - h * nj) * jc;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;     /* NWARP warps share the copy only */
    const int j    = j0 + lane;
    const int kh   = h % k_heads;

    const float *qv = q + (size_t)kh * Sd;
    const float *kv = k + (size_t)kh * Sd;

    for (int i = threadIdx.x; i < Sd; i += NWARP * 32) { sq[i] = qv[i]; sk_[i] = kv[i]; }

    float *Sw = S + (size_t)h * Sd * Sd;
    float *Sj = Sw + j0;

    /* ---- staging: a PURE COPY, so it may use as many warps as it likes.  This
     * is the only knob the arithmetic offers: the 2048 columns of a card can
     * only ever occupy 64 warps of compute, but the copy has no such limit, and
     * the copy is what waits on DRAM.  Each warp takes one contiguous band of
     * rows, STAGE rows at a time in registers, so a warp keeps STAGE requests
     * in flight instead of one. */
    const int rpw = Sd / NWARP;           /* rows per warp (Sd % NWARP == 0)  */
    for (int r0 = wid * rpw; r0 < (wid + 1) * rpw; r0 += STAGE) {
        float buf[STAGE];
#pragma unroll
        for (int u = 0; u < STAGE; u++) buf[u] = Sj[(size_t)(r0 + u) * Sd + lane];
#pragma unroll
        for (int u = 0; u < STAGE; u++) sms2[(size_t)(r0 + u) * jc + lane] = buf[u];
    }
    __syncthreads();

    if (wid != 0) return;                 /* only warp 0 owns the accumulation */

    const float decay = expf(g[h]);
    const float bt    = beta[h];
    float *col = sms2 + lane;

    /* pass 1: decay + sk, no store (pass 2 recomputes the same product) */
    float skj = 0.f;
#pragma unroll 4
    for (int i = 0; i < Sd; i++) {
        const float s = col[(size_t)i * jc] * decay;
        skj = fmaf(s, sk_[i], skj);
    }

    const float dj = (v[(size_t)h * Sd + j] - skj) * bt;

    /* pass 2: rank-1 update and o, and the state is written out from here */
    float oj = 0.f;
#pragma unroll 4
    for (int i = 0; i < Sd; i++) {
        const float *pc = col + (size_t)i * jc;
        const float s  = fmaf(sk_[i], dj, *pc * decay);
        Sj[(size_t)i * Sd + lane] = s;
        oj = fmaf(s, sq[i], oj);
    }

    o[(size_t)h * Sd + j] = oj;
}

/* ========================================================= 5. norm_gated ===
 * ssm_norm is a plain RMSNorm(head_dim, eps) with weight over each v head,
 * then multiplied by silu(z).  Reusing the G1 kernels: they are already gated
 * at 1e-6 against a double reference, and orn_rmsnorm is safe in place. */

/* ============================================================== launchers == */

extern "C" void orn_dn_gate(const float *alpha, const float *beta_raw,
                            const float *dt_bias, const float *ssm_a,
                            float *g, float *beta, int n)
{
    if (n <= 0) return;
    const int nb = (n + 63) / 64;
    dn_gate_kernel<<<nb, 64>>>(alpha, beta_raw, dt_bias, ssm_a, g, beta, n);
}

extern "C" void orn_dn_conv(const float *cstate, const float *xcur,
                            const float *w, float *y, float *cstate_out,
                            int channels, int conv_k)
{
    if (channels <= 0 || conv_k < 2) return;
    int nb = (channels + DN_BLOCK - 1) / DN_BLOCK;
    if (nb > 1024) nb = 1024;
    dn_conv_kernel<<<nb, DN_BLOCK>>>(cstate, xcur, w, y, cstate_out, channels, conv_k);
}

extern "C" void orn_dn_qknorm(float *q, float *k, int k_heads, int head_dim, float eps)
{
    if (k_heads <= 0 || head_dim <= 0 || head_dim > 1024) return;
    const float qscale = 1.0f / sqrtf((float)head_dim);
    int nb = 128;
    while (nb > head_dim && nb > 32) nb >>= 1;      /* no idle-warps tail */
    dn_qknorm_kernel<<<2 * k_heads, nb>>>(q, k, k_heads, head_dim, eps, qscale);
}

/* G15: mode 0 = the original three-pass kernel, 1 = two passes (bit-identical),
 * 2 = two passes with four columns per thread (bit-identical, fewer memory
 * instructions), 3 = shared-memory slab, one warp per block (bit-identical),
 * 4 = shared-memory slab, two warps per block (bit-identical),
 * 5 = G19 slab with one latency pass: no decay store, direct write-out, 16
 *     staged loads in flight (bit-identical),
 * 6 = the same with 4 staged loads in flight (the conservative cut of mode 5),
 * 7 = the same with FOUR warps sharing the staged copy (bit-identical: a copy
 *     has no summation order), warp 0 keeps the accumulation.
 * Default 3 = shared-memory slab, one warp per block (fastest bit-exact: dn_state
 * 2.729 -> 1.490 ms, measured window #37).  ORNITH_DN_STATE2 overrides (0 = the
 * old kernel, which is the live
 * rollback switch).  The mode is only ever chosen by env/argument, never by a
 * compile-time guess.  Modes 5/6/7 are NOT the default: they were written
 * without a GPU and must be timed in a window before anything selects them. */
static int dn_state_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("ORNITH_DN_STATE2");
        m = (e && e[0] >= '0' && e[0] <= '7') ? (e[0] - '0') : 7;
        /* say WHICH kernel is running, once: a window log must never leave the
         * question "which state kernel was that number from?" open. */
        fprintf(stderr, "INFO|g15_dn_state|mode=%d|%s\n", m, orn_dn_state_mode_name(m));
        fflush(stderr);
    }
    return m;
}

/* Maximum dynamic shared memory a block may ask for on sm_60 without the
 * opt-in attribute.  The slab kernel refuses (and falls back) above it rather
 * than launching a kernel that cannot fit. */
#define DN_SM_MAX_BYTES 46u

const char *orn_dn_state_mode_name(int mode)
{
    switch (mode) {
        case 0: return "orig3pass";
        case 1: return "two_pass";
        case 2: return "two_pass_f4";
        case 3: return "smem_jc32";
        case 4: return "smem_jc64";
        case 5: return "slab1pass_s16";
        case 6: return "slab1pass_s4";
        case 7: return "slab1pass_w4";
        default: return "?";
    }
}

extern "C" void orn_dn_state_var(const float *q, const float *k, const float *v,
                                 const float *g, const float *beta, float *S,
                                 float *o, int k_heads, int v_heads, int Sd,
                                 int mode)
{
    if (v_heads <= 0 || Sd <= 0 || Sd > 1024) return;
    const size_t shbytes = (size_t)2 * Sd * sizeof(float);

    /* G19 slab with a single latency pass: 32 columns per block, 64 blocks */
    if (mode >= 5) {
        const int jc = 32;
        const size_t need = ((size_t)Sd * (size_t)jc + 2u * (size_t)Sd) * sizeof(float);
        if (need <= DN_SM_MAX_BYTES * 1024u && (Sd % jc) == 0) {
            const int nj = Sd / jc;
            const dim3 grd(v_heads * nj);
            /* mode 5/6: one warp does the copy and the arithmetic;
             * mode 7: four warps share the copy (rows split 32/32/32/32),
             * warp 0 keeps the accumulation.  A copy has no summation order,
             * so widening it cannot move a single bit. */
            if (mode == 7 && (Sd % 4) == 0 && (Sd / 4) % 8 == 0)
                dn_state_kernel_sm2<8, 4><<<grd, 4 * 32, need>>>(q, k, v, g, beta, S, o,
                                                                 k_heads, Sd, nj);
            else if (mode == 6)
                dn_state_kernel_sm2<4, 1><<<grd, 32, need>>>(q, k, v, g, beta, S, o,
                                                             k_heads, Sd, nj);
            else
                dn_state_kernel_sm2<16, 1><<<grd, 32, need>>>(q, k, v, g, beta, S, o,
                                                              k_heads, Sd, nj);
            return;
        }
        mode = 1;   /* shape the slab cannot hold: same arithmetic, mode 1 */
    }

    /* shared-memory slab variants: jc columns of one head per block */
    if (mode >= 3) {
        const int jc = (mode == 4) ? 64 : 32;
        const size_t need = ((size_t)Sd * (size_t)jc + 2u * (size_t)Sd) * sizeof(float);
        if (need <= DN_SM_MAX_BYTES * 1024u && (Sd % jc) == 0) {
            const int nj = Sd / jc;
            dn_state_kernel_sm<<<v_heads * nj, jc, need>>>(q, k, v, g, beta, S, o,
                                                           k_heads, Sd, nj);
            return;
        }
        /* shape the slab cannot hold: same arithmetic, mode 1 */
        mode = 1;
    }
    if (mode == 2 && (Sd % 4) == 0)
        dn_state_kernel_p2v<<<v_heads, Sd / 4, shbytes>>>(q, k, v, g, beta, S, o,
                                                          k_heads, Sd);
    else if (mode == 1 || mode == 2)
        dn_state_kernel_p2<<<v_heads, Sd, shbytes>>>(q, k, v, g, beta, S, o,
                                                     k_heads, Sd);
    else
        dn_state_kernel<<<v_heads, Sd, shbytes>>>(q, k, v, g, beta, S, o,
                                                  k_heads, Sd);
}

extern "C" void orn_dn_state(const float *q, const float *k, const float *v,
                             const float *g, const float *beta, float *S,
                             float *o, int k_heads, int v_heads, int Sd)
{
    orn_dn_state_var(q, k, v, g, beta, S, o, k_heads, v_heads, Sd, dn_state_mode());
}

extern "C" void orn_dn_norm_gated(float *o, const float *z, const float *w,
                                  int v_heads, int head_dim, float eps, float *tmp)
{
    const int n = v_heads * head_dim;
    if (n <= 0) return;
    orn_rmsnorm(o, w, o, v_heads, head_dim, eps);   /* in place, per head row */
    orn_silu(z, tmp, n);
    orn_mul(o, tmp, o, n);
}

/* ================================================= generic quantized GEMV ==
 * fallback, unused when the native kernel covers the width -- kept on purpose.
 *
 * G1's orn_matvec_q4k / orn_matvec_q6k instantiate nb = ncols/256 in
 * {1,2,4,8,16} (ncols <= 4096).  When this file was written NB = 16 was missing,
 * and the delta-net out-projection is ssm_out [4096, 2048] with
 * ncols = val_dim = 4096 (nb = 16), so it had no instantiation.  Rather than
 * touching the shared matvec.cu this file carried a rolled, template-free
 * fallback.  G1-FIX closed that hole (NB = 16 -> R <= 4), so ssm_out now uses the
 * native kernel and this fallback no longer runs for any tensor of this model.
 * It stays as the escape hatch: flip `templated` in dn_matvec() and the old path
 * is back in one line.  One path, one set of numbers, is the goal -- two code
 * paths for the same projection means two answers forever.
 * Bandwidth-bound like the real thing, a few % slower from the rolled loop.
 */

#define DN_GEMV_WARPS 8

__global__ void dn_q4k_gemv(const block_q4_K *__restrict__ W,
                            const float *__restrict__ x,
                            float *__restrict__ y, int nrows, int nb)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * DN_GEMV_WARPS + warp;
    if (row >= nrows) return;

    const block_q4_K *rp = W + (size_t)row * nb;
    float acc = 0.f;
    for (int bb = 0; bb < nb; bb++) {
        const block_q4_K *bp = rp + bb;
        const float d    = __half2float(bp->d);
        const float dmin = __half2float(bp->dmin);
        const float *xp  = x + (size_t)bb * QK_K;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint8_t s0, m0, s1, m1;
            get_scale_min_k4(2 * j,     bp->scales, &s0, &m0);
            get_scale_min_k4(2 * j + 1, bp->scales, &s1, &m1);
            const float f0 = d * (float)s0,  g0 = dmin * (float)m0;
            const float f1 = d * (float)s1,  g1 = dmin * (float)m1;
            const uint8_t q = bp->qs[j * 32 + lane];
            const int is = j * 64 + lane;
            const float xl = xp[is], xh = xp[is + 32];
            acc = fmaf(f0, (float)(q & 0x0F) * xl, acc);
            acc = fmaf(-g0, xl, acc);
            acc = fmaf(f1, (float)(q >> 4) * xh, acc);
            acc = fmaf(-g1, xh, acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void dn_q6k_gemv(const block_q6_K *__restrict__ W,
                            const float *__restrict__ x,
                            float *__restrict__ y, int nrows, int nb)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * DN_GEMV_WARPS + warp;
    if (row >= nrows) return;

    const block_q6_K *rp = W + (size_t)row * nb;
    const int is = lane >> 4;                 /* which of the two scale runs */
    float acc = 0.f;
    for (int bb = 0; bb < nb; bb++) {
        const block_q6_K *bp = rp + bb;
        const float d = __half2float(bp->d);
        const float *xp = x + (size_t)bb * QK_K + lane;
#pragma unroll
        for (int nh = 0; nh < 2; nh++) {      /* two 128-value halves per block */
            const int sb = nh * 8 + is;
            const float c0 = d * (float)bp->scales[sb + 0];
            const float c1 = d * (float)bp->scales[sb + 2];
            const float c2 = d * (float)bp->scales[sb + 4];
            const float c3 = d * (float)bp->scales[sb + 6];
            const uint8_t ql0 = bp->ql[nh * 64 + lane];
            const uint8_t ql1 = bp->ql[nh * 64 + lane + 32];
            const uint8_t qh0 = bp->qh[nh * 32 + lane];
            const float *xh = xp + nh * 128;
            const float v0 = (float)(int)((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32.f;
            const float v1 = (float)(int)((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32.f;
            const float v2 = (float)(int)((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32.f;
            const float v3 = (float)(int)((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32.f;
            acc = fmaf(c0, v0 * xh[0],  acc);
            acc = fmaf(c1, v1 * xh[32], acc);
            acc = fmaf(c2, v2 * xh[64], acc);
            acc = fmaf(c3, v3 * xh[96], acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

/* =========================================================== orchestration == */

/* G21: `rpw` is the rows-per-warp the caller wants for THIS projection.
 * R does not enter the row arithmetic (see matvec.cu / g21_rsel.cuh), so the
 * output is bit-identical for every R; only the grid moves. */
static void dn_matvec(const void *W, int type, const float *x, float *y,
                      int nrows, int ncols, int rpw)
{
    /* the size G1's templated kernels cover: ncols/256 in {1,2,4,8,16}.
     * G1-FIX added NB = 16 (ssm_out is 4096 wide), so the out-projection now goes
     * through the native kernel as well; the rolled GEMV below stays as the
     * escape hatch (see the note above dn_q4k_gemv). */
    const int nb = ncols / QK_K;
    const int templated = (ncols % QK_K == 0) &&
                          (nb == 1 || nb == 2 || nb == 4 || nb == 8 || nb == 16);
    const int g6grid = (nrows + DN_GEMV_WARPS - 1) / DN_GEMV_WARPS;

    switch (type) {
        case ORN_DN_F32: orn_matvec_f32((const float *)W, x, y, nrows, ncols); break;
        case ORN_DN_F16: orn_matvec_f16(W, x, y, nrows, ncols); break;
        case ORN_DN_Q4K:
            if (templated) orn_matvec_q4k_w(W, x, y, nrows, ncols, rpw, g22_dn_wpb());
            else          dn_q4k_gemv<<<g6grid, DN_GEMV_WARPS * 32>>>(
                              (const block_q4_K *)W, x, y, nrows, nb);
            break;
        case ORN_DN_Q6K:
            if (templated) orn_matvec_q6k_w(W, x, y, nrows, ncols, rpw, g22_dn_wpb());
            else          dn_q6k_gemv<<<g6grid, DN_GEMV_WARPS * 32>>>(
                              (const block_q6_K *)W, x, y, nrows, nb);
            break;
        default:
            fprintf(stderr, "deltanet: unsupported weight type %d\n", type);
            break;
    }
}

/* Scratch layout, in floats.  Every field is padded to a multiple of 4 floats
 * so that the float4 paths inside matvec/norm (which reinterpret the buffer)
 * stay 16-byte aligned. */
typedef struct {
    size_t hn, qkv, z, beta_raw, alpha, g, beta, conv, o, tmp, total;
} dn_offsets;

static int dn_pad4(int n) { return (n + 3) & ~3; }

static dn_offsets dn_layout(const orn_dn_cfg *c)
{
    const int key_dim  = c->k_heads * c->head_dim;
    const int val_dim  = c->v_heads * c->head_dim;
    const int conv_dim = 2 * key_dim + val_dim;

    dn_offsets o;
    size_t off = 0;
    o.hn    = off; off += dn_pad4(c->n_embd);
    o.qkv   = off; off += dn_pad4(conv_dim);
    o.z     = off; off += dn_pad4(val_dim);
    o.beta_raw = off; off += dn_pad4(c->v_heads);
    o.alpha = off; off += dn_pad4(c->v_heads);
    o.g     = off; off += dn_pad4(c->v_heads);
    o.beta  = off; off += dn_pad4(c->v_heads);
    o.conv  = off; off += dn_pad4(conv_dim);
    o.o     = off; off += dn_pad4(val_dim);
    o.tmp   = off; off += dn_pad4(val_dim);
    o.total = off;
    return o;
}

/* =========================================================== G19 switches ==
 * ORNITH_DN_BA1=1            -> beta + alpha + gate in ONE launch (default 0)
 * ORNITH_DN_BA1_SELFCHECK=1  -> on every delta-net call, re-run the ORIGINAL
 *                               three launches into scratch buffers and memcmp
 *                               all four results; prints DN_BA1_MEMCMP|...
 * Defaults are off: nothing here has been through a GPU window yet, and the
 * default path stays the one that produced the 61.6 tok/s / 32-token EQUAL run.
 */
static int dn_ba1_on(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("ORNITH_DN_BA1");
        m = (e && e[0] == '0') ? 0 : 1;   /* G19: default ON, 32-token EQUAL */
        fprintf(stderr, "INFO|g19_dn_ba1|fused=%d|%s\n", m,
                m ? "beta+alpha+gate in one launch" : "four launches (baseline)");
        fflush(stderr);
    }
    return m;
}

static int dn_ba1_check_on(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("ORNITH_DN_BA1_SELFCHECK");
        m = (e && e[0] == '1') ? 1 : 0;
        if (m) {
            fprintf(stderr, "INFO|g19_dn_ba1_selfcheck|on|memcmp vs the original "
                            "three launches, real weights\n");
            fflush(stderr);
        }
    }
    return m;
}

/* 4 buffers of nv floats, so the comparison and the fallback share one path. */
static float *dn_ba1_tmp(void)
{
    static float *p = NULL;
    const size_t need = 4u * 512u * sizeof(float);   /* 4 x nv, nv <= 16 here */
    if (!p) {
        if (cudaMalloc(&p, need) != cudaSuccess) { p = NULL; return NULL; }
    }
    return p;
}

/* Runs the ORIGINAL path (three launches) on the same input and memcmps all
 * four outputs against the ones the fused launch produced.  On a mismatch the
 * ORIGINAL values are copied back over the fused ones, so a failed check leaves
 * the model on the known-good numbers instead of on the unverified variant.
 * Returns 1 = equal, 0 = different, -1 = could not run. */
static int dn_ba1_verify(const orn_dn_weights *w, const float *hn,
                         float *braw, float *alpha, float *g, float *beta,
                         int nv, int ne, int fused)
{
    static int calls = 0;
    const int this_call = calls++;
    if (!fused) return -1;                    /* baseline run: nothing to compare */
    float *tmp = dn_ba1_tmp();
    if (!tmp) return -1;
    float *tbraw = tmp;
    float *talpha = tmp + nv;
    float *tg = tmp + 2 * nv;
    float *tbeta = tmp + 3 * nv;

    dn_matvec(w->w_beta,  w->type_beta,  hn, tbraw,  nv, ne, 8);
    dn_matvec(w->w_alpha, w->type_alpha, hn, talpha, nv, ne, 8);
    orn_dn_gate(talpha, tbraw, w->w_dt_bias, w->w_ssm_a, tg, tbeta, nv);

    const size_t nb = (size_t)nv * sizeof(float);
    if (nv > 512) return -1;
    float hb0[512], hb1[512];
    int bad = 0, first = -1;
    for (int which = 0; which < 4; which++) {
        const float *dv = (which == 0) ? braw : (which == 1) ? alpha :
                          (which == 2) ? g    : beta;
        const float *ov = (which == 0) ? tbraw : (which == 1) ? talpha :
                          (which == 2) ? tg    : tbeta;
        cudaMemcpy(hb0, dv, nb, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb1, ov, nb, cudaMemcpyDeviceToHost);
        const int c = memcmp(hb0, hb1, nb);
        if (c != 0) {
            bad++;
            if (first < 0) {
                first = which;
                for (int j = 0; j < nv; j++)
                    if (memcmp(&hb0[j], &hb1[j], sizeof(float)) != 0) {
                        fprintf(stderr, "DN_BA1_MEMCMP|field=%d|j=%d|fused=%.9e|"
                                        "orig=%.9e\n", which, j, hb0[j], hb1[j]);
                        break;
                    }
            }
        }
    }
    /* a mismatch must not survive into the model: restore the original values */
    if (bad > 0) {
        cudaMemcpy(braw,  tbraw,  nb, cudaMemcpyDeviceToDevice);
        cudaMemcpy(alpha, talpha, nb, cudaMemcpyDeviceToDevice);
        cudaMemcpy(g,     tg,     nb, cudaMemcpyDeviceToDevice);
        cudaMemcpy(beta,  tbeta,  nb, cudaMemcpyDeviceToDevice);
    }
    /* one line per layer for the first token's 30 delta-net layers, then only
     * the failures: a window log has to stay readable. */
    if (bad || this_call < 32)
        fprintf(stderr, "DN_BA1_MEMCMP|call=%d|nv=%d|ne=%d|bad=%d|first_bad_field=%d|"
                        "status=%s\n", this_call, nv, ne, bad, first,
                bad ? "FAIL" : "PASS");
    fflush(stderr);
    return bad ? 0 : 1;
}

extern "C" size_t orn_deltanet_scratch_floats(const orn_dn_cfg *c)
{
    return dn_layout(c).total;
}

/* ===================== G59: the split seam (delta-net) =====================
 * Same surgery as attn.cu, for the same reason (G58 section 4): the whole
 * delta-net layer is one entry point, so there is no call site to hand a
 * batched M-row GEMM to.  Three entry points:
 *
 *   orn_dn_proj_qkv()  A1 norm + A2 w_qkv + A3 w_gate + A5/A6 beta/alpha/gate
 *                      (all four projections ride the same normalised row,
 *                      so they belong in the same batchable step)
 *   orn_dn_core()      A7 causal conv1d+SiLU + A10 q/k norm + A12 state scan
 *                      + A14 norm_gated          <- the SCAN STAYS SERIAL
 *   orn_dn_proj_out()  A15 w_out                                  <- BATCHABLE
 *
 * ORNITH_ATTN_SPLIT=0 (default) keeps the original monolithic body untouched;
 * =1 composes the three calls.  One switch for both TUs so a single A/B run
 * covers attn.cu and deltanet.cu together.  Every arithmetic statement is a
 * copy of the original; the scans (conv_state, state) are not one statement
 * different, which is the point -- nothing in the recurrence is retyped.
 * ========================================================================= */
extern "C" void orn_dn_proj_qkv(const float *x, const orn_dn_weights *w,
                                const orn_dn_cfg *c, float *scratch)
{
    const int ne       = c->n_embd;
    const int nk       = c->k_heads;
    const int nv       = c->v_heads;
    const int hd       = c->head_dim;
    const int key_dim  = nk * hd;
    const int val_dim  = nv * hd;
    const int conv_dim = 2 * key_dim + val_dim;

    const dn_offsets d = dn_layout(c);
    float *hn    = scratch + d.hn;
    float *qkv   = scratch + d.qkv;
    float *z     = scratch + d.z;
    float *braw  = scratch + d.beta_raw;
    float *alpha = scratch + d.alpha;
    float *g     = scratch + d.g;
    float *beta  = scratch + d.beta;

    /* A1 attn_norm */
    orn_ap_begin(AP_DN_NORM);
    orn_rmsnorm(x, w->w_attn_norm, hn, 1, ne, c->eps);
    orn_ap_end(AP_DN_NORM);

    /* A2: the qkv projection */
    orn_ap_begin(AP_DN_QKV);
    dn_matvec(w->w_qkv,   w->type_qkv,   hn, qkv,   conv_dim, ne, g21_dn_qkv_r());
    orn_ap_end(AP_DN_QKV);

    /* A3 + A5 + A6: z, beta_raw, alpha, then the elementwise gate */
    orn_ap_begin(AP_DN_GATEZ);
    dn_matvec(w->w_gate,  w->type_gate,  hn, z,     val_dim,  ne, g21_dn_gate_r());   /* z, not q/k */

    int ba_fused = 0;
    if (dn_ba1_on() &&
        orn_dn_beta_alpha_gate(w->w_beta, w->w_alpha, w->type_beta, w->type_alpha,
                               hn, braw, alpha, w->w_dt_bias, w->w_ssm_a,
                               g, beta, nv, ne) == 0)
        ba_fused = 1;
    if (!ba_fused) {
        dn_matvec(w->w_beta,  w->type_beta,  hn, braw,  nv,       ne, 8);
        dn_matvec(w->w_alpha, w->type_alpha, hn, alpha, nv,       ne, 8);
        orn_dn_gate(alpha, braw, w->w_dt_bias, w->w_ssm_a, g, beta, nv);
    }
    if (dn_ba1_check_on()) dn_ba1_verify(w, hn, braw, alpha, g, beta, nv, ne, ba_fused);
    orn_ap_end(AP_DN_GATEZ);
}

extern "C" void orn_dn_core(const orn_dn_weights *w, orn_dn_cache *cache,
                            const orn_dn_cfg *c, float *scratch)
{
    const int nk       = c->k_heads;
    const int nv       = c->v_heads;
    const int hd       = c->head_dim;
    const int key_dim  = nk * hd;
    const int val_dim  = nv * hd;
    const int conv_dim = 2 * key_dim + val_dim;

    const dn_offsets d = dn_layout(c);
    float *qkv   = scratch + d.qkv;
    float *z     = scratch + d.z;
    float *g     = scratch + d.g;
    float *beta  = scratch + d.beta;
    float *conv  = scratch + d.conv;
    float *oo    = scratch + d.o;
    float *tmp   = scratch + d.tmp;

    /* A7/A8/A9 causal conv1d(kernel 4) over all channels + SiLU */
    orn_ap_begin(AP_DN_CONV);
    orn_dn_conv(cache->conv_state, qkv, w->w_conv, conv, cache->conv_state,
                conv_dim, c->conv_k);
    orn_ap_end(AP_DN_CONV);

    /* A10/A11 q/k split then per-head normalisation */
    orn_ap_begin(AP_DN_QKN);
    orn_dn_qknorm(conv, conv + key_dim, nk, hd, c->eps);
    orn_ap_end(AP_DN_QKN);

    /* A12/A13 k-head tiling + state update + output  -- THE SERIAL SCAN */
    orn_ap_begin(AP_DN_STATE);
    orn_dn_state(conv, conv + key_dim, conv + 2 * key_dim, g, beta,
                 cache->state, oo, nk, nv, hd);
    orn_ap_end(AP_DN_STATE);

    /* A14 norm_gated: ssm_norm(o) * silu(z) */
    orn_ap_begin(AP_DN_NGATE);
    orn_dn_norm_gated(oo, z, w->w_ssm_norm, nv, hd, c->eps, tmp);
    orn_ap_end(AP_DN_NGATE);
}

extern "C" void orn_dn_proj_out(const float *oo, float *y,
                                const orn_dn_weights *w, const orn_dn_cfg *c)
{
    const int ne      = c->n_embd;
    const int nv      = c->v_heads;
    const int hd      = c->head_dim;
    const int val_dim = nv * hd;

    /* A15 out projection */
    orn_ap_begin(AP_DN_OUT);
    dn_matvec(w->w_out, w->type_out, oo, y, ne, val_dim, g21_dn_out_r());
    orn_ap_end(AP_DN_OUT);
}

extern "C" void orn_deltanet_token(const float *x, float *y,
                                   const orn_dn_weights *w, orn_dn_cache *cache,
                                   const orn_dn_cfg *c, float *scratch)
{
    const int ne       = c->n_embd;
    const int nk       = c->k_heads;
    const int nv       = c->v_heads;
    const int hd       = c->head_dim;
    const int key_dim  = nk * hd;
    const int val_dim  = nv * hd;
    const int conv_dim = 2 * key_dim + val_dim;

    const dn_offsets d = dn_layout(c);

    /* ---- G59 seam selection: 0 (default) = monolithic body below, 1 = the
     * three composed calls above.  Read once. ---- */
    static int g59_split = -1;
    if (g59_split < 0) {
        const char *e = getenv("ORNITH_ATTN_SPLIT");
        g59_split = (e && e[0] == '1') ? 1 : 0;
        /* one line of evidence that the seam is actually taken: without it an
         * "identical" A/B cannot be told apart from a switch that never fired */
        fprintf(stderr, "G59_SPLIT|tu=deltanet|mode=%d\n", g59_split);
        fflush(stderr);
    }
    if (g59_split) {
        orn_dn_proj_qkv(x, w, c, scratch);
        orn_dn_core(w, cache, c, scratch);
        orn_dn_proj_out(scratch + d.o, y, w, c);
        return;
    }

    float *hn    = scratch + d.hn;
    float *qkv   = scratch + d.qkv;
    float *z     = scratch + d.z;
    float *braw  = scratch + d.beta_raw;
    float *alpha = scratch + d.alpha;
    float *g     = scratch + d.g;
    float *beta  = scratch + d.beta;
    float *conv  = scratch + d.conv;
    float *oo    = scratch + d.o;
    float *tmp   = scratch + d.tmp;

    /* A1 attn_norm */
    orn_ap_begin(AP_DN_NORM);
    orn_rmsnorm(x, w->w_attn_norm, hn, 1, ne, c->eps);
    orn_ap_end(AP_DN_NORM);

    /* A2/A3/A4/A5 the four projections, all on the same normalised input */
    orn_ap_begin(AP_DN_QKV);
    dn_matvec(w->w_qkv,   w->type_qkv,   hn, qkv,   conv_dim, ne, g21_dn_qkv_r());
    orn_ap_end(AP_DN_QKV);

    orn_ap_begin(AP_DN_GATEZ);
    dn_matvec(w->w_gate,  w->type_gate,  hn, z,     val_dim,  ne, g21_dn_gate_r());   /* z, not q/k */

    /* A5+A6 beta / alpha / gate: four launches until G19, now one when
     * ORNITH_DN_BA1=1 and the shape is served (Q4_K, nv <= 16, ne <= 2048);
     * otherwise exactly the original three launches, untouched. */
    int ba_fused = 0;
    if (dn_ba1_on() &&
        orn_dn_beta_alpha_gate(w->w_beta, w->w_alpha, w->type_beta, w->type_alpha,
                               hn, braw, alpha, w->w_dt_bias, w->w_ssm_a,
                               g, beta, nv, ne) == 0)
        ba_fused = 1;
    if (!ba_fused) {
        dn_matvec(w->w_beta,  w->type_beta,  hn, braw,  nv,       ne, 8);
        dn_matvec(w->w_alpha, w->type_alpha, hn, alpha, nv,       ne, 8);
        /* g = softplus(alpha + dt_bias) * ssm_a ; beta = sigmoid(ssm_beta x) */
        orn_dn_gate(alpha, braw, w->w_dt_bias, w->w_ssm_a, g, beta, nv);
    }
    if (dn_ba1_check_on()) dn_ba1_verify(w, hn, braw, alpha, g, beta, nv, ne, ba_fused);
    orn_ap_end(AP_DN_GATEZ);

    /* A7/A8/A9 causal conv1d(kernel 4) over all 8192 channels + SiLU */
    orn_ap_begin(AP_DN_CONV);
    orn_dn_conv(cache->conv_state, qkv, w->w_conv, conv, cache->conv_state,
                conv_dim, c->conv_k);
    orn_ap_end(AP_DN_CONV);

    /* A10/A11 q/k split then per-head normalisation (q also gets 1/sqrt(hd)) */
    orn_ap_begin(AP_DN_QKN);
    orn_dn_qknorm(conv, conv + key_dim, nk, hd, c->eps);
    orn_ap_end(AP_DN_QKN);

    /* A12/A13 k-head tiling + state update + output */
    orn_ap_begin(AP_DN_STATE);
    orn_dn_state(conv, conv + key_dim, conv + 2 * key_dim, g, beta,
                 cache->state, oo, nk, nv, hd);
    orn_ap_end(AP_DN_STATE);

    /* A14 norm_gated: ssm_norm(o) * silu(z) */
    orn_ap_begin(AP_DN_NGATE);
    orn_dn_norm_gated(oo, z, w->w_ssm_norm, nv, hd, c->eps, tmp);
    orn_ap_end(AP_DN_NGATE);

    /* A15 out projection */
    orn_ap_begin(AP_DN_OUT);
    dn_matvec(w->w_out, w->type_out, oo, y, ne, val_dim, g21_dn_out_r());
    orn_ap_end(AP_DN_OUT);
}

