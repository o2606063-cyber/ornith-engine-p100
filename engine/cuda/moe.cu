/* moe.cu -- G4: Mixture-of-Experts for qwen35moe (router + top-8 experts +
 * shared expert).  One token, batch = 1, fp32 activations, fp32 accumulate.
 *
 * Contract (docs/design/01-compute-graph.md s3, M1..M10; oracle =
 * engine/src/forward.c moe_block()):
 *
 *   M1  logits[e]   = x . ffn_gate_inp[e]            F32 weight, NO bias
 *   M2  p           = softmax over ALL 256 experts (not just the top-8)
 *   M3  top-8       = stable selection, ties -> LOWER expert id
 *   M4  w_i         = p_i / clamp(sum_j p_j, 6.103515625e-05)      (2^-14!)
 *   M6  per expert  = down_e( silu(gate_e(x)) * up_e(x) )          SwiGLU
 *   M7  moe         = sum_i w_i * that
 *   M9  sg          = sigmoid(x . ffn_gate_inp_shexp)   -> 1 scalar per token
 *   M8  shexp       = down_sh( silu(gate_sh(x)) * up_sh(x) )
 *   M10 out         = moe + sg * shexp                  (shexp always computed)
 *
 * Why the clamp is 2^-14 and not 1e-14: llama-graph.cpp:2134-2147 clamps the
 * renormalisation denominator at 6.103515625e-05 (the CPU oracle was corrected
 * against the llama.cpp source, forward.c:379-385).  Using 1e-14 still passes
 * on ordinary inputs but silently diverges whenever the top-8 probability mass
 * is tiny, so it is not a harmless simplification.
 *
 * IMPORTANT numeric subtlety: renormalising cancels the softmax normaliser
 *   p_i / sum_top p_j  ==  exp(l_i-mx) / sum_top exp(l_j-mx),
 * but the CLAMP does not cancel.  The clamp applies to sum_top p_j (the
 * NORMALISED sum, <= 1), so this file computes the normalised weights first
 * (exactly like forward.c: softmax in double-sum / fp32-inv, then top-k sum in
 * double) and only then clamps and divides.  Clamping the unnormalised sum
 * would move the threshold by a factor of the softmax denominator.
 *
 * Layout / gather: every expert tensor is row-major with ne[0] = input width,
 * ne[1] = rows per expert, ne[2] = n_expert, so expert e's slab starts at
 * (const char*)base + e * ne[1] * row_bytes().  Row bytes depend on the type
 * (Q4_K: ncols/256*144, Q6_K: ncols/256*210), which is why the dispatch below
 * takes a type id per tensor.
 *
 * MEASURED 2026-11-27 with the host-only probe (engine/tests/g4_moe_types.c, no
 * GPU needed).  The gate/up projections are uniform but the DOWN projection is
 * NOT -- it changes type per layer:
 *   ffn_gate_exps  Q4_K  always             nbytes 150,994,944  row_bytes 1152
 *   ffn_up_exps    Q4_K  always             nbytes 150,994,944  row_bytes 1152
 *   ffn_down_exps  Q4_K  20 layers (5,6,8,9,11,12,14,15,17,18,20,21,23,24,26,
 *                       27,29,30,32,33)    nbytes   ?             row_bytes  288
 *   ffn_down_exps  Q6_K  21 layers (0,1,2,3,4,7,10,13,16,19,22,25,28,31,34,
 *                       35,36,37,38,39,40) nbytes 220,200,960     row_bytes  420
 *   ffn_down_shexp follows exactly the same 20/21 split
 *   ffn_gate_inp F32 2,097,152 ; ffn_gate_inp_shexp F32 8192
 * Real row bytes agree with the formulas below on all 41 x 8 tensors (0
 * mismatches), so the byte arithmetic here is fine -- but an earlier version of
 * this comment claimed the down projection was Q6_K "on every layer", which was
 * wrong and cost a debug cycle: layers 0-4 are all Q6_K, so the first Q4_K down
 * (layer 5) exposed a bug in matvec.cu's Q4_K kernel (see the narrow-GEMV note).
 * Lesson: never take a per-layer fact from one layer's output.
 *
 * Q6_K reaches ~42% of the per-token MoE weight traffic: the 8 routed experts
 * read 2*150,994,944/256*8 + 220,200,960/256*8 bytes, of which the down slabs
 * are the Q6_K part (on Q6_K layers).  That is where G1's 9.54 vs 5.40
 * instr/weight debt lands.
 *
 * Launch budget (not optimised this round, recorded on purpose): one token in
 * one layer costs 1 router GEMV + 1 routing kernel + 8*(gate,up,swiglu,down,
 * wacc) + 1 shexp dot + 5 shexp + 1 memset = 48 launches.  At the measured
 * 1.782 us/launch (STATE.md s13.1) that is 86 us/layer, 3.4 ms/token over 40
 * layers -- i.e. launch overhead, not bandwidth, dominates MoE in this shape.
 * The fix is the persistent kernel (s13.3) or fusing gate+up into one GEMV and
 * down + weighted-add into one GEMV; both change the W1 hot loop, so they are
 * deliberately NOT done here.
 *
 * Hard constraints: sm_60 only, fp32 accumulation, no half2 sequential
 * accumulation, no fp16 magic-number unpack, no P2P, no expert offload to
 * DDR4.  Device guard is exposed as orn_cuda_guard_p100() and is also applied
 * lazily (before the first launch) inside every entry point.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "common.cuh"

#define MOE_RENORM_CLAMP 6.103515625e-05f   /* 2^-14, llama-graph.cpp:2134      */
#define MOE_MAX_TOPK     32
#define MOE_NEG_BIG     (-3.402823466e+38f)

/* ========================================================== stage diagnosis ==
 * A malformed launch or an out-of-bounds read inside a GEMV is reported
 * ASYNCHRONOUSLY: cudaGetLastError() right after the launch still says "ok",
 * the failure only materialises at the next sync / memcpy, which then reports a
 * generic "unspecified launch failure".  The caller's error code alone can
 * therefore never say WHICH expert or WHICH of the five stages died.
 *
 * Set ORNITH_MOE_SYNC=1 to make orn_moe_forward synchronise after every single
 * stage and print  INFO|moe_stage_fail|stage=...|err=...  on the first failure.
 * Costs 8 extra syncs per token (a few tens of us) so it stays OFF by default;
 * it is the switch to flip when a run dies with a bare error code.
 */
static int moe_sync_mode(void)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("ORNITH_MOE_SYNC");
        v = (s && s[0] == '1') ? 1 : 0;
    }
    return v;
}

/* Returns 0 when the stage completed cleanly (or when diagnosis is off). */
static int moe_ck(const char *stage)
{
    if (!moe_sync_mode()) return 0;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        printf("INFO|moe_stage_fail|stage=%s|err=%s\n", stage, cudaGetErrorString(e));
        fflush(stdout);
        return -1;
    }
    return 0;
}

/* ============================================================ device guard ==
 * Same rule as selftest.cu: the model is only meaningful on a Tesla P100
 * (compute 6.0).  Returns 0 when a P100 is present and pinned, -1 otherwise
 * (message on stdout).  The caller must exit 3 before allocating anything.
 */
extern "C" int orn_cuda_guard_p100(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("DEVGUARD: REFUSED -- no CUDA device visible (%d).\n", ndev);
        return -1;
    }
    int pick = -1;
    for (int i = 0; i < ndev; i++) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        if (strstr(p.name, "P100") != 0 && p.major == 6 && p.minor == 0) { pick = i; break; }
    }
    if (pick < 0) {
        printf("DEVGUARD: REFUSED -- no Tesla P100 (compute 6.0) among %d device(s):\n", ndev);
        for (int i = 0; i < ndev; i++) {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess)
                printf("DEVGUARD:   dev %d = '%s' (compute %d.%d)\n", i, p.name, p.major, p.minor);
        }
        return -1;
    }
    if (cudaSetDevice(pick) != cudaSuccess) {
        printf("DEVGUARD: REFUSED -- cudaSetDevice(%d) failed.\n", pick);
        return -1;
    }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, pick);
    printf("DEVGUARD|device=%d|name=%s|sm=%d.%d|status=PASS\n", pick, p.name, p.major, p.minor);
    return 0;
}

/* =========================================================== small helpers == */

__device__ __forceinline__ float moe_sigmoid(float x)
{
    /* overflow-free: 1/(1+e^-x) for x >= 0, e^x/(1+e^x) for x < 0 */
    if (x >= 0.f) { const float e = expf(-x); return 1.f / (1.f + e); }
    const float e = expf(x);
    return e / (1.f + e);
}

__device__ __forceinline__ float moe_silu(float x) { return x * moe_sigmoid(x); }

/* ================================================================= ROUTING ==
 * One warp.  Lane l scans experts l, l+32, ...  Selection is a k-pass argmax
 * with the total order (value desc, id asc), which reproduces forward.c:367-378
 * exactly: that loop scans ids ascending and only displaces on a STRICT '>',
 * so equal probabilities keep the lower id first.
 *
 * The warp never materialises the 256-long probability vector, and the ORDER
 * of the selection is taken on the normalised probability p = exp(l-mx)/S, not
 * on the raw exp(l-mx) -- see the comment inside route_topk_kernel: ranking is
 * invariant to the common factor analytically but not in fp32, and the CPU
 * oracle ranks the normalised value.
 */
__global__ void route_topk_kernel_ref(const float *__restrict__ logits, int ne, int k,
                                      int32_t *__restrict__ idx,
                                      float   *__restrict__ wsel)
{
    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;

    /* max over ALL ne experts (a stable softmax needs the global max) */
    float mx = MOE_NEG_BIG;
    for (int e = lane; e < ne; e += 32) mx = fmaxf(mx, logits[e]);
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(full, mx, off));

    /* The softmax denominator over ALL ne experts is needed BEFORE selection:
     * forward.c (and llama.cpp) rank the NORMALISED probabilities, while this
     * kernel would naturally rank exp(l-mx).  Ranking is invariant to a common
     * positive factor analytically, but not in fp32: two experts whose
     * probabilities differ by less than an ulp collapse to the same float after
     * scaling, and which of them survives then depends on the tie rule.  Doing
     * the multiply makes both sides compare in the same float space; a
     * simulation of 6000 vectors (including all-equal logits and
     * tiny-probability cases) showed zero order differences only with this
     * scaling in place.  Cost: one extra expf pass over ne per token. */
    float s = 0.f;
    for (int e = lane; e < ne; e += 32) s += expf(logits[e] - mx);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(full, s, off);
    const float sinv = 1.f / (s > 0.f ? s : 1.f);

    int sel[MOE_MAX_TOPK];
    for (int i = 0; i < k; ++i) {
        float bv = MOE_NEG_BIG;
        int   bi = 0x7fffffff;
        for (int e = lane; e < ne; e += 32) {
            int taken = 0;
            for (int j = 0; j < i; ++j) if (sel[j] == e) { taken = 1; break; }
            if (taken) continue;
            const float p = expf(logits[e] - mx) * sinv;
            if (p > bv || (p == bv && e < bi)) { bv = p; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(full, bv, off);
            const int   oi = __shfl_xor_sync(full, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel[i] = bi;                       /* warp-uniform after the butterfly */
    }

    /* weights, lane 0, in exactly the order forward.c uses:
     *   p_i  = exp(l_i - mx)                 (fp32)
     *   S    = sum_e p_e                     (double)   -> inv = 1/S (fp32)
     *   w_i  = p_i * inv                     (fp32; == the normalised prob)
     *   W    = sum_i w_i                     (double)
     *   W    = max(W, 2^-14)
     *   w_i *= 1/W                           (fp32)
     */
    if (lane == 0) {
        double stot = 0.0;
        for (int e = 0; e < ne; ++e) stot += (double)expf(logits[e] - mx);
        const float sinv = (float)(1.0 / (stot > 0.0 ? stot : 1.0));
        double wsum = 0.0;
        for (int i = 0; i < k; ++i) {
            wsel[i] = expf(logits[sel[i]] - mx) * sinv;
            wsum += (double)wsel[i];
        }
        if (wsum < (double)MOE_RENORM_CLAMP) wsum = (double)MOE_RENORM_CLAMP;
        const float inv = (float)(1.0 / wsum);
        for (int i = 0; i < k; ++i) {
            wsel[i] *= inv;
            idx[i] = sel[i];
        }
    }
}

/* ------------------------------------------------------ G14 fast selection --
 * WHY: this kernel measured 61.34 us per layer on real router logits -- 75% of
 * the whole `moe_route` device time -- while the 2 MB router GEMV that feeds it
 * takes 6.6 us.  It is ONE warp, so it has no latency hiding at all, and its
 * original form
 *   - recomputes expf(logits[e] - mx) INSIDE the k-pass selection loop, i.e.
 *     k * ne/32 = 64 expf per lane instead of ne/32 = 8,
 *   - keeps `int sel[MOE_MAX_TOPK]` in LOCAL MEMORY (it is dynamically indexed
 *     by the `for j < i` exclusion scan), so every exclusion test is an L1/L2
 *     round trip,
 *   - repeats that scan O(k^2/2 * ne/32) times.
 *
 * THE ONE THING THIS MAY NOT CHANGE IS THE RESULT.  `wsel` is a HARD bit-exact
 * gate (it feeds wacc, and 32/32 gen_ids depends on it), so this is not "a
 * numerically equivalent rewrite" -- it is the same arithmetic, executed the
 * same way, with only the redundancy removed:
 *
 *   pe[e] = expf(logits[e] - mx)   computed ONCE per expert, in parallel, into
 *                                  shared memory.  expf is deterministic and
 *                                  the argument is unchanged, so pe[e] IS the
 *                                  float the old code recomputed each pass.
 *   s                              still summed per lane in the SAME order
 *                                  (e = lane, lane+32, ...) then butterfly:
 *                                  identical bits, so the selection's `sinv`
 *                                  is identical, so the RANKING (and therefore
 *                                  every tie-break) is identical.
 *   p = pe[e] * sinv               == expf(logits[e]-mx) * sinv, bit for bit.
 *   stot                           still lane 0, still (double), still
 *                                  ASCENDING e from 0 to ne-1 -- the order the
 *                                  CPU oracle uses.  Only the expf calls moved
 *                                  out; the adds did not move at all.
 *   wsum, inv, clamp, wsel[i]*=inv  untouched, still lane 0, still ascending i.
 *
 * The exclusion set moves from a local array scanned per candidate to a shared
 * BYTE FLAG written after each pass, which removes both the local-memory
 * traffic and the O(i) scan without reordering anything: `taken[e]` is exactly
 * `sel[j] == e for some j < i`.
 *
 * Fallback: `route_topk_kernel_ref` above is the original, kept verbatim so the
 * self-check (g14_selftest.cu) can demand memcmp(idx)==0 && memcmp(wsel)==0,
 * and ORNITH_TOPK_FAST=0 selects it at run time.
 */
#define TOPK_FAST_MAX_NE 8192

__global__ void route_topk_kernel_fast(const float *__restrict__ logits, int ne, int k,
                                       int32_t *__restrict__ idx,
                                       float   *__restrict__ wsel)
{
    extern __shared__ float sm[];
    float         *pe    = sm;                                    /* [ne]      */
    unsigned char *taken = (unsigned char *)(sm + ne);             /* [ne]      */
    int           *sel   = (int *)(taken + (((size_t)ne + 3) & ~(size_t)3));

    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;

    /* max over ALL ne experts -- same pass, same order as before */
    float mx = MOE_NEG_BIG;
    for (int e = lane; e < ne; e += 32) mx = fmaxf(mx, logits[e]);
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(full, mx, off));

    /* the ONE expf per expert, in parallel */
    for (int e = lane; e < ne; e += 32) pe[e] = expf(logits[e] - mx);
    for (int e = lane; e < ne; e += 32) taken[e] = 0;
    __syncwarp();

    /* softmax denominator, same per-lane order + butterfly as the original */
    float s = 0.f;
    for (int e = lane; e < ne; e += 32) s += pe[e];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(full, s, off);
    const float sinv = 1.f / (s > 0.f ? s : 1.f);

    for (int i = 0; i < k; ++i) {
        float bv = MOE_NEG_BIG;
        int   bi = 0x7fffffff;
        for (int e = lane; e < ne; e += 32) {
            if (taken[e]) continue;
            const float p = pe[e] * sinv;
            if (p > bv || (p == bv && e < bi)) { bv = p; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(full, bv, off);
            const int   oi = __shfl_xor_sync(full, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        /* one writer, then a warp barrier: 32 threads storing the same value
         * into the same shared word is a data race even when the value agrees,
         * so lane 0 owns both the store and the exclusion flag. */
        if (lane == 0) {
            sel[i] = bi;                  /* warp-uniform after the butterfly */
            if (bi >= 0 && bi < ne) taken[bi] = 1;
        }
        __syncwarp();
    }

    if (lane == 0) {
        double stot = 0.0;
        for (int e = 0; e < ne; ++e) stot += (double)pe[e];
        const float sinv0 = (float)(1.0 / (stot > 0.0 ? stot : 1.0));
        double wsum = 0.0;
        for (int i = 0; i < k; ++i) {
            wsel[i] = pe[sel[i]] * sinv0;
            wsum += (double)wsel[i];
        }
        if (wsum < (double)MOE_RENORM_CLAMP) wsum = (double)MOE_RENORM_CLAMP;
        const float inv = (float)(1.0 / wsum);
        for (int i = 0; i < k; ++i) {
            wsel[i] *= inv;
            idx[i] = sel[i];
        }
    }
}

/* ------------------------------------------------------ G47 parallel top-k --
 * WHY: `route_topk_kernel_fast` above is still ONE block of ONE warp, so the
 * whole 256-expert selection runs on 32 lanes of ONE SM of 56, and the two-card
 * account bills it 1.24 / 1.13 ms per token (the single largest piece of MoE
 * that is not an expert GEMV).  This version does the same arithmetic over
 * 9 warps (288 threads) of one block:
 *
 *   warp 0..7   32 experts each; each warp sorts its own 32 (p, id) pairs with a
 *               15-stage bitonic network on the SAME total order (p desc, id asc)
 *               and hands its best k to shared memory.  The global top-k is
 *               contained in the union of the 8 local top-k lists (at most k
 *               winners can come from one chunk), and the order is a strict
 *               total order over distinct ids, so the union merge is exact.
 *   warp 0      k-way merge of the 8 sorted lists: k passes of an 8-lane argmax,
 *               each pass promoting the head of the list that won.
 *   warp 8 l.0  `stot`, the double-precision softmax denominator.  It depends
 *               ONLY on pe[], never on the selection, so running it in its own
 *               warp overlaps it with the selection instead of serialising it.
 *
 * WHAT MAY NOT MOVE, and why it does not:
 *   mx    a max -- fmaxf is exact and max is associative/commutative, so a block
 *         tree gives the same bits as the old warp butterfly.
 *   pe[e] expf(logits[e]-mx), one per thread instead of 8 serial ones per lane:
 *         same argument, same deterministic function, same bits.
 *   s     the fp32 softmax denominator IS order-sensitive, and `sinv` derived
 *         from it feeds the rounded product p = pe[e]*sinv that is compared.
 *         So s is still computed by ONE warp (warp 0 / lanes 0..31) in the
 *         ORIGINAL order -- lane l adds pe[l], pe[l+32], ... then the
 *         16,8,4,2,1 butterfly -- and NO other warp contributes to it.  Same
 *         bits -> same sinv -> same p -> same ranking AND same tie-breaks.
 *         The selection that p drives is a max under a strict total order, which
 *         is associative, so IT may be reorganised freely; the sum may not.
 *   tail  stot / wsum / clamp / wsel / idx: unchanged, still one thread, still
 *         ascending e then ascending i, so `wsel` keeps its bits bit for bit.
 *   tie   the comparator is the old one literally: p > bv, or p == bv and a
 *         LOWER id wins.  `topk_better` is that expression and nothing else, so
 *         an all-equal logit vector still selects 0,1,2,...,k-1.
 */
#define TOPK_PAR_NE_MAX   256                          /* 8 warps x 32 experts  */
#define TOPK_PAR_NWARP    8
#define TOPK_PAR_NTHREAD  (TOPK_PAR_NWARP * 32)        /* 256 worker threads    */
#define TOPK_PAR_NTHREADS (TOPK_PAR_NTHREAD + 32)      /* + the reduction warp  */

__device__ __forceinline__ bool topk_better(float av, int ai, float bv, int bi)
{
    return (av > bv) || (av == bv && ai < bi);
}

/* G48: the body of the G47 kernel, lifted into a __device__ function so the
 * fused route_mv+top-k kernels can run THE SAME code on THEIR shared memory
 * instead of a second copy of the arithmetic.  `route_topk_kernel_par` below is
 * a thin wrapper: same launch config, same shared-memory layout, same
 * statement order, so its bits are unchanged (verified by the G47 routedump,
 * which is byte-for-byte comparable to the pre-G48 dump).
 *
 * `nwarp` is the number of warps that may hold a partial max: TOPK_PAR_NTHREADS
 * /32 (== 9) for the standalone kernel, 32 for one-block fused.  Extra warps
 * only ever contribute MOE_NEG_BIG, so the max is the same value; fmaxf is
 * exact, so this cannot move a bit.
 *
 * Every thread of the block MUST reach every __syncthreads() below: callers
 * with more than TOPK_PAR_NTHREADS threads leave the extra warps idle (they
 * fall through the tid/warp guards) instead of returning early. */
__device__ __forceinline__ void topk_par_body(const float *__restrict__ logits, int ne, int k,
                                              int32_t *__restrict__ idx,
                                              float   *__restrict__ wsel,
                                              float *pe, float *cval, int *cidx, int *sel,
                                              float *wmx, float *psmx, float *pssinv)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned full = 0xffffffffu;
    const int nwarp = ((int)blockDim.x + 31) >> 5;

    /* ---- 1. global max (order-free) ------------------------------------- */
    const float xv = (tid < ne) ? logits[tid] : MOE_NEG_BIG;
    float x = xv;
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(full, x, off));
    if (lane == 0) wmx[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = (lane < nwarp) ? wmx[lane] : MOE_NEG_BIG;
        for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(full, x, off));
        if (lane == 0) *psmx = x;
    }
    __syncthreads();
    const float mx = *psmx;

    /* ---- 2. the ONE expf per expert, in parallel ------------------------ */
    float pmin = MOE_NEG_BIG;
    if (tid < ne) { pmin = expf(xv - mx); pe[tid] = pmin; }
    __syncthreads();

    /* ---- 3. ranking normaliser s (warp 0, ORIGINAL order) + stot (warp 8) */
    float sinv0 = 1.f;
    if (warp == 0) {
        float s = 0.f;
        for (int e = lane; e < ne; e += 32) s += pe[e];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(full, s, off);
        if (lane == 0) *pssinv = 1.f / (s > 0.f ? s : 1.f);
    } else if (warp == TOPK_PAR_NWARP) {
        if (lane == 0) {
            double stot = 0.0;
            for (int e = 0; e < ne; ++e) stot += (double)pe[e];
            sinv0 = (float)(1.0 / (stot > 0.0 ? stot : 1.0));
        }
    }
    __syncthreads();
    const float sinv = *pssinv;

    /* ---- 4. local top-k per warp: bitonic sort of 32 on (p desc, id asc) - */
    if (warp < TOPK_PAR_NWARP) {
        const int e0 = warp * 32 + lane;
        float v  = (e0 < ne) ? (pmin * sinv) : MOE_NEG_BIG;
        int   vi = (e0 < ne) ? e0 : 0x7fffffff;
        for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dirDesc = ((lane & sz) == 0);
            for (int st = sz >> 1; st > 0; st >>= 1) {
                const float ov = __shfl_xor_sync(full, v, st);
                const int   oi = __shfl_xor_sync(full, vi, st);
                /* this lane keeps the greater element iff it sits on the side
                 * that the block direction fills with the greater one */
                const bool takeGreater = (((lane & st) == 0) == dirDesc);
                const bool keep_mine   = takeGreater ? topk_better(v, vi, ov, oi)
                                                     : topk_better(ov, oi, v, vi);
                if (!keep_mine) { v = ov; vi = oi; }
            }
        }
        if (lane < k) { cval[warp * k + lane] = v; cidx[warp * k + lane] = vi; }
    }
    __syncthreads();

    /* ---- 5. k-way merge of the 8 sorted lists (warp 0) ------------------ */
    if (warp == 0) {
        float cv = MOE_NEG_BIG;
        int   ci = 0x7fffffff;
        int   ptr = 0;
        if (lane < TOPK_PAR_NWARP) { cv = cval[lane * k]; ci = cidx[lane * k]; ptr = 1; }
        for (int i = 0; i < k; ++i) {
            float bv = cv;
            int   bi = ci;
            for (int off = TOPK_PAR_NWARP >> 1; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(full, bv, off);
                const int   oi = __shfl_xor_sync(full, bi, off);
                if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) sel[i] = bi;
            if (lane < TOPK_PAR_NWARP && ci == bi) {
                if (ptr < k) { cv = cval[lane * k + ptr]; ci = cidx[lane * k + ptr]; ++ptr; }
                else         { cv = MOE_NEG_BIG; ci = 0x7fffffff; }
            }
        }
    }
    __syncthreads();

    /* ---- 6. tail: bit-identical to route_topk_kernel_fast's --------------- */
    if (tid == TOPK_PAR_NTHREAD) {
        double wsum = 0.0;
        for (int i = 0; i < k; ++i) {
            wsel[i] = pe[sel[i]] * sinv0;
            wsum += (double)wsel[i];
        }
        if (wsum < (double)MOE_RENORM_CLAMP) wsum = (double)MOE_RENORM_CLAMP;
        const float inv = (float)(1.0 / wsum);
        for (int i = 0; i < k; ++i) {
            wsel[i] *= inv;
            idx[i] = sel[i];
        }
    }
}

__global__ void route_topk_kernel_par(const float *__restrict__ logits, int ne, int k,
                                      int32_t *__restrict__ idx,
                                      float   *__restrict__ wsel)
{
    extern __shared__ float sm[];
    float *pe   = sm;                                          /* [ne]        */
    float *cval = pe + ne;                                     /* [NW*k]      */
    int   *cidx = (int *)(cval + TOPK_PAR_NWARP * k);           /* [NW*k]      */
    int   *sel  = cidx + TOPK_PAR_NWARP * k;                    /* [k]         */
    __shared__ float wmx[TOPK_PAR_NTHREADS / 32 + 1];           /* per-warp max */
    __shared__ float smx;
    __shared__ float ssinv;

    topk_par_body(logits, ne, k, idx, wsel, pe, cval, cidx, sel, wmx, &smx, &ssinv);
}

/* ================================================ G48: fused route_mv+topk ==
 * WHY: G47's diagnosis is that `route_mv -> topk -> dispatch -> expert GEMV` is
 * a serial chain and that the top-k's cost is a 14-19 us STARTUP/DEPENDENCY
 * floor, not its arithmetic: G47 already took the selection maths from ~14 us
 * to ~5 us (9 warps of one block) and the per-call bill did not move (med
 * 0.019 ms/call, 40 layers -> 0.76 ms/token).  An empty kernel launch on this
 * machine is 1.86 us (G46), so the floor is the off-chip round trip of
 * `logits -> launch -> topk`, i.e. what a second launch costs.
 *
 * THE FIX: do the top-k at the END of the GEMV kernel that produces `logits`,
 * so the 256 router logits never leave the SM un-consumed and one launch per
 * layer disappears.  Both variants below keep `orn_matvec_f32`'s chosen shape
 * (f32_matvec_sk_kernel<WPB=8>: one block per row, WPB warps splitting ncols
 * into WPB CONTIGUOUS float4 chunks, 32-lane shfl tree, then the same 8-way
 * tree over the warp partials) EXACTLY, so `logits` is bit-identical to the
 * G14..G47 path and therefore so are idx/wsel.  Neither kernel touches
 * matvec.cu; the router GEMV is simply re-stated with the same division.
 *
 *   variant 1 (ORNITH_ROUTE_FUSE=1)  grid 1 x 1024 threads.  Rows go in waves
 *       of 4 (32 warps / 8 warps per row), so each row keeps its 8-warp
 *       chunking.  One SM has to read the whole 2 MB of router weights, which
 *       is the whole risk: measured below against the 256-block shape.
 *   variant 2 (ORNITH_ROUTE_FUSE=2)  grid nrows x 288 threads, i.e. the same
 *       256 blocks the sk kernel uses, warp 8 idle during the GEMV.  The block
 *       that finishes LAST (atomic ticket, no waiting, so no deadlock and no
 *       residency requirement) runs the top-k in the same launch.
 *
 * ORNITH_ROUTE_FUSE=0 (default) keeps the two-launch path byte for byte. */
#define RTF_MAX_NE 256                          /* 8 warps x 32 experts    */
#define RTF_WPB    8                            /* warps per row == sk WPB */
#define RTF_SBUF   (RTF_MAX_NE + 2 * TOPK_PAR_NWARP * MOE_MAX_TOPK + MOE_MAX_TOPK)

/* variant 2's arrival ticket.  One __device__ int per device context, so the
 * two cards do not share it; the last block clears it again before it leaves,
 * which keeps the "starts at 0" invariant without a memset per launch. */
__device__ int g_rt_ticket = 0;

/* Per-row GEMV, identical arithmetic and identical per-warp chunk to
 * f32_matvec_sk_kernel<RTF_WPB>.  `cw` is the warp's index INSIDE its row. */
__device__ __forceinline__ float rtf_row_dot(const float *__restrict__ W,
                                             const float4 *__restrict__ x4,
                                             int row, int ncols, int n4, int per,
                                             int cw, int lane)
{
    const float4 *w4 = reinterpret_cast<const float4 *>(W + (size_t)row * (size_t)ncols);
    const int i0 = cw * per;
    int       i1 = i0 + per;
    if (i1 > n4) i1 = n4;
    float acc = 0.f;
    for (int i = i0 + lane; i < i1; i += 32) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;                    /* lane 0 holds the warp partial */
}

/* The 8-way tree over warp partials, exactly as the sk kernel does it. */
__device__ __forceinline__ float rtf_row_tree(const float *red, int base, int lane)
{
    float a = (lane < RTF_WPB) ? red[base + lane] : 0.f;
#pragma unroll
    for (int off = RTF_WPB / 2; off > 0; off >>= 1)
        a += __shfl_down_sync(0xffffffffu, a, off);
    return a;                      /* lane 0 holds the row value */
}

__global__ __launch_bounds__(1024, 1)
void route_mv_topk_fused1_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ logits, int nrows, int ncols,
                                 int k, int32_t *__restrict__ idx, float *__restrict__ wsel)
{
    __shared__ float sbuf[RTF_SBUF];
    __shared__ float red[32];
    __shared__ float wmx[33];
    __shared__ float smx;
    __shared__ float ssinv;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rw   = warp & (RTF_WPB - 1);     /* warp within its row  */
    const int rq   = warp >> 3;                /* row slot 0..3        */
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int n4  = ncols >> 2;
    const int per = (n4 + RTF_WPB - 1) / RTF_WPB;

    for (int row = rq; row < nrows; row += 4) {
        const float acc = rtf_row_dot(W, x4, row, ncols, n4, per, rw, lane);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (rw == 0) {
            const float a = rtf_row_tree(red, warp, lane);
            if (lane == 0) logits[row] = a;
        }
        __syncthreads();
    }
    /* the block's own writes are visible to it after the barrier */
    float *pe   = sbuf;
    float *cval = pe + nrows;
    int   *cidx = (int *)(cval + TOPK_PAR_NWARP * k);
    int   *sel  = cidx + TOPK_PAR_NWARP * k;
    topk_par_body(logits, nrows, k, idx, wsel, pe, cval, cidx, sel, wmx, &smx, &ssinv);
}

__global__ __launch_bounds__(TOPK_PAR_NTHREADS, 4)
void route_mv_topk_fused2_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ logits, int nrows, int ncols,
                                 int k, int32_t *__restrict__ idx, float *__restrict__ wsel)
{
    __shared__ float sbuf[RTF_SBUF];
    __shared__ float red[32];
    __shared__ float lgsh[RTF_MAX_NE];
    __shared__ float wmx[33];
    __shared__ float smx;
    __shared__ float ssinv;
    __shared__ int   slast;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row  = blockIdx.x;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const int n4  = ncols >> 2;
    const int per = (n4 + RTF_WPB - 1) / RTF_WPB;

    if (warp < RTF_WPB) {
        const float acc = rtf_row_dot(W, x4, row, ncols, n4, per, warp, lane);
        if (lane == 0) red[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        const float a = rtf_row_tree(red, 0, lane);
        if (lane == 0) logits[row] = a;
    }

    /* Publish this row, then claim a ticket.  Only the block that takes the
     * last ticket continues, so nothing ever waits on another block. */
    __threadfence();
    if (tid == 0) {
        const int t = atomicAdd(&g_rt_ticket, 1);
        slast = (t == (int)gridDim.x - 1) ? 1 : 0;
        if (slast) g_rt_ticket = 0;            /* leave it ready for the next launch */
    }
    __syncthreads();
    if (!slast) return;
    __threadfence();                           /* acquire the other blocks' rows */

    /* The other blocks' stores are in L2, not necessarily in this SM's L1, so
     * the logits are pulled once with volatile loads into shared and the body
     * then reads them exactly once each, as it always did. */
    if (tid < nrows) lgsh[tid] = *(volatile const float *)&logits[tid];
    __syncthreads();

    float *pe   = sbuf;
    float *cval = pe + nrows;
    int   *cidx = (int *)(cval + TOPK_PAR_NWARP * k);
    int   *sel  = cidx + TOPK_PAR_NWARP * k;
    topk_par_body(lgsh, nrows, k, idx, wsel, pe, cval, cidx, sel, wmx, &smx, &ssinv);
}

static int topk_fast_on(void)
{
    static int st = -1;
    if (st < 0) {
        const char *e = getenv("ORNITH_TOPK_FAST");
        st = (e && e[0] == '0') ? 0 : 1;
    }
    return st;
}

extern "C" int orn_topk_fast_on(void) { return topk_fast_on(); }

/* G47: ORNITH_TOPK_PAR=0 falls back to the G14 one-warp `_fast` kernel (same
 * bits, more time); unset/1 uses the parallel kernel. */
static int topk_par_on(void)
{
    static int st = -1;
    if (st < 0) {
        const char *e = getenv("ORNITH_TOPK_PAR");
        st = (e && e[0] == '0') ? 0 : 1;
    }
    return st;
}

extern "C" int orn_topk_par_on(void) { return topk_par_on(); }

/* G47 evidence path: ORNITH_G47_ROUTEDUMP=<file> appends one line per call
 * (ordinal, k ids, k weights as raw hex) so two runs -- one with the original
 * kernel (ORNITH_TOPK_FAST=0) and one with the new one -- can be compared byte
 * for byte, layer by layer and token by token, with cmp(1).  Off by default and
 * it adds a blocking D2H per call, so it is a dump run, never a timing run. */
static void topk_dump(const int32_t *idx, const float *wsel, int k)
{
    static FILE *fp = (FILE *)(-1);
    static unsigned long ord = 0;
    if (k < 1 || k > MOE_MAX_TOPK) return;
    if (fp == (FILE *)(-1)) {
        fp = NULL;
        const char *p = getenv("ORNITH_G47_ROUTEDUMP");
        if (p && p[0]) { fp = fopen(p, "w"); if (fp) setvbuf(fp, NULL, _IOLBF, 0); }
    }
    if (fp == NULL) return;
    int32_t hi[MOE_MAX_TOPK];
    float   hw[MOE_MAX_TOPK];
    if (cudaMemcpy(hi, idx,  sizeof(int32_t) * k, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (cudaMemcpy(hw, wsel, sizeof(float)   * k, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    fprintf(fp, "%06lu", ord++);
    for (int i = 0; i < k; ++i) fprintf(fp, " %d", (int)hi[i]);
    for (int i = 0; i < k; ++i) {
        unsigned u;
        memcpy(&u, &hw[i], sizeof(u));
        fprintf(fp, " %08x", u);
    }
    fprintf(fp, "\n");
}

/* ---- G47 tie-break / bit-exactness self-test (ORNITH_G47_SELFTEST=1) -------
 * Runs the ORIGINAL kernel and the parallel kernel on constructed logit
 * vectors and memcmp()s idx and wsel.  The all-equal and tie-crossing-k cases
 * are the point: the old rule is "strict > while scanning ids ascending", i.e.
 * a tie keeps the LOWER id, and a rewrite that uses >= or a value-only sort
 * silently selects different experts.  Needs a GPU; runs in-process on the
 * first routing call so the evidence comes from the shipped binary. */
extern "C" int orn_topk_selftest(void)
{
    const int ne = TOPK_PAR_NE_MAX, k = 8;
    float  *d_log = NULL;
    int32_t *d_i0 = NULL, *d_i1 = NULL;
    float   *d_w0 = NULL, *d_w1 = NULL;
    float   h_log[TOPK_PAR_NE_MAX];
    int32_t h_i0[MOE_MAX_TOPK], h_i1[MOE_MAX_TOPK];
    float   h_w0[MOE_MAX_TOPK], h_w1[MOE_MAX_TOPK];
    int cases = 0, bad = 0;

    if (cudaMalloc((void **)&d_log, sizeof(float) * ne) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&d_i0, sizeof(int32_t) * MOE_MAX_TOPK) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&d_i1, sizeof(int32_t) * MOE_MAX_TOPK) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&d_w0, sizeof(float) * MOE_MAX_TOPK) != cudaSuccess) return -1;
    if (cudaMalloc((void **)&d_w1, sizeof(float) * MOE_MAX_TOPK) != cudaSuccess) return -1;

    const int sh_par = ne * (int)sizeof(float) + TOPK_PAR_NWARP * k * (int)sizeof(float)
                     + TOPK_PAR_NWARP * k * (int)sizeof(int) + k * (int)sizeof(int) + 16;
    const int sh_fast = ne * (int)sizeof(float) + ((ne + 3) & ~3) + k * (int)sizeof(int);

    for (int c = 0; c < 12; ++c) {
        unsigned seed = 1234567u + (unsigned)c * 7919u;
        for (int e = 0; e < ne; ++e) {
            float v;
            switch (c) {
            case 0:  v = 0.0f; break;                        /* all equal        */
            case 1:  v = 3.25f; break;                       /* all equal, != 0  */
            case 2:  v = 100.0f; break;                      /* all equal, huge  */
            case 3:  v = (e < 20) ? 1.0f : 0.0f; break;      /* tie across k=8   */
            case 4:  v = (e >= 128) ? 1.0f : 2.0f; break;    /* tie across chunk */
            case 5:  v = (float)e * 1e-3f; break;            /* ramp up          */
            case 6:  v = -(float)e * 1e-3f; break;           /* ramp down        */
            case 7:  v = 1.0f + 1e-7f * (float)(e % 2); break;  /* ulp ties      */
            case 8:  v = 5.0f + 1e-7f * (float)(e % 3); break;  /* collapse ties */
            case 9:  seed = seed * 1103515245u + 12345u;
                     v = (float)((seed >> 16) & 7u) * 0.5f; break; /* coarse ties */
            case 10: v = (e == 77) ? 30.0f : 0.0f; break;    /* single spike     */
            default: seed = seed * 1103515245u + 12345u;
                     v = -20.0f + 40.0f * (float)((seed >> 16) & 0xffffu) / 65535.0f;
                     break;                                   /* random           */
            }
            h_log[e] = v;
        }
        if (cudaMemcpy(d_log, h_log, sizeof(float) * ne, cudaMemcpyHostToDevice) != cudaSuccess) return -1;

        /* reference (the original kernel) -> i0/w0 */
        route_topk_kernel_ref<<<1, 32>>>(d_log, ne, k, d_i0, d_w0);
        /* the G14 one-warp fast kernel -> i1/w1, compared too: if it ever
         * disagreed with ref the par comparison below would be meaningless */
        route_topk_kernel_fast<<<1, 32, (size_t)sh_fast>>>(d_log, ne, k, d_i1, d_w1);
        if (cudaDeviceSynchronize() != cudaSuccess) return -1;
        cudaMemcpy(h_i0, d_i0, sizeof(int32_t) * k, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w0, d_w0, sizeof(float) * k, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_i1, d_i1, sizeof(int32_t) * k, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w1, d_w1, sizeof(float) * k, cudaMemcpyDeviceToHost);
        if (memcmp(h_i0, h_i1, sizeof(int32_t) * k) != 0 ||
            memcmp(h_w0, h_w1, sizeof(float) * k) != 0) {
            ++cases;
            ++bad;
            printf("TOPK_SELFTEST|case=%d|status=FAIL_STAGE=g14_fast_vs_ref\n", c);
            fflush(stdout);
        }
        /* the G47 parallel kernel -> i1/w1 */
        route_topk_kernel_par<<<1, TOPK_PAR_NTHREADS, (size_t)sh_par>>>(d_log, ne, k, d_i1, d_w1);
        if (cudaDeviceSynchronize() != cudaSuccess) return -1;
        cudaMemcpy(h_i1, d_i1, sizeof(int32_t) * k, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w1, d_w1, sizeof(float) * k, cudaMemcpyDeviceToHost);

        const int di = memcmp(h_i0, h_i1, sizeof(int32_t) * k);
        const int dw = memcmp(h_w0, h_w1, sizeof(float) * k);
        ++cases;
        if (di != 0 || dw != 0) {
            ++bad;
            printf("TOPK_SELFTEST|case=%d|status=FAIL|memcmp_idx=%d|memcmp_wsel=%d|"
                   "idx_ref=", c, di, dw);
            for (int i = 0; i < k; ++i) printf("%d%s", (int)h_i0[i], i + 1 < k ? "," : "");
            printf("|idx_par=");
            for (int i = 0; i < k; ++i) printf("%d%s", (int)h_i1[i], i + 1 < k ? "," : "");
            printf("\n");
        } else {
            printf("TOPK_SELFTEST|case=%d|status=PASS|idx=", c);
            for (int i = 0; i < k; ++i) printf("%d%s", (int)h_i0[i], i + 1 < k ? "," : "");
            printf("\n");
        }
        fflush(stdout);
    }

    cudaFree(d_log); cudaFree(d_i0); cudaFree(d_i1); cudaFree(d_w0); cudaFree(d_w1);
    printf("TOPK_SELFTEST|summary|cases=%d|bad=%d|status=%s\n", cases, bad,
           bad == 0 ? "PASS" : "FAIL");
    fflush(stdout);
    return bad == 0 ? 0 : -1;
}

/* The single place that decides which selection kernel runs. */
static void route_topk_launch(const float *logits, int ne, int k,
                              int32_t *idx, float *wsel)
{
    {
        static int st = -1;
        if (st < 0) {
            st = 1;
            const char *e = getenv("ORNITH_G47_SELFTEST");
            if (e && e[0] == '1') orn_topk_selftest();
        }
    }
    if (topk_fast_on()) {
        if (topk_par_on() && ne > 0 && ne <= TOPK_PAR_NE_MAX && k > 0 &&
            k <= MOE_MAX_TOPK) {
            const int sh = ne * (int)sizeof(float)
                         + TOPK_PAR_NWARP * k * (int)sizeof(float)
                         + TOPK_PAR_NWARP * k * (int)sizeof(int)
                         + k * (int)sizeof(int) + 16;
            if (sh <= 46 * 1024) {
                route_topk_kernel_par<<<1, TOPK_PAR_NTHREADS, (size_t)sh>>>(logits, ne, k, idx, wsel);
                topk_dump(idx, wsel, k);
                return;
            }
        }
        const int shmem = ne * (int)sizeof(float) + ((ne + 3) & ~3) + k * (int)sizeof(int);
        if (ne > 0 && ne <= TOPK_FAST_MAX_NE && shmem <= 46 * 1024) {
            route_topk_kernel_fast<<<1, 32, (size_t)shmem>>>(logits, ne, k, idx, wsel);
            topk_dump(idx, wsel, k);
            return;
        }
    }
    route_topk_kernel_ref<<<1, 32>>>(logits, ne, k, idx, wsel);
    topk_dump(idx, wsel, k);
}

/* original kernel only -- for the bit-exactness self-check */
extern "C" void orn_route_topk_ref(const float *logits, int ne, int k,
                                   int32_t *idx, float *wsel)
{
    route_topk_kernel_ref<<<1, 32>>>(logits, ne, k, idx, wsel);
}

/* Shared-expert gate: sg = sigmoid(x . g),  g = ffn_gate_inp_shexp [n_embd] F32.
 * One block; fp32 warp partial sums, then a shared-memory block reduction. */
__global__ void moe_dot_sigmoid_kernel(const float *__restrict__ x,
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
        if (lane == 0) out[0] = moe_sigmoid(a);
    }
}

/* out[j] += w * add[j]   (w read from device memory: for the experts it is
 * &wsel[i], for the shared expert it is the sigmoid scalar, so one kernel
 * serves both and the accumulation order matches forward.c:395 / :408). */
__global__ void moe_wacc_kernel(float *__restrict__ out, const float *__restrict__ add,
                                const float *__restrict__ wptr, int n)
{
    const float w = wptr[0];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        out[i] = fmaf(w, add[i], out[i]);
}

/* ================================================== narrow Q4_K GEMV (NB<8) ==
 * fallback, unused when nb == 16 (and the other native NB) are available --
 * KEEP IT.  G1-FIX repaired matvec.cu (the prologue no longer assumes 8 blocks
 * and NB = 16 is instantiated), so gemv_typed() now sends every Q4_K width of
 * this layer through orn_matvec_q4k and nothing in the forward pass reaches this
 * kernel.  It stays as the escape hatch for a g4 regression: put the old
 * condition back in gemv_typed() and this path returns in one line.
 *
 * WHY IT EXISTED: orn_matvec_q4k() in matvec.cu used to be correct only for
 * ncols == 2048.  Its prologue decoded the 6-bit scales with
 *     const int b = lane >> 2;             (matvec.cu -- a hard 0..7)
 *     const uint4 h = *(rp[r] + b);        (reads block b of an NB-block row)
 *     stab[warp][r][b][lane & 3] = ...;    (3rd dimension of stab is NB)
 * i.e. it ALWAYS touched 8 blocks per row, in global memory and in the shared
 * scale stash.  For NB < 8 that was an out-of-bounds global read (past the end
 * of the last slab, hence "an illegal memory access") plus a shared-memory
 * overflow.  Only NB = 8 was ever exercised by G1 (token_embd / output, both
 * 2048 wide).
 *
 * MoE needs 512-wide Q4_K: ffn_down_exps (and ffn_down_shexp) are Q4_K on 20 of
 * the 41 layers -- 5,6,8,9,11,12,14,15,17,18,20,21,23,24,26,27,29,30,32,33 --
 * and Q6_K on the other 21.  Measured with the host probe
 * engine/tests/g4_moe_types.c.  Layers 0-4 all have a Q6_K down, so the first
 * Q4_K down is layer 5, which is exactly where the run died.
 *
 * This kernel is correct for any NB but deliberately simple: one warp per row,
 * lane l owns byte p*32+l of group pair p, i.e. 2 weights per pair and 8 per
 * block.  It is slower than the W1 kernel because the 6-bit scale decode runs
 * per lane per block instead of once per (row, block) into shared memory.
 * The two paths are cross-checked by selftest g1 (matvec_q4k_nb2_vs_narrow):
 * while both exist they must agree to vec_rel < 1e-5, otherwise switching a
 * tensor from one to the other would move the numbers for no reason.
 */
#define WARPS_PER_BLOCK_MOE 8

template <int NB>
__global__ __launch_bounds__(WARPS_PER_BLOCK_MOE * 32, 2)
void q4k_matvec_narrow_kernel(const block_q4_K *__restrict__ W,
                              const float      *__restrict__ x,
                              float            *__restrict__ y,
                              int               nrows)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLOCK_MOE + warp;
    if (row >= nrows) return;

    const block_q4_K *rp = W + (size_t)row * NB;
    float acc = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        const block_q4_K *bp = rp + bb;
        const float d    = __half2float(bp->d);
        const float dmin = __half2float(bp->dmin);
        const float *xb  = x + (size_t)bb * QK_K;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            /* group pair p: groups 2p and 2p+1 share the qs byte p*32+lane */
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * p,     bp->scales, &sc0, &m0);
            get_scale_min_k4(2 * p + 1, bp->scales, &sc1, &m1);
            const uint8_t qv  = bp->qs[p * 32 + lane];
            const float   wlo = fmaf(d * (float)sc0, (float)(qv & 0x0Fu), -(dmin * (float)m0));
            const float   whi = fmaf(d * (float)sc1, (float)(qv >> 4),   -(dmin * (float)m1));
            acc = fmaf(wlo, xb[2 * p * 32 + lane], acc);
            acc = fmaf(whi, xb[(2 * p + 1) * 32 + lane], acc);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

static inline void q4k_matvec_narrow(const void *W, const float *x, float *y,
                                     int nrows, int nb)
{
    static int announced = 0;
    if (!announced) {
        printf("INFO|moe_narrow_q4k|path=narrow_kernel|reason=fallback (native Q4_K"
               " GEMV does not cover this ncols)|\n");
        fflush(stdout);
        announced = 1;
    }
    const block_q4_K *Wk = reinterpret_cast<const block_q4_K *>(W);
    const int grid = (nrows + WARPS_PER_BLOCK_MOE - 1) / WARPS_PER_BLOCK_MOE;
    const dim3 blk(WARPS_PER_BLOCK_MOE * 32);
    switch (nb) {
        case 1: q4k_matvec_narrow_kernel<1><<<grid, blk>>>(Wk, x, y, nrows); break;
        case 2: q4k_matvec_narrow_kernel<2><<<grid, blk>>>(Wk, x, y, nrows); break;
        case 4: q4k_matvec_narrow_kernel<4><<<grid, blk>>>(Wk, x, y, nrows); break;
        default:
            fprintf(stderr, "moe: q4k narrow GEMV has no instantiation for ncols=%d\n",
                    nb * QK_K);
            break;
    }
}

/* Exported ONLY for the G1 selftest cross-check (matvec_q4k_nb2_vs_narrow in
 * selftest.cu): the native orn_matvec_q4k() and this narrow kernel must put the
 * same numbers on the same rows (vec_rel < 1e-5) for as long as both exist.
 * The forward pass never calls this; it goes through gemv_typed(). */
extern "C" int orn_moe_q4k_narrow_ref(const void *W, const float *x, float *y,
                                      int nrows, int nb)
{
    const block_q4_K *Wk = reinterpret_cast<const block_q4_K *>(W);
    const int grid = (nrows + WARPS_PER_BLOCK_MOE - 1) / WARPS_PER_BLOCK_MOE;
    const dim3 blk(WARPS_PER_BLOCK_MOE * 32);
    switch (nb) {
        case 1: q4k_matvec_narrow_kernel<1><<<grid, blk>>>(Wk, x, y, nrows); break;
        case 2: q4k_matvec_narrow_kernel<2><<<grid, blk>>>(Wk, x, y, nrows); break;
        case 4: q4k_matvec_narrow_kernel<4><<<grid, blk>>>(Wk, x, y, nrows); break;
        default:
            fprintf(stderr, "moe: narrow GEMV ref has no instantiation for nb=%d\n", nb);
            return -1;
    }
    return 0;
}

/* ======================================================= typed row access == */

static inline int64_t row_bytes_typed(int type, int ncols)
{
    switch (type) {
        case 0:  return (int64_t)ncols * 4;                 /* F32  */
        case 1:  return (int64_t)ncols * 2;                 /* F16  */
        case 12: return (int64_t)(ncols / QK_K) * 144;      /* Q4_K */
        case 14: return (int64_t)(ncols / QK_K) * 210;      /* Q6_K */
        default: return 0;
    }
}

/* y[nrows] = W[nrows, ncols] . x, W of the given ggml type, base pointer of the
 * whole (possibly gathered) slab.
 * G1-FIX: the native Q4_K kernel now covers nb = ncols/256 in {1,2,4,8,16}, so
 * every Q4_K width of this layer (gate/up 2048 -> nb 8, down 512 -> nb 2) goes
 * through orn_matvec_q4k, and the narrow kernel below is a fallback that no
 * tensor of this model reaches any more.  The native path is tried FIRST; only a
 * shape the native API has no instantiation for falls through to the narrow
 * kernel, so one projection has one answer. */
static inline void gemv_typed(const void *W, int type, const float *x, float *y,
                              int nrows, int ncols, int rpw)
{
    const int nbq = ncols / QK_K;
    const int q4k_native = (ncols % QK_K) == 0 &&
                           (nbq == 1 || nbq == 2 || nbq == 4 || nbq == 8 || nbq == 16);
    switch (type) {
        case 12:
            if (q4k_native) orn_matvec_q4k(W, x, y, nrows, ncols, rpw);
            else            q4k_matvec_narrow(W, x, y, nrows, ncols / QK_K);
            break;
        case 14: orn_matvec_q6k(W, x, y, nrows, ncols, rpw); break;
        case 1:  orn_matvec_f16(W, x, y, nrows, ncols); break;
        case 0:  orn_matvec_f32((const float *)W, x, y, nrows, ncols); break;
        default:
            fprintf(stderr, "moe: gemv_typed unsupported ggml type %d\n", type);
            break;
    }
}

/* base + e * rows_per_expert * row_bytes  (the gather; offset arithmetic is in
 * bytes because Q6_K rows are 420 B, not a multiple of 16) */
static inline const void *expert_slab(const void *base, int type, int e,
                                      int rows_per_expert, int ncols)
{
    const int64_t rb  = row_bytes_typed(type, ncols);
    const int64_t off = (int64_t)e * (int64_t)rows_per_expert * rb;
    return (const void *)((const char *)base + off);
}

static inline int moe_grid(int n)
{
    int g = (n + 255) / 256;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return g;
}

/* ===============================================================  public API */

extern "C" {

/* M1+M2+M3+M4 only: logits buffer (>= ne floats) is scratch, idx/wsel are the
 * top-k result on the device.  Exposed so the diagnostic double-checks the
 * routing ids against a CPU computation without running the experts. */
void orn_moe_route(const float *x, const float *gate_inp, int ne, int n_embd, int k,
                   float *logits, int32_t *idx, float *wsel);

/* The whole MoE sub-block, M1..M10.  All pointers are device pointers.
 *   scratch_a, scratch_b : >= max(n_embd, n_ff, n_ff_sh, ne) floats
 *   scratch_c            : >= n_embd floats
 *   scratch_sg           : >= 1 float   (sigmoid of the shared-expert gate)
 *   logits               : >= ne floats
 *   idx, wsel            : >= k entries
 *   out                  : n_embd floats (overwritten)
 *   expert_cap_bytes     : capacity of EACH of gate_exps / up_exps / down_exps
 *                          on the device.  Only used for a bounds check before
 *                          the launch (see expert_slab_fits below); pass the
 *                          real allocation size.  0 disables the check.
 * Buffers must be 16-byte aligned (cudaMalloc is); the GEMV kernels use float4
 * loads on x. */
void orn_moe_forward(const float *x,
                     const float *gate_inp, const float *gate_inp_shexp,
                     const void *gate_exps, int gate_exps_type,
                     const void *up_exps,   int up_exps_type,
                     const void *down_exps, int down_exps_type,
                     const void *gate_sh,   int gate_sh_type,
                     const void *up_sh,     int up_sh_type,
                     const void *down_sh,   int down_sh_type,
                     size_t expert_cap_bytes,
                     int n_embd, int n_ff, int n_ff_sh, int ne, int k, int rpw,
                     float *scratch_a, float *scratch_b, float *scratch_c,
                     float *scratch_sg, float *logits,
                     int32_t *idx, float *wsel, float *out);

} /* extern "C" */

/* Does slab e of a tensor fit inside the caller's expert buffer?  An
 * out-of-bounds slab pointer is read by the GEMV as an illegal address and
 * surfaces only as a generic async failure, so it is worth the 3 compares. */
static inline int expert_slab_fits(const void *base, int type, int e,
                                   int rows_per_expert, int ncols, size_t cap)
{
    if (cap == 0) return 1;
    const int64_t rb = row_bytes_typed(type, ncols);
    if (rb <= 0) return 0;
    const int64_t off = (int64_t)e * (int64_t)rows_per_expert * rb;
    return (size_t)(off + (int64_t)rows_per_expert * rb) <= cap;
}

/* G48: defined below; declared here so the composite can use it. */
extern "C" int orn_moe_route_fused(const float *x, const float *gate_inp, int ne,
                                   int n_embd, int k, float *logits,
                                   int32_t *idx, float *wsel);

extern "C" void orn_moe_route(const float *x, const float *gate_inp, int ne,
                              int n_embd, int k, float *logits,
                              int32_t *idx, float *wsel)
{
    if (ne <= 0 || n_embd <= 0 || k <= 0 || k > MOE_MAX_TOPK) {
        fprintf(stderr, "moe_route: bad dims ne=%d n_embd=%d k=%d\n", ne, n_embd, k);
        return;
    }
    /* G48: ORNITH_ROUTE_FUSE>0 folds M1 and M2 into one launch (same bits, see
     * route_mv_topk_fused*_kernel).  Off by default. */
    if (orn_moe_route_fused(x, gate_inp, ne, n_embd, k, logits, idx, wsel)) return;
    orn_matvec_f32(gate_inp, x, logits, ne, n_embd);   /* M1, F32 weight, no bias */
    route_topk_launch(logits, ne, k, idx, wsel);
}

/* G14: the two halves of the line above, exported separately.
 *
 * `moe_route` measured 81 us per layer on the device, and the only way to know
 * whether that is the 2 MB F32 GEMV or the single-warp top-k is to put an event
 * between them -- which is what the G14 time account does (TA_ROUTE_MV /
 * TA_ROUTE_TOPK in model_gpu2.cu).  The composite above is unchanged for every
 * other caller, and the two halves are the same two statements in the same
 * order, so splitting the window changes nothing about the computation. */
extern "C" void orn_moe_route_mv(const float *x, const float *gate_inp, int ne,
                                 int n_embd, float *logits)
{
    orn_matvec_f32(gate_inp, x, logits, ne, n_embd);   /* M1 */
}

extern "C" void orn_moe_route_topk(const float *logits, int ne, int k,
                                   int32_t *idx, float *wsel)
{
    route_topk_launch(logits, ne, k, idx, wsel);
}

/* ---- G48 fused dispatch ---------------------------------------------------- */
static int route_fuse_mode(void)
{
    static int st = -2;
    if (st == -2) {
        const char *e = getenv("ORNITH_ROUTE_FUSE");
        if (e && e[0] == '1')      st = 1;
        else if (e && e[0] == '2') st = 2;
        else                       st = 0;
    }
    return st;
}

extern "C" int orn_route_fuse_mode(void) { return route_fuse_mode(); }

/* The fused kernels restate f32_matvec_sk_kernel<WPB=8> verbatim, so they are
 * only legal where that kernel is what orn_matvec_f32 would have launched:
 * the small-row F32 path (nrows <= SMALLGEMV_MAXROWS, ncols a multiple of 4)
 * with WPB == 8, i.e. ncols/4 >= 8*32.  Anything else, or ORNITH_SMALLGEMV=0,
 * keeps the two-launch path -- never a fused kernel with a different sum.
 * orn_smallgemv_on / orn_smallgemv_rows are matvec.cu's own accessors (they are
 * reported in the startup line), so the test is the same one orn_matvec_f32
 * makes, not a second copy of it. */
extern "C" int orn_smallgemv_on(void);
extern "C" int orn_smallgemv_rows(void);

static int route_fused_ok(int ne, int n_embd, int k)
{
    if (route_fuse_mode() == 0) return 0;
    if (ne <= 0 || ne > RTF_MAX_NE) return 0;            /* pe[] and logits fit shared */
    if (k <= 0 || k > MOE_MAX_TOPK) return 0;
    if (n_embd <= 0 || (n_embd & 3) != 0) return 0;
    if ((n_embd >> 2) < RTF_WPB * 32) return 0;
    if (orn_smallgemv_on() == 0 || ne > orn_smallgemv_rows()) return 0;
    if (!topk_fast_on() || !topk_par_on()) return 0;      /* the tail is the par tail */
    return 1;
}

/* One launch instead of two.  Returns 1 if the fused kernel ran, 0 if the
 * caller must fall back to route_mv + route_topk. */
extern "C" int orn_moe_route_fused(const float *x, const float *gate_inp, int ne,
                                   int n_embd, int k, float *logits,
                                   int32_t *idx, float *wsel)
{
    if (!route_fused_ok(ne, n_embd, k)) return 0;
    if (route_fuse_mode() == 1) {
        route_mv_topk_fused1_kernel<<<1, 1024>>>(gate_inp, x, logits, ne, n_embd,
                                                 k, idx, wsel);
    } else {
        route_mv_topk_fused2_kernel<<<ne, TOPK_PAR_NTHREADS>>>(gate_inp, x, logits, ne,
                                                               n_embd, k, idx, wsel);
    }
    topk_dump(idx, wsel, k);        /* same tool, same bytes as G47's dump */
    return 1;
}

static int moe_guard_once(void)
{
    static int state = -1;                  /* -1 unknown, 0 ok, 1 refused */
    if (state == -1) state = (orn_cuda_guard_p100() == 0) ? 0 : 1;
    return state;
}

extern "C" void orn_moe_forward(const float *x,
                                const float *gate_inp, const float *gate_inp_shexp,
                                const void *gate_exps, int gate_exps_type,
                                const void *up_exps,   int up_exps_type,
                                const void *down_exps, int down_exps_type,
                                const void *gate_sh,   int gate_sh_type,
                                const void *up_sh,     int up_sh_type,
                                const void *down_sh,   int down_sh_type,
                                size_t expert_cap_bytes,
                                int n_embd, int n_ff, int n_ff_sh, int ne, int k,
                                int rpw,
                                float *scratch_a, float *scratch_b, float *scratch_c,
                                float *scratch_sg, float *logits,
                                int32_t *idx, float *wsel, float *out)
{
    if (moe_guard_once() != 0) return;      /* not a P100: no launch at all */
    if (rpw <= 0) rpw = 8;

    /* A sticky error left behind by an earlier stage would make every later
     * cudaGetLastError() lie about where the fault happened.  Clear it. */
    (void)cudaGetLastError();

    /* ---- M1..M4: route ------------------------------------------------ */
    orn_moe_route(x, gate_inp, ne, n_embd, k, logits, idx, wsel);
    if (moe_ck("route:matvec_f32+topk") != 0) return;

    /* ---- M6/M7: the k selected experts -------------------------------- */
    /* The ids live on the device.  The host needs them to build the slab
     * pointers, so one 32-byte copy brings back the whole top-k (a host-side
     * gather loop is the honest shape here; the persistent-kernel version
     * derives the pointers on the device and needs no round trip). */
    int32_t hid[MOE_MAX_TOPK];
    if (cudaMemcpy(hid, idx, sizeof(int32_t) * (size_t)k,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("INFO|moe_stage_fail|stage=read_ids|err=%s\n", cudaGetErrorString(cudaGetLastError()));
        fflush(stdout);
        return;
    }
    if (moe_sync_mode()) {
        printf("INFO|moe_route|ids=");
        for (int i = 0; i < k; ++i) printf("%s%d", i ? "," : "", hid[i]);
        printf("|types=gate:%d,up:%d,down:%d,sh:%d/%d/%d|dims=n_embd:%d,n_ff:%d,"
               "n_ff_sh:%d,ne:%d,k:%d,cap:%zu\n",
               gate_exps_type, up_exps_type, down_exps_type, gate_sh_type,
               up_sh_type, down_sh_type, n_embd, n_ff, n_ff_sh, ne, k,
               expert_cap_bytes);
        fflush(stdout);
    }
    cudaMemsetAsync(out, 0, sizeof(float) * (size_t)n_embd);

    for (int i = 0; i < k; ++i) {
        const int e = hid[i];
        if (e < 0 || e >= ne) {
            printf("INFO|moe_stage_fail|stage=id_range|expert_slot=%d|id=%d|ne=%d\n",
                   i, e, ne);
            fflush(stdout);
            return;
        }
        if (!expert_slab_fits(gate_exps, gate_exps_type, e, n_ff, n_embd, expert_cap_bytes) ||
            !expert_slab_fits(up_exps,   up_exps_type,   e, n_ff, n_embd, expert_cap_bytes) ||
            !expert_slab_fits(down_exps, down_exps_type, e, n_embd, n_ff, expert_cap_bytes)) {
            printf("INFO|moe_stage_fail|stage=slab_bounds|expert_slot=%d|id=%d|cap=%zu"
                   " (slab would be outside the caller's buffer)\n", i, e, expert_cap_bytes);
            fflush(stdout);
            return;
        }

        const void *gs = expert_slab(gate_exps, gate_exps_type, e, n_ff, n_embd);
        const void *us = expert_slab(up_exps,   up_exps_type,   e, n_ff, n_embd);
        const void *ds = expert_slab(down_exps, down_exps_type, e, n_embd, n_ff);

        char st[64];
        gemv_typed(gs, gate_exps_type, x, scratch_a, n_ff, n_embd, rpw);
        snprintf(st, sizeof(st), "exp%d_gate_gemv", i);   if (moe_ck(st) != 0) return;
        gemv_typed(us, up_exps_type,   x, scratch_b, n_ff, n_embd, rpw);
        snprintf(st, sizeof(st), "exp%d_up_gemv", i);     if (moe_ck(st) != 0) return;
        orn_swiglu(scratch_a, scratch_b, scratch_a, n_ff);      /* silu(g)*u */
        snprintf(st, sizeof(st), "exp%d_swiglu", i);      if (moe_ck(st) != 0) return;
        gemv_typed(ds, down_exps_type, scratch_a, scratch_c, n_embd, n_ff, rpw);
        snprintf(st, sizeof(st), "exp%d_down_gemv_type%d", i, down_exps_type);
        if (moe_ck(st) != 0) return;
        moe_wacc_kernel<<<moe_grid(n_embd), 256>>>(out, scratch_c, wsel + i, n_embd);
        snprintf(st, sizeof(st), "exp%d_wacc", i);        if (moe_ck(st) != 0) return;
    }

    /* ---- M9: shared-expert scalar gate ------------------------------- */
    moe_dot_sigmoid_kernel<<<1, 256>>>(x, gate_inp_shexp, n_embd, scratch_sg);
    if (moe_ck("shexp_sigmoid") != 0) return;

    /* ---- M8: shared expert (always computed) -------------------------- */
    gemv_typed(gate_sh, gate_sh_type, x, scratch_a, n_ff_sh, n_embd, rpw);
    if (moe_ck("shexp_gate_gemv") != 0) return;
    gemv_typed(up_sh,   up_sh_type,   x, scratch_b, n_ff_sh, n_embd, rpw);
    if (moe_ck("shexp_up_gemv") != 0) return;
    orn_swiglu(scratch_a, scratch_b, scratch_a, n_ff_sh);
    if (moe_ck("shexp_swiglu") != 0) return;
    gemv_typed(down_sh, down_sh_type, scratch_a, scratch_c, n_embd, n_ff_sh, rpw);
    if (moe_ck("shexp_down_gemv") != 0) return;
    moe_wacc_kernel<<<moe_grid(n_embd), 256>>>(out, scratch_c, scratch_sg, n_embd);
    if (moe_ck("shexp_wacc") != 0) return;
}

