/* rope.cu -- G1 IMRoPE (interleaved multi-resolution RoPE, Qwen3.5-MoE style).
 *
 * Contract (docs/design/01-compute-graph.md 2.4 / 4.4):
 *   - only the first n_rot = 64 dims of every 256-dim head rotate; the other
 *     192 dims are NOT touched (the apply kernel never loads or stores them)
 *   - pairs are NEOX half-split: dim j pairs with dim j + n_rot/2  (j <-> j+32),
 *     never with the neighbour dim
 *   - the 32 pairs are assigned to sectors by j % 3 over the (11, 11, 10)
 *     interleaved sections: j%3 == 0 -> theta_t, == 1 -> theta_h, == 2 -> theta_w
 *     (the empty 4th section means theta_e is never used)
 *   - freq_base = 1e7, inv_freq[j] = base^(-j/32), computed in double on the
 *     host and passed in, exactly like the CPU reference (forward.c)
 *   - text-only input repeats the same position in all four rows, so the three
 *     sectors degenerate to a plain NEOX rotation.  The 4-row pos input is kept
 *     so that image/multimodal input does not need a rewrite.
 *
 * The cos/sin table is precomputed once per token ([n_tok][n_rot/2] float2) in
 * double precision -- 32 sincos per token, irrelevant for decode -- and the
 * apply kernel then does one rotation per thread with no transcendentals.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <math.h>

#include "common.cuh"

/* G64: cos/sin magnitude for the YaRN path (set by orn_rope_yarn_init).
 * 1.0f is the pre-G64 value and makes the multiply in imrope_table_kernel
 * a compile-time-visible no-op branch that is never taken. */
static float g64_mscale = 1.0f;

/* cs[t * nhalf + j] = (cos(theta), sin(theta)),
 * theta = pos[sector(j)] * inv_freq[j],  sector(j) = j % 3            */
__global__ void imrope_table_kernel(float2 *__restrict__ cs,
                                    const int32_t *__restrict__ pos4,
                                    const float *__restrict__ inv_freq,
                                    int n_tok, int nhalf, float ms)
{
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= nhalf || t >= n_tok) return;

    const int sec = j % 3;                       /* 0 = t, 1 = h, 2 = w */
    const int32_t pos = pos4[sec * n_tok + t];
    const double ang = (double)pos * (double)inv_freq[j];
    double sn, csn;
    sincos(ang, &sn, &csn);
    float c = (float)csn;
    float s = (float)sn;
    if (ms != 1.0f) { c *= ms; s *= ms; }   /* G64: default path skips this */
    cs[(size_t)t * nhalf + j] = make_float2(c, s);
}

/* v: [n_tok][n_head][head_dim]; rotate (j, j+nhalf) inside the first n_rot
 * dims of every head, in place. */
__global__ void imrope_apply_kernel(float *__restrict__ v,
                                    const float2 *__restrict__ cs,
                                    int n_tok, int n_head, int head_dim, int nhalf)
{
    const int j = threadIdx.x;
    if (j >= nhalf) return;

    const int h  = blockIdx.x;
    const int t  = blockIdx.y;
    if (h >= n_head || t >= n_tok) return;

    float *p = v + ((size_t)t * n_head + h) * head_dim;
    const float2 rot = cs[(size_t)t * nhalf + j];
    const float x1 = p[j];
    const float x2 = p[j + nhalf];
    p[j]        = x1 * rot.x - x2 * rot.y;
    p[j + nhalf] = x1 * rot.y + x2 * rot.x;
}

extern "C" void orn_imrope_table(float *cs, const int32_t *pos4,
                                 const float *inv_freq, int n_tok, int n_rot)
{
    const int nhalf = n_rot >> 1;
    if (n_tok <= 0 || nhalf <= 0) return;
    const int threads = (nhalf < 32) ? 32 : ((nhalf > 1024) ? 1024 : nhalf);
    imrope_table_kernel<<<n_tok, threads>>>(
        reinterpret_cast<float2 *>(cs), pos4, inv_freq, n_tok, nhalf, g64_mscale);
}

extern "C" void orn_imrope_apply(float *v, const float *cs, int n_tok, int n_head,
                                 int head_dim, int n_rot)
{
    const int nhalf = n_rot >> 1;
    if (n_tok <= 0 || n_head <= 0 || nhalf <= 0) return;
    if (n_rot > head_dim) {
        fprintf(stderr, "imrope: n_rot %d > head_dim %d\n", n_rot, head_dim);
        return;
    }
    const int threads = (nhalf < 32) ? 32 : ((nhalf > 1024) ? 1024 : nhalf);
    dim3 grid(n_head, n_tok);
    imrope_apply_kernel<<<grid, threads>>>(
        v, reinterpret_cast<const float2 *>(cs), n_tok, n_head, head_dim, nhalf);
}
/* ==========================================================================
 * G64: YaRN context extrapolation, 262144 -> 524288.   DEFAULT OFF.
 *
 * With ORNITH_ROPE_YARN unset or != "1" none of this runs: inv_freq is built
 * by the caller's own pre-G64 loop, the mscale passed to the table kernel is
 * 1.0f and the `if (ms != 1.0f)` branch in that kernel is not taken, so every
 * byte of the cos/sin table -- and therefore every KV entry and every sampled
 * id -- is identical to the engine before this patch.
 *
 * The blend is CONSTANT FOLDING, not a per-call loop: the yarn angle
 *     theta_j = freq_scale*theta_e*(1 - mix_j) + theta_e*mix_j
 * is linear in the extrapolated angle theta_e, so it is exactly
 *     theta_j = s_j * theta_e,   s_j = freq_scale*(1-mix_j) + mix_j
 * and s_j can be folded into inv_freq once at start-up (32 doubles per
 * process).  The table kernel therefore still does one multiply per pair.
 *
 *   cd(beta) = n_rot * ln(orig_ctx / (beta*2*pi)) / (2 * ln(freq_base))
 *   low      = floor(cd(beta_fast))      high = ceil(cd(beta_slow))
 *   mix_j    = ext_factor * (1 - clamp((j-low)/(high-low), 0, 1))
 *   mscale   = attn_factor * (1 + 0.1*ln(1/freq_scale))
 *
 * Oracle, item by item (llama.cpp-gp100-master):
 *   ggml/src/ggml.c:4404-4420   ggml_rope_yarn_corr_dim / _corr_dims
 *   ggml/src/ggml-cpu/ops.cpp:5818-5839  rope_yarn_ramp / rope_yarn
 *     (theta = theta_interp*(1-ramp_mix) + theta_extrap*ramp_mix)
 *   src/llama-context.cpp:183-212        mscale = 0.1*mscale*log(factor)+1
 *
 * Env (all OFF by default; 6 knobs):
 *   ORNITH_ROPE_YARN=1          master switch
 *   ORNITH_ROPE_TYPE=yarn|none  "none" = the native-extrapolation ablation leg
 *   ORNITH_ROPE_FACTOR=2        scale, and factor = 1/freq_scale
 *   ORNITH_ROPE_FREQ_SCALE=0.5  defaults to 1/FACTOR
 *   ORNITH_ROPE_ORIG_CTX=262144 trained context (n_ctx_orig_yarn)
 *   ORNITH_ROPE_ATTN_FACTOR=0.93518  multiplies mscale; default cancels it
 *                               net factor today, 1/mscale does the same here)
 * beta_fast=32 / beta_slow=1 are the ticket's values and are fixed.
 * ========================================================================== */
#include <stdlib.h>
#include <string.h>

#define G64_NROT_MAX 64

static int    g64_on;
static int    g64_low = 14, g64_high = 22;
static float  g64_s[G64_NROT_MAX / 2];
static double g64_factor = 2.0, g64_fscale = 0.5, g64_origctx = 262144.0;
static double g64_attnf  = 1.0;

static double g64_env_d(const char *name, double dflt)
{
    const char *v = getenv(name);
    if (!v || !v[0]) return dflt;
    return atof(v);
}

static double g64_corr_dim(int n_dims, double orig_ctx, double beta, double base)
{
    return (double)n_dims * log(orig_ctx / (beta * 2.0 * 3.14159265358979323846))
           / (2.0 * log(base));
}

extern "C" int orn_rope_yarn_init(int n_rot, double freq_base)
{
    static int done = 0;
    if (done) return g64_on;
    done = 1;

    const char *e = getenv("ORNITH_ROPE_YARN");
    if (!e || e[0] != '1') { g64_on = 0; return 0; }
    const char *tp = getenv("ORNITH_ROPE_TYPE");
    if (tp && strcmp(tp, "none") == 0) { g64_on = 0; return 0; }
    if (n_rot <= 0 || n_rot > G64_NROT_MAX || (n_rot & 1)) return 0;

    g64_factor  = g64_env_d("ORNITH_ROPE_FACTOR", 2.0);
    g64_fscale  = g64_env_d("ORNITH_ROPE_FREQ_SCALE", 1.0 / g64_factor);
    g64_origctx = g64_env_d("ORNITH_ROPE_ORIG_CTX", 262144.0);
    g64_attnf   = g64_env_d("ORNITH_ROPE_ATTN_FACTOR", 0.93518);

    const double beta_fast = 32.0, beta_slow = 1.0;
    int lo = (int)floor(g64_corr_dim(n_rot, g64_origctx, beta_fast, freq_base));
    int hi = (int)ceil (g64_corr_dim(n_rot, g64_origctx, beta_slow, freq_base));
    if (lo < 0) lo = 0;
    if (hi > n_rot - 1) hi = n_rot - 1;
    g64_low = lo;
    g64_high = hi;

    const double span = (hi - lo) > 0.001 ? (double)(hi - lo) : 0.001;
    const int nhalf = n_rot / 2;
    for (int j = 0; j < nhalf && j < G64_NROT_MAX / 2; j++) {
        double y = ((double)j - (double)lo) / span;
        if (y < 0.0) y = 0.0;
        if (y > 1.0) y = 1.0;
        const double mix = 1.0 - y;                    /* ext_factor = 1 */
        const double s   = g64_fscale * (1.0 - mix) + mix;
        g64_s[j] = (float)s;
    }
    g64_mscale = (float)(g64_attnf * (1.0 + 0.1 * log(1.0 / g64_fscale)));
    g64_on = 1;
    return 1;
}

extern "C" int orn_rope_yarn_on(void) { return g64_on; }

/* inv_freq[j] = s_j * freq_base^(-j/nhalf); the caller's own loop is used
 * instead whenever yarn is off, so the default path never comes through here. */
extern "C" void orn_rope_yarn_inv_freq(float *out, int nhalf, double freq_base)
{
    for (int j = 0; j < nhalf && j < G64_NROT_MAX / 2; j++) {
        const double orig = pow(freq_base, -(double)j / (double)nhalf);
        out[j] = (float)((double)g64_s[j] * orig);
    }
}

extern "C" float orn_rope_yarn_mscale(void) { return g64_mscale; }

extern "C" void orn_rope_yarn_report(char *buf, int n)
{
    snprintf(buf, (size_t)n,
             "ROPE_SCALE|type=%s|yarn=%d|factor=%.6g|freq_scale=%.6g|orig_ctx=%.0f"
             "|mscale=%.6f|ext_factor=1|beta_fast=32|beta_slow=1|corr_low=%d"
             "|corr_high=%d|n_rot_max=%d",
             g64_on ? "yarn" : "none", g64_on, g64_factor, g64_fscale, g64_origctx,
             (double)g64_mscale, g64_low, g64_high, G64_NROT_MAX);
}



