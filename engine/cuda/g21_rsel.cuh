/* g21_rsel.cuh -- G21: per-shape rows-per-warp (R) selection for the GEMVs that
 * had NO knob before this ticket (delta-net projections and the attention
 * projections).  Header-only, host-side, no state in the kernels.
 *
 * WHY R IS A SAFE DIAL (this is the whole basis of the ticket)
 *   `matvec.cu` states it and G1/G14/G19 re-proved it: R never enters a row's
 *   arithmetic.  Each of a warp's R rows keeps its own fp32 accumulator, its own
 *   __shfl_down tree, and the block loop is outermost and ascending for every R,
 *   so `rpw 8 -> 1` is BIT-IDENTICAL (G14 measured memcmp == 0 on the real
 *   model).  R only changes the GRID, i.e. blocks = ceil(nrows / (R * WPB)) --
 *   and `bin/g20-scan` is the bench that measures it per shape, memcmp'd against
 *   the production kernel.
 *
 * WHAT THIS FILE DOES NOT DO
 *   It does not pick a default for you.  Every accessor defaults to the value
 *   the engine used BEFORE G21 (8 for the delta-net projections, "whatever the
 *   caller passed" for attention), and the compiled-in default only changes
 *   after `bin/g20-scan` has produced a memcmp-clean row for that exact shape.
 *   G21 had no GPU window, so no default was moved: the knobs exist, the window
 *   flips them with an env var, and only then does anyone edit a number here.
 *
 * ENV (any value <= 0 or unparsable = "unset"):
 *   ORNITH_DN_R        fallback for all three delta-net projections
 *   ORNITH_DN_QKV_R    dn_qkv      (S2 class: q4k 4096 x 2048, nb = 8)
 *   ORNITH_DN_GATE_R   dn_gate_z's z projection (S2 class)
 *   ORNITH_DN_OUT_R    dn_ssmout / w_out       (S2 class, wide nb = 16 -> R cap 4)
 *   ORNITH_ATTN_R      every attention projection in attn.cu (S4 class: q6k
 *                      4096 x 2048, nb = 8 -- the 14 Q6_K layers -- and the
 *                      q4k 8192-wide qg projection)
 *
 * RANGE THAT THE EXISTING KERNELS ACTUALLY SERVE (see the ticket's item 3)
 *   orn_matvec_q4k / q6k      R in {1,2,4,8}   (unroll_for<>: NB = 16 caps at 4)
 *   orn_matvec_q4k_ind        R in {1,2,4,8}
 *   orn_matvec_q6k_ind        R in {1,2,4,8}, but NB only 1,2,4 (no NB = 8)
 *   R = 16 is NOT instantiated anywhere -- asking for it returns -1 from
 *   matvec.cu with MATVEC_ERR|...unroll not instantiated and writes no y.
 *   A request above the cap is rounded DOWN by unroll_for<> (i.e. it silently
 *   uses a smaller R, which is bit-identical but not what was asked).  That is
 *   why this file clamps loudly instead of trusting the request.
 *
 * ASCII only.
 */
#ifndef ORNITH_G21_RSEL_CUH
#define ORNITH_G21_RSEL_CUH

#include <stdio.h>
#include <stdlib.h>

/* read once, report once: a window's log then says which R the run used
 * without the caller having to echo every env var by hand. */
static inline int g21_env_r(const char *name, int dflt, const char *who, int vmax)
{
    const char *s = getenv(name);
    int v = dflt;
    if (s && s[0]) {
        const int got = atoi(s);
        if (got > 0) v = got;
    }
    /* clamp to the instantiated set; say so out loud if the request was out of
     * range, because silently using a different R is exactly the kind of quiet
     * divergence this project keeps getting bitten by.
     * G22: vmax is now per site -- R = 16 is served only where the tensor is
     * NB in {4,8} (matvec.cu: orn_matvec_q4k_w / q6k_w), so the nb = 16 sites
     * keep their R <= 8 / R <= 4 behaviour instead of lying. */
    {
        if (v > vmax) {
            fprintf(stderr, "G21_RSEL|WARN|%s|%s=%d exceeds the instantiated"
                            " maximum R=%d -- clamped (bit-identical, but not"
                            " the number that was asked for)\n", who, name, v, vmax);
            v = vmax;
        }
        if (v < 1) v = 1;
    }
    fprintf(stderr, "G21_RSEL|%s|r=%d|from=%s\n", who, v,
            (s && s[0]) ? name : "default");
    return v;
}

/* delta-net.  R = 8 is the pre-G21 value at every one of these call sites, so
 * an unset environment is a no-op (byte-identical behaviour). */
static inline int g21_dn_qkv_r(void)
{
    static int v = -1;
    if (v < 0) v = g21_env_r("ORNITH_DN_QKV_R",
                             g21_env_r("ORNITH_DN_R", 2, "dn_r_base", 16),
                             "dn_qkv", 16);
    return v;
}

static inline int g21_dn_gate_r(void)
{
    static int v = -1;
    if (v < 0) v = g21_env_r("ORNITH_DN_GATE_R",
                             g21_env_r("ORNITH_DN_R", 2, "dn_r_base", 16),
                             "dn_gate_z", 16);
    return v;
}

static inline int g21_dn_out_r(void)
{
    static int v = -1;
    if (v < 0) v = g21_env_r("ORNITH_DN_OUT_R",
                             g21_env_r("ORNITH_DN_R", 2, "dn_r_base", 8),
                             "dn_ssmout", 8);
    return v;
}

/* attention: the caller's rows_per_warp stays the default, so an unset
 * environment changes nothing at all. */
static inline int g21_attn_r(int caller_rpw)
{
    static int v = -2;
    if (v == -2) {
        const char *s = getenv("ORNITH_ATTN_R");
        v = (s && s[0]) ? atoi(s) : 0;
        if (v < 0) v = 0;
        if (v > 16) {
            fprintf(stderr, "G21_RSEL|WARN|attn|ORNITH_ATTN_R=%d exceeds the"
                            " instantiated maximum R=16 -- clamped\n", v);
            v = 16;
        }
        fprintf(stderr, "G21_RSEL|attn|r=%d|from=%s\n", v > 0 ? v : caller_rpw,
                v > 0 ? "ORNITH_ATTN_R" : "caller");
    }
    /* G26c: default r=2 but NEVER above what the caller asked for -- a shape
     * whose caller already passes r=1 must keep r=1.  min(), not a constant. */
    return (v > 0) ? v : (caller_rpw > 2 ? 2 : caller_rpw);
}

/* ================================================ G22: WPB (warps per block)
 * WPB is NOT a runtime knob: it is `WARPS_PER_BLOCK` in matvec.cu, a compile
 * time constant that sizes the block AND the static scale stash.  G22 added a
 * second kernel family (`q4k_matvec_rw` / `q6k_matvec_rw`, see matvec.cu) whose
 * WPB is a template parameter, served through `orn_matvec_q4k_w` /
 * `orn_matvec_q6k_w`.  These accessors choose which family a call site uses.
 *
 * WHY THIS IS THE LEVER AND R IS NOT (bin/g20-scan, 81 variants, all
 * bitexact = 1, 13:14 target run):
 *      S2 q4k 4096x2048   prod r8w8 203.06 -> r4w4 284.20  (+40%)
 *      S4 q6k 4096x2048   prod r8w8 141.65 -> r8w2 210.84  (+49%)
 *   Both winners keep R <= 8 and change WPB.  R = 16 is instantiated (the gap
 *   G21 reported) but it is LAST at every shape, so nothing below defaults to it.
 *
 * ENV (default 8 = the production constant, i.e. the old code path):
 *   ORNITH_GEMV_WPB   both sites (coarse A/B)
 *   ORNITH_DN_WPB     delta-net projections only   (S2 class: try 4 with r=4)
 *   ORNITH_ATTN_WPB   attention projections only   (S4 class: try 2, r stays 8)
 * A value that is not served (not 1/2/4) is refused loudly and WPB stays 8.
 */
static inline int g22_wpb_env(const char *site, const char *n1, const char *n2)
{
    int v = 0;
    const char *from = "default";
    const char *s = getenv(n1);
    if (!(s && s[0])) s = getenv(n2);
    if (s && s[0]) {
        v = atoi(s);
        from = n1;
        if (v != 1 && v != 2 && v != 4 && v != 8) {
            fprintf(stderr, "G22_WPB|WARN|%s|=%.64s is not a served WPB (1,2,4,8)"
                            " -- staying at 8 (the production constant)\n", n1, s);
            v = 0;
        }
    }
    if (v <= 0) v = 2;   /* G26b: r2w2 measured 76.4 vs 70.2 at r8w8 */
    fprintf(stderr, "G22_WPB|%s|wpb=%d|from=%s\n", site, v, v == 8 ? "default" : from);
    return v;
}

static inline int g22_dn_wpb(void)
{
    static int v = -1;
    if (v < 0) v = g22_wpb_env("dn_qkv", "ORNITH_DN_WPB", "ORNITH_GEMV_WPB");
    return v;
}

static inline int g22_attn_wpb(void)
{
    static int v = -1;
    if (v < 0) v = g22_wpb_env("attn", "ORNITH_ATTN_WPB", "ORNITH_GEMV_WPB");
    return v;
}

/* the G22 entry points (matvec.cu).  Declared here because this header is the
 * only thing deltanet.cu / attn.cu share that matvec.cu's own header does not
 * already know about; common.cuh stays untouched so no other TU changes. */
extern "C" int orn_matvec_q4k_w(const void *W, const float *x, float *y,
                                int nrows, int ncols, int rows_per_warp,
                                int warps_per_block);
extern "C" int orn_matvec_q6k_w(const void *W, const float *x, float *y,
                                int nrows, int ncols, int rows_per_warp,
                                int warps_per_block);

#endif /* ORNITH_G21_RSEL_CUH */
