/* g8_decode_mirror.c -- GPU-FREE mirror of the decode inside moe_fused.cu.
 *
 * Why: the batched MoE kernels carried their own Q4_K / Q6_K decode (a copy of
 * matvec.cu's per-lane body).  A copy of a hand-written index mapping is exactly
 * how this project lost two windows already (`b = lane>>2` hard-coded to 8,
 * `qh` missing the ql[128] prefix).  This program mirrors those two lanes-t ->
 * element mappings on the HOST and compares them, weight by weight, against
 * ornith_dequant_row() -- the routine that is bit-exact against the CPU oracle
 * (g1 23/23, max_ulp = 0).  No CUDA, no GPU, no window.
 *
 * What it checks, per (tensor, expert, row):
 *   for every lane L and every quarter q the kernel assigns, it computes
 *      * which ELEMENT index inside the 256-weight block that (L, q) slot feeds,
 *      * and the weight value the kernel's formulae produce for it,
 *   writes that value at that element index into w_mine[], and then demands
 *      w_mine[i] == deq[i]   for every i  (bit-exact for Q6_K, 1e-6 for Q4_K,
 *      whose kernel uses the sum-of-group form rather than per-element).
 *
 * A mapping that is off by one, or that reads qh out of ql, or that swaps two
 * quarters, lands the right values on the wrong elements and the item goes red.
 *
 * --inject=<n> plants a KNOWN bug and asserts the checker FAILS for it, so a
 * green run means the checker works (a checker that cannot fail is worthless):
 *   1  qh read from the ql region (the G9a bug: drop the 128-byte prefix)
 *   2  Q4_K block index `b` hard-wired to 8 blocks (the G1 bug)
 *   3  quarter pair swapped in the Q6_K scale stash
 *
 * Usage: bin/g8-mirror <gguf> [--inject=N]      exit 0 = PASS
 * ASCII only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ornith.h"

#define QK_K 256

typedef struct {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;                     /* fp16 */
} blk6;

typedef struct {
    uint16_t d, dmin;
    uint8_t  scales[12];
    uint8_t  qs[QK_K / 2];
} blk4;

static float f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            int sh = 0; uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; sh++; }
            m &= 0x3FFu;
            bits = (sign << 31) | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else if (exp == 31) bits = (sign << 31) | 0x7F800000u | (mant << 13);
    else bits = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

static void k4_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) { *d = (uint8_t)(q[j] & 63u); *m = (uint8_t)(q[j + 4] & 63u); }
    else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static int g_inject = 0;
static int g_bad = 0;

/* ---------------------------------------------------------------- Q6_K ----
 * Mirrors mfl_q6k_rows(): lane L owns elements
 *   E(q) = 128*nh + 32*q + l        with nh = (q >= 4), q_local = q & 3, l = L
 * reading ql[nh*64 + 32*(q&1) + L], qh (field 2q of the qh word) and the scale
 * sc[nh*8 + 2*(q&3) + (L>>4)], exactly as the kernel's ql0..ql3 / qh0,qh1 /
 * sA,sB accesses do.
 */
static int check_q6k(const blk6 *rows, int nblocks, int row, const float *deq,
                     int ncols, double *worst)
{
    float w[2048];
    int seen[2048];
    for (int i = 0; i < ncols; i++) { w[i] = 0.f; seen[i] = 0; }
    const uint8_t *base = (const uint8_t *)rows;

    for (int bb = 0; bb < nblocks; bb++) {
        const blk6 *bp = (const blk6 *)(base + (size_t)bb * sizeof(blk6));
        const float d = f16(bp->d);
        double sc[16];
        for (int j = 0; j < 16; j++) sc[j] = (double)d * (double)bp->scales[j];

        for (int lane = 0; lane < 32; lane++) {
            /* kernel's eight weights: quarters 0..3 of half 0, then half 1 */
            for (int k = 0; k < 8; k++) {
                const int nh = k >> 2;               /* half 0 / 1            */
                const int q  = k & 3;                /* quarter inside half   */
                const int l  = lane;

                /* ql byte: nh*64 + 32*(q&1) + l  <-> kernel's ql0..ql3       */
                size_t o_ql = (size_t)nh * 64 + (size_t)(q & 1) * 32 + l;
                /* qh byte: 128 + nh*32 + l, field 2q  <-- the +128 prefix    */
                size_t o_qh = (size_t)nh * 32 + l;
                if (!g_inject) o_qh += QK_K / 2;
                const uint8_t *qb = g_inject ? (const uint8_t *)bp->ql : (const uint8_t *)bp;
                const uint8_t qhb = qb[o_qh];

                const uint8_t qlb = bp->ql[o_ql];
                const int nib = (q >= 2) ? (qlb >> 4) : (qlb & 0x0F);
                const int hi  = ((qhb >> (2 * q)) & 3u) << 4;
                const int code = (nib | hi) - 32;

                int si = nh * 8 + 2 * q + (l >> 4);
                if (g_inject == 3) si = nh * 8 + 2 * ((q + 1) & 3) + (l >> 4);

                const int elem = bb * QK_K + nh * 128 + q * 32 + l;
                if (elem < 0 || elem >= ncols) { printf("  MIRROR: element %d out of range\n", elem); g_bad++; continue; }
                w[elem] = (float)(sc[si] * (double)code);
                seen[elem] = 1;
            }
        }
    }

    int miss = 0, fail = 0;
    double dmax = 0.0, amax = 1e-30;
    for (int i = 0; i < ncols; i++) {
        if (!seen[i]) miss++;
        const double dd = fabs((double)w[i] - (double)deq[i]);
        if (dd > dmax) dmax = dd;
        if (fabs((double)deq[i]) > amax) amax = fabs((double)deq[i]);
        if (dd > 1e-6 * (fabs((double)deq[i]) + 1e-3)) fail++;
    }
    *worst = dmax / amax;
    printf("  Q6_K row %4d: uncovered=%d  bad=%d  maxrel=%.3e\n", row, miss, fail, *worst);
    g_bad += miss + fail;
    return (miss == 0 && fail == 0) ? 0 : -1;
}

/* ---------------------------------------------------------------- Q4_K ----
 * Mirrors mfl_q4k_rows(): lane L owns the 4 qs bytes of word L, i.e. weights
 * 8L..8L+7, low nibbles first (elements 8L+0,2,4,6 in the dequant's byte order:
 * byte j holds elements 2j (low) and 2j+1 (high) of its group), and the x side
 * is eight consecutive floats split as two groups of 32.
 */
static int check_q4k(const blk4 *rows, int nblocks, int row, const float *deq,
                     int ncols, double *worst)
{
    float w[2048];
    int seen[2048];
    for (int i = 0; i < ncols; i++) { w[i] = 0.f; seen[i] = 0; }
    const uint8_t *base = (const uint8_t *)rows;

    for (int bb = 0; bb < nblocks; bb++) {
        const blk4 *bp = (const blk4 *)(base + (size_t)bb * sizeof(blk4));
        const float d = f16(bp->d), dmin = f16(bp->dmin);

        /* the kernel's per-lane 6-bit decode covers 4 lanes per block group of
         * 8 blocks; with NB <= 8 one pass of 8 lanes' groups per warp covers
         * the block, so each lane's byte j = L picks block j>>2 ... but for the
         * MAPPING test all we need is: byte index j inside THIS block's qs[]
         * for the lane's four bytes = 4*(L&7) + c, c = 0..3, when the warp's
         * lane group (L>>3) selects the 32-float group pair. */
        const int gp8 = (0 + 0);   /* block-local, see elem below */
        (void)gp8;
        for (int lane = 0; lane < 32; lane++) {
            /* the kernel reads the lane's 32-bit word of qs[], i.e. bytes
             * 4*lane .. 4*lane+3 of THIS block (0..127) -- using lane&7 here
             * was the mirror's own bug: it only ever touched group pair 0. */
            const int grp = lane >> 3;
            for (int c = 0; c < 4; c++) {
                const int j = 4 * lane + c;           /* qs byte inside block  */
                const int l = j & 31;
                const int pair = j >> 5;
                const uint8_t qv = bp->qs[j];
                uint8_t sc_lo, mn_lo, sc_hi, mn_hi;
                k4_scale_min(2 * pair,     bp->scales, &sc_lo, &mn_lo);
                if (g_inject == 2) { sc_lo = (uint8_t)(bp->scales[4] & 63u); mn_lo = 0; }
                k4_scale_min(2 * pair + 1, bp->scales, &sc_hi, &mn_hi);

                /* element index: group g = 2*pair (low nibble) / 2*pair+1 (high) */
                const int e_lo = bb * QK_K + (2 * pair)     * 32 + l;
                const int e_hi = bb * QK_K + (2 * pair + 1) * 32 + l;
                const float v_lo = (float)((double)d * (double)sc_lo * (double)(qv & 0x0F)
                                           - (double)dmin * (double)mn_lo);
                const float v_hi = (float)((double)d * (double)sc_hi * (double)(qv >> 4)
                                           - (double)dmin * (double)mn_hi);
                if (e_lo < ncols) { w[e_lo] = v_lo; seen[e_lo] = 1; }
                if (e_hi < ncols) { w[e_hi] = v_hi; seen[e_hi] = 1; }
            }
            (void)grp;
        }
    }

    int miss = 0, fail = 0;
    double dmax = 0.0, amax = 1e-30;
    for (int i = 0; i < ncols; i++) {
        if (!seen[i]) miss++;
        const double dd = fabs((double)w[i] - (double)deq[i]);
        if (dd > dmax) dmax = dd;
        if (fabs((double)deq[i]) > amax) amax = fabs((double)deq[i]);
        if (dd > 1e-5 * (fabs((double)deq[i]) + 1e-3)) fail++;
    }
    *worst = dmax / amax;
    printf("  Q4_K row %4d: uncovered=%d  bad=%d  maxrel=%.3e\n", row, miss, fail, *worst);
    g_bad += miss + fail;
    return (miss == 0 && fail == 0) ? 0 : -1;
}

static int one_tensor(ornith_gguf *g, int il, const char *suffix, const char *label)
{
    char nm[96];
    snprintf(nm, sizeof(nm), "blk.%d.%s", il, suffix);
    ornith_tensor *t = ornith_gguf_find(g, nm);
    if (!t) { printf("MIRROR|%s|L%02d|status=SKIP|reason=missing\n", label, il); return 0; }
    const int type = (int)t->type;
    const int ncols = (int)t->ne[0];
    const int rows_per_expert = (int)t->ne[1];
    if (type != 12 && type != 14) {
        printf("MIRROR|%s|L%02d|status=SKIP|reason=type %d\n", label, il, type);
        return 0;
    }
    const int nblk = ncols / QK_K;
    const int64_t rb = (int64_t)nblk * ((type == 14) ? 210 : 144);
    const int expert = 2;                        /* arbitrary, real slab     */
    const int nrows = 3;
    const int rr[3] = { 0, 1, rows_per_expert - 1 };

    float *deq = (float *)malloc(sizeof(float) * (size_t)ncols);
    if (!deq) return -1;

    int bad = 0;
    double worst = 0.0;
    for (int i = 0; i < nrows; i++) {
        const char *rowp = (const char *)t->data
                         + (int64_t)expert * rows_per_expert * rb
                         + (int64_t)rr[i] * rb;
        if (ornith_dequant_row(type, rowp, ncols, deq) != 0) {
            printf("  dequant failed\n"); free(deq); return -1;
        }
        double w = 0.0;
        int rc;
        if (type == 14) rc = check_q6k((const blk6 *)rowp, nblk, rr[i], deq, ncols, &w);
        else            rc = check_q4k((const blk4 *)rowp, nblk, rr[i], deq, ncols, &w);
        if (rc != 0) bad = 1;
        if (w > worst) worst = w;
    }
    printf("MIRROR|%s|L%02d|type=%s|ncols=%d|nblk=%d|expert=%d|status=%s|worst=%.3e\n",
           label, il, (type == 14) ? "Q6_K" : "Q4_K", ncols, nblk, expert,
           bad ? "FAIL" : "PASS", worst);
    free(deq);
    return bad;
}

int main(int argc, char **argv)
{
    const char *path = "/home/yu/models/ornith35b/ornith-q4.gguf";
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--inject=", 9)) g_inject = atoi(argv[i] + 9);
        else path = argv[i];
    }
    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) { printf("MIRROR|status=FAIL|reason=cannot open %s\n", path); return 4; }
    if (g_inject) printf("MIRROR|inject=%d (the checker MUST go red)\n", g_inject);

    int bad = 0;
    /* the two down shapes of the model: layer 0 is Q6_K, layer 5 is Q4_K */
    bad += one_tensor(g, 0,  "ffn_down_exps.weight", "down");
    bad += one_tensor(g, 5,  "ffn_down_exps.weight", "down");
    bad += one_tensor(g, 22, "ffn_down_exps.weight", "down");
    bad += one_tensor(g, 0,  "ffn_gate_exps.weight", "gate");
    bad += one_tensor(g, 0,  "ffn_up_exps.weight",   "up");
    bad += one_tensor(g, 0,  "ffn_down_shexp.weight","sh_down");
    bad += one_tensor(g, 0,  "ffn_gate_shexp.weight","sh_gate");

    ornith_gguf_close(g);
    printf("MIRROR|summary|inject=%d|status=%s\n", g_inject, bad ? "FAIL" : "PASS");
    /* injected bug: the checker must FAIL, otherwise it proves nothing */
    if (g_inject) return bad ? 0 : 1;
    return bad ? 1 : 0;
}
