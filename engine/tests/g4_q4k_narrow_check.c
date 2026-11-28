/* g4_q4k_narrow_check.c -- host mirror of q4k_matvec_narrow_kernel (moe.cu).
 *
 * No CUDA, no GPU, no window: links only against engine/src/gguf.c and
 * engine/src/dequant.c.
 *
 * Why: the narrow Q4_K GEMV is the kernel that replaces orn_matvec_q4k for
 * ncols < 2048 (matvec.cu's prologue hardcodes 8 blocks per row).  Its index
 * math -- lane l owning byte p*32+l of group pair p, low nibble -> group 2p,
 * high nibble -> group 2p+1, and the 6-bit scale decode per group -- is exactly
 * the kind of thing that is either right or O(1) wrong, and a GPU run is not
 * available.  So the SAME scalar operations are replayed on the host, with the
 * same accumulation order (per-lane chains, then the warp butterfly sum), and
 * compared against ornith_dequant_row + a double dot product on REAL weights.
 *
 * Usage: g4_q4k_narrow_check <gguf> [ncols ...]
 * ASCII only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ornith.h"

#define QK_K 256

/* ---- ggml block_q4_K, byte layout identical to common.cuh ----------------- */
typedef struct __attribute__((packed)) {
    unsigned short d;        /* fp16 */
    unsigned short dmin;     /* fp16 */
    unsigned char  scales[12];
    unsigned char  qs[128];
} blk_q4k;

static float h2f(unsigned short h)
{
    /* generic fp16 -> fp32, no F16C dependency */
    unsigned sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    unsigned bits;
    float f;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            int sh = 0; unsigned m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; sh++; }
            m &= 0x3FFu;
            bits = (sign << 31) | ((unsigned)(113 - sh) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    memcpy(&f, &bits, 4);
    return f;
}

/* llama.cpp get_scale_min_k4 -- the two branches are DIFFERENT formulas */
static void gsm(int j, const unsigned char *q, unsigned char *d, unsigned char *m)
{
    if (j < 4) {
        *d = (unsigned char)(q[j] & 63u);
        *m = (unsigned char)(q[j + 4] & 63u);
    } else {
        *d = (unsigned char)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (unsigned char)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

/* one warp (= 32 lanes) computes one row; mirrors the kernel exactly */
static float row_gemv_mirror(const blk_q4k *W, int nb, int row, const float *x)
{
    const blk_q4k *rp = W + (size_t)row * nb;
    float acc[32];
    for (int lane = 0; lane < 32; lane++) {
        float a = 0.f;
        for (int bb = 0; bb < nb; bb++) {
            const blk_q4k *bp = rp + bb;
            const float d    = h2f(bp->d);
            const float dmin = h2f(bp->dmin);
            const float *xb  = x + bb * QK_K;
            for (int p = 0; p < 4; p++) {
                unsigned char sc0, m0, sc1, m1;
                gsm(2 * p, bp->scales, &sc0, &m0);
                gsm(2 * p + 1, bp->scales, &sc1, &m1);
                const unsigned char qv = bp->qs[p * 32 + lane];
                const float wlo = fmaf(d * (float)sc0, (float)(qv & 0x0Fu), -(dmin * (float)m0));
                const float whi = fmaf(d * (float)sc1, (float)(qv >> 4),   -(dmin * (float)m1));
                a = fmaf(wlo, xb[2 * p * 32 + lane], a);
                a = fmaf(whi, xb[(2 * p + 1) * 32 + lane], a);
            }
        }
        acc[lane] = a;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; l++) acc[l] += acc[l + off];   /* butterfly */
    return acc[0];
}

static unsigned long rng = 0x9E3779B97F4A7C15ul;
static float rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((double)(rng >> 32) / 2147483648.0 - 1.0);
}

static int check_tensor(ornith_gguf *g, const char *name, int nrow_check)
{
    ornith_tensor *t = ornith_gguf_find(g, name);
    if (!t) { printf("SKIP %s not found\n", name); return 0; }
    if (t->type != 12) { printf("SKIP %s type != Q4_K\n", name); return 0; }
    const int cols = (int)t->ne[0];
    const long rows = (long)(t->ne[1] * t->ne[2] * t->ne[3]);
    const long rb   = (long)(t->nbytes / rows);
    const int nb    = cols / QK_K;
    if (rb != (long)nb * 144) {
        printf("FAIL %s row_bytes %ld != %d*144\n", name, rb, nb);
        return 1;
    }

    float *x    = (float *)malloc(sizeof(float) * (size_t)cols);
    float *deq  = (float *)malloc(sizeof(float) * (size_t)cols);
    for (int i = 0; i < cols; i++) x[i] = rnd() * 2.0f;

    double amax = 0.0, dmax = 0.0;
    for (int k = 0; k < nrow_check; k++) {
        const long row = (k == 0) ? 0 : (k == 1 ? rows - 1
                          : (long)((rng >> 33) % (unsigned long)rows));
        const blk_q4k *W = (const blk_q4k *)((const char *)t->data + row * rb);
        const float got = row_gemv_mirror(W, nb, 0, x);      /* W already at row */

        if (ornith_dequant_row(t->type, W, cols, deq) != 0) {
            printf("FAIL %s dequant\n", name);
            free(x); free(deq);
            return 1;
        }
        double ref = 0.0;
        for (int i = 0; i < cols; i++) ref += (double)deq[i] * (double)x[i];
        if (fabs(ref) > amax) amax = fabs(ref);
        const double d = fabs((double)got - ref);
        if (d > dmax) dmax = d;
    }
    const double rel = dmax / (amax > 1e-12 ? amax : 1.0);
    printf("%s|name=%s|cols=%d|blocks_per_row=%d|rows=%ld|checked=%d"
           "|vec_rel=%.3e|max|ref|=%.4g\n",
           rel < 1e-5 ? "PASS" : "FAIL", name, cols, nb, rows, nrow_check, rel, amax);
    free(x); free(deq);
    return rel < 1e-5 ? 0 : 1;
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "/home/yu/models/ornith35b/ornith-q4.gguf";
    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) return 4;

    /* layers 5 and 11 are Q4_K for down_exps (probe result); 0 is Q6_K there,
     * so blk.0's gate_exps is used as the 2048-wide control that goes through
     * the W1 kernel instead. */
    int bad = 0;
    bad += check_tensor(g, "blk.5.ffn_down_exps.weight",  8);
    bad += check_tensor(g, "blk.11.ffn_down_exps.weight", 8);
    bad += check_tensor(g, "blk.5.ffn_down_shexp.weight", 8);
    bad += check_tensor(g, "blk.5.ffn_gate_exps.weight",  4);   /* 2048 wide, control */
    bad += check_tensor(g, "blk.0.ffn_gate_exps.weight",  4);

    ornith_gguf_close(g);
    printf("SUMMARY|bad=%d\n", bad);
    return bad == 0 ? 0 : 1;
}
