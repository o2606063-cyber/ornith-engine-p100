/* g15_selftest.cu -- "variant vs original" for the G15 delta-net state kernel.
 *
 * The one rule this project keeps re-learning: a new kernel variant is not
 * allowed to reach a window until it has been compared, at full size and on the
 * same input, against the kernel it replaces.  Here the comparison is BITWISE,
 * because the claim being made is not "close" but "the IEEE operation sequence
 * per element is unchanged":
 *
 *   mode 1 (two passes, rank-1 + o fused)   must memcmp == 0 with mode 0
 *   mode 2 (two passes, float4, 4 col/thr)  must memcmp == 0 with mode 0
 *
 * for BOTH the state s[nv][128][128] and the output o[nv][128], over several
 * CONSECUTIVE steps (the state is carried, so a one-step match is not enough).
 *
 * Then it times all three, back to back, on the same buffers.
 *
 * Build:  make -f Makefile.g6 g15test      -> bin/g15-selftest
 * Run:    ./bin/g15-selftest [nv] [steps]  (needs ONE Tesla P100)
 *
 * ASCII only.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <math.h>

#include <cuda_runtime.h>

#include "common.cuh"
#include "deltanet.cuh"

#define G15_NMODE 8   /* modes 0..7, see deltanet.cuh */

#define CUCHK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {              \
    printf("G15_SELFTEST|FAIL|cuda=%s|at=%d\n", cudaGetErrorString(e_), __LINE__);\
    return 1; } } while (0)

static float frand(unsigned *s)
{
    *s = (*s * 1664525u) + 1013904223u;
    return ((float)((*s >> 8) & 0xFFFFFF) / 16777216.0f) * 2.0f - 1.0f;
}

/* Arguments are optional NUMBERS; anything else (a .gguf path, an option) is
 * ignored so that `./g15-selftest /path/model.gguf` runs the default geometry
 * instead of dying on atoi().  That exact misuse is what made the first build
 * report exit=2 with no output in the G15 window -- a selftest that refuses to
 * run is not a proof of anything. */
static int num_arg(const char *s, int dflt)
{
    if (!s || !s[0]) return dflt;
    for (const char *p = s; *p; p++)
        if (*p < '0' || *p > '9') return dflt;
    const int v = atoi(s);
    return v > 0 ? v : dflt;
}

/* ===================== G19: beta + alpha + gate in one launch ==============
 * The variant under test is orn_dn_beta_alpha_gate() (deltanet.cu).  The
 * original is exactly what orn_deltanet_token used to run:
 *     orn_matvec_q4k(w_beta) ; orn_matvec_q4k(w_alpha) ; orn_dn_gate
 * i.e. the TRACKED matvec kernel plus the original scalar kernel.  Both are
 * linked into this binary, so the comparison is variant-vs-original on the same
 * input, at full width (nv = 16 rows x ne = 2048 = 8 quant blocks per row, the
 * real per-card shapes), for three independent seeds.  memcmp on all four
 * buffers: beta_raw, alpha, g, beta.
 *
 * Synthetic weights are real Q4_K blocks (d/dmin as exact binary half values,
 * pseudorandom 6-bit scales and nibbles), not random bytes: a random byte blob
 * would put NaNs in d and every comparison would "pass" for the wrong reason.
 */
static int ba1_test(int nv, int ne, unsigned seed0)
{
    const int nb = ne / QK_K;
    if (nb < 1 || nb > 8 || nv < 1 || nv > 16) {
        printf("G19_BA1|SKIP|nv=%d|ne=%d|shape not served by the fused launch\n", nv, ne);
        return 0;
    }
    const size_t rowb = (size_t)nb * sizeof(block_q4_K);
    const size_t wb_bytes = rowb * (size_t)nv;
    unsigned char *h_b = (unsigned char *)malloc(wb_bytes);
    unsigned char *h_a = (unsigned char *)malloc(wb_bytes);
    float *h_x = (float *)malloc(sizeof(float) * (size_t)ne);
    float *h_dt = (float *)malloc(sizeof(float) * (size_t)nv);
    float *h_sa = (float *)malloc(sizeof(float) * (size_t)nv);
    float *h_r[4], *h_v[4];
    for (int i = 0; i < 4; i++) {
        h_r[i] = (float *)malloc(sizeof(float) * (size_t)nv);
        h_v[i] = (float *)malloc(sizeof(float) * (size_t)nv);
    }
    if (!h_b || !h_a || !h_x || !h_dt || !h_sa) { printf("G19_BA1|FAIL|host alloc\n"); return 1; }

    unsigned s = seed0;
    const unsigned short DCH[2]  = { 0x1800u, 0x1C00u };   /* 2^-9, 2^-8   */
    const unsigned short DMCH[2] = { 0x1400u, 0x1600u };   /* 2^-10, 2^-9*1.5 */
    for (int which = 0; which < 2; which++) {
        unsigned char *h = which ? h_a : h_b;
        for (int r = 0; r < nv; r++) {
            for (int b = 0; b < nb; b++) {
                unsigned char *p = h + (size_t)r * rowb + (size_t)b * sizeof(block_q4_K);
                const unsigned short dh = DCH[(s >> 3) & 1u];
                const unsigned short dm = DMCH[(s >> 5) & 1u];
                memcpy(p + 0, &dh, 2);
                memcpy(p + 2, &dm, 2);
                for (int k = 0; k < 12; k++) { s = s * 1664525u + 1013904223u; p[4 + k] = (unsigned char)(s >> 17); }
                for (int k = 0; k < QK_K / 2; k++) { s = s * 1664525u + 1013904223u; p[16 + k] = (unsigned char)(s >> 13); }
            }
        }
    }
    for (int i = 0; i < ne; i++) { s = s * 1664525u + 1013904223u; h_x[i] = frand(&s); }
    for (int j = 0; j < nv; j++) {
        h_dt[j] = 0.1f * frand(&s);
        h_sa[j] = -0.5f - fabsf(frand(&s));      /* ssm_a is stored negative */
    }

    void *d_b = NULL, *d_a = NULL;
    float *d_x = NULL, *d_dt = NULL, *d_sa = NULL;
    float *d_r[4], *d_v[4];
    int rc = 0;
    cudaError_t e;
#define BA1CK(x) do { e = (x); if (e != cudaSuccess) {                                  \
        printf("G19_BA1|FAIL|cuda=%s|at=%d\n", cudaGetErrorString(e), __LINE__); rc = 1; } } while (0)
    BA1CK(cudaMalloc(&d_b, wb_bytes));
    BA1CK(cudaMalloc(&d_a, wb_bytes));
    BA1CK(cudaMalloc((void **)&d_x, sizeof(float) * (size_t)ne));
    BA1CK(cudaMalloc((void **)&d_dt, sizeof(float) * (size_t)nv));
    BA1CK(cudaMalloc((void **)&d_sa, sizeof(float) * (size_t)nv));
    for (int i = 0; i < 4; i++) {
        BA1CK(cudaMalloc((void **)&d_r[i], sizeof(float) * (size_t)nv));
        BA1CK(cudaMalloc((void **)&d_v[i], sizeof(float) * (size_t)nv));
    }
    if (rc == 0) {
        BA1CK(cudaMemcpy(d_b, h_b, wb_bytes, cudaMemcpyHostToDevice));
        BA1CK(cudaMemcpy(d_a, h_a, wb_bytes, cudaMemcpyHostToDevice));
        BA1CK(cudaMemcpy(d_x, h_x, sizeof(float) * (size_t)ne, cudaMemcpyHostToDevice));
        BA1CK(cudaMemcpy(d_dt, h_dt, sizeof(float) * (size_t)nv, cudaMemcpyHostToDevice));
        BA1CK(cudaMemcpy(d_sa, h_sa, sizeof(float) * (size_t)nv, cudaMemcpyHostToDevice));
    }
    if (rc == 0) {
        /* ---- original: three launches, the exact call sequence of the old
         * A5/A6 block in orn_deltanet_token ---- */
        orn_matvec_q4k(d_b, d_x, d_r[0], nv, ne, 8);      /* beta_raw */
        orn_matvec_q4k(d_a, d_x, d_r[1], nv, ne, 8);      /* alpha    */
        orn_dn_gate(d_r[1], d_r[0], d_dt, d_sa, d_r[2], d_r[3], nv);
        /* ---- variant: one launch ---- */
        const int frc = orn_dn_beta_alpha_gate(d_b, d_a, ORN_DN_Q4K, ORN_DN_Q4K,
                                              d_x, d_v[0], d_v[1], d_dt, d_sa,
                                              d_v[2], d_v[3], nv, ne);
        BA1CK(cudaGetLastError());
        BA1CK(cudaDeviceSynchronize());
        if (frc != 0) {
            printf("G19_BA1|REFUSED|nv=%d|ne=%d|rc=%d|the fused path did not run\n", nv, ne, frc);
            rc = 1;
        } else {
            const size_t fb = sizeof(float) * (size_t)nv;
            static const char *nm[4] = { "beta_raw", "alpha", "g", "beta" };
            int okall = 1;
            for (int i = 0; i < 4; i++) {
                BA1CK(cudaMemcpy(h_r[i], d_r[i], fb, cudaMemcpyDeviceToHost));
                BA1CK(cudaMemcpy(h_v[i], d_v[i], fb, cudaMemcpyDeviceToHost));
                const int c = memcmp(h_r[i], h_v[i], fb);
                double mx = 0.0;
                for (int j = 0; j < nv; j++) {
                    const double A = (double)h_r[i][j], B = (double)h_v[i][j];
                    const double d = fabs(B - A) / (fabs(A) > 1e-30 ? fabs(A) : 1e-30);
                    if (d > mx) mx = d;
                }
                if (c != 0) { okall = 0; }
                printf("G19_BA1|%s|field=%s|nv=%d|ne=%d|seed=%u|memcmp=%d|max_rel=%.3e|"
                       "ref0=%.9e|var0=%.9e\n",
                       c == 0 ? "BITEXACT" : "MISMATCH", nm[i], nv, ne, seed0, c, mx,
                       h_r[i][0], h_v[i][0]);
            }
            if (!okall) rc = 1;
        }
    }
#undef BA1CK
    for (int i = 0; i < 4; i++) { if (d_r[i]) cudaFree(d_r[i]); if (d_v[i]) cudaFree(d_v[i]); }
    if (d_b) cudaFree(d_b); if (d_a) cudaFree(d_a);
    if (d_x) cudaFree(d_x); if (d_dt) cudaFree(d_dt); if (d_sa) cudaFree(d_sa);
    free(h_b); free(h_a); free(h_x); free(h_dt); free(h_sa);
    for (int i = 0; i < 4; i++) { free(h_r[i]); free(h_v[i]); }
    return rc;
}

int main(int argc, char **argv)
{
    int nv    = (argc > 1) ? num_arg(argv[1], 16) : 16;   /* per-card v heads   */
    int steps = (argc > 2) ? num_arg(argv[2], 4)  : 4;
    const int nk = nv / 2;                                /* 8 k heads for 16   */
    const int Sd = 128;
    if (nv <= 0 || nk <= 0 || steps <= 0) { printf("usage: g15-selftest [nv] [steps]\n"); return 2; }

    int ndev = 0;
    CUCHK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) { printf("G15_SELFTEST|REFUSED|no cuda device\n"); return 3; }
    cudaDeviceProp p;
    CUCHK(cudaGetDeviceProperties(&p, 0));
    if (!(p.major == 6 && p.minor == 0)) {
        printf("G15_SELFTEST|REFUSED|need a Tesla P100 (compute 6.0), got '%s' %d.%d\n",
               p.name, p.major, p.minor);
        return 3;
    }
    printf("G15_SELFTEST|dev=%s|nv=%d|nk=%d|Sd=%d|steps=%d\n", p.name, nv, nk, Sd, steps);

    const int nkf = nk * Sd;            /* q/k length (floats)   */
    const int nvf = nv * Sd;            /* v/o length (floats)   */
    const size_t ssz = (size_t)nv * Sd * Sd;

    unsigned seed = 12345u;
    float *h_q = (float *)malloc(sizeof(float) * (size_t)nkf);
    float *h_k = (float *)malloc(sizeof(float) * (size_t)nkf);
    float *h_v = (float *)malloc(sizeof(float) * (size_t)nvf);
    float *h_g = (float *)malloc(sizeof(float) * (size_t)nv);
    float *h_b = (float *)malloc(sizeof(float) * (size_t)nv);
    float *h_s0 = (float *)malloc(sizeof(float) * ssz);
    float *h_s = (float *)malloc(sizeof(float) * ssz);
    float *h_sref = (float *)malloc(sizeof(float) * ssz);
    float *h_o = (float *)malloc(sizeof(float) * (size_t)nvf);
    float *h_oref = (float *)malloc(sizeof(float) * (size_t)nvf);
    if (!h_q || !h_k || !h_v || !h_g || !h_b || !h_s0 || !h_s || !h_sref || !h_o || !h_oref) {
        printf("G15_SELFTEST|FAIL|host alloc\n"); return 1;
    }
    for (int i = 0; i < nkf; i++) { h_q[i] = frand(&seed) * 0.5f; h_k[i] = frand(&seed) * 0.5f; }
    for (int i = 0; i < nvf; i++)  h_v[i] = frand(&seed);
    for (int i = 0; i < nv; i++)  { h_g[i] = -0.05f - 0.1f * fabsf(frand(&seed)); /* g <= 0 */
                                    h_b[i] = 0.5f + 0.25f * frand(&seed); }
    for (size_t i = 0; i < ssz; i++) h_s0[i] = frand(&seed) * 0.05f;

    float *d_q, *d_k, *d_v, *d_g, *d_b, *d_sm[G15_NMODE], *d_o, *d_sinit;
    CUCHK(cudaMalloc(&d_q, sizeof(float) * (size_t)nkf));
    CUCHK(cudaMalloc(&d_k, sizeof(float) * (size_t)nkf));
    CUCHK(cudaMalloc(&d_v, sizeof(float) * (size_t)nvf));
    CUCHK(cudaMalloc(&d_g, sizeof(float) * (size_t)nv));
    CUCHK(cudaMalloc(&d_b, sizeof(float) * (size_t)nv));
    for (int m = 0; m < G15_NMODE; m++) CUCHK(cudaMalloc(&d_sm[m], sizeof(float) * ssz));
    CUCHK(cudaMalloc(&d_sinit, sizeof(float) * ssz));
    CUCHK(cudaMalloc(&d_o, sizeof(float) * (size_t)nvf));

    CUCHK(cudaMemcpy(d_q, h_q, sizeof(float) * (size_t)nkf, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(d_k, h_k, sizeof(float) * (size_t)nkf, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(d_v, h_v, sizeof(float) * (size_t)nvf, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(d_g, h_g, sizeof(float) * (size_t)nv, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(d_b, h_b, sizeof(float) * (size_t)nv, cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(d_sinit, h_s0, sizeof(float) * ssz, cudaMemcpyHostToDevice));

    int rc = 0;
    /* ---- 1. the bitwise comparison ----------------------------------------
     * Three independent carried states, stepped together: step k of mode 1 and
     * of mode 2 is compared against step k of mode 0, so a divergence is caught
     * at the step it appears in rather than being averaged away. */
    for (int m = 0; m < G15_NMODE; m++)
        CUCHK(cudaMemcpy(d_sm[m], d_sinit, sizeof(float) * ssz, cudaMemcpyDeviceToDevice));

    for (int st = 0; st < steps; st++) {
        for (int mode = 0; mode < G15_NMODE; mode++)
            orn_dn_state_var(d_q, d_k, d_v, d_g, d_b, d_sm[mode], d_o, nk, nv, Sd, mode);
        CUCHK(cudaGetLastError());
        CUCHK(cudaDeviceSynchronize());
        for (int mode = 0; mode < G15_NMODE; mode++) {
            CUCHK(cudaMemcpy(h_s, d_sm[mode], sizeof(float) * ssz, cudaMemcpyDeviceToHost));
            CUCHK(cudaMemcpy(h_o, d_o, sizeof(float) * (size_t)nvf, cudaMemcpyDeviceToHost));
            if (mode == 0) {
                memcpy(h_sref, h_s, sizeof(float) * ssz);
                memcpy(h_oref, h_o, sizeof(float) * (size_t)nvf);
                printf("G15_SELFTEST|ref|mode=0|step=%d|s00=%.6e|o00=%.6e\n",
                       st, h_s[0], h_o[0]);
                continue;
            }
            const int cs = memcmp(h_sref, h_s, sizeof(float) * ssz);
            const int co = memcmp(h_oref, h_o, sizeof(float) * (size_t)nvf);
            /* a memcmp mismatch on +0.0 vs -0.0 would be a false alarm; both
             * views are printed so it can be told apart from a real difference */
            int first_bad = -1;
            double max_rel = 0.0;
            for (size_t i = 0; i < ssz; i++)
                if (memcmp(&h_sref[i], &h_s[i], sizeof(float)) != 0) {
                    if (first_bad < 0) first_bad = (int)i;
                    const double a = (double)h_sref[i], b = (double)h_s[i];
                    const double dd = fabs(b - a) / (fabs(a) > 1e-30 ? fabs(a) : 1e-30);
                    if (dd > max_rel) max_rel = dd;
                }
            for (size_t i = 0; i < (size_t)nvf; i++)
                if (memcmp(&h_oref[i], &h_o[i], sizeof(float)) != 0) {
                    if (first_bad < 0) first_bad = (int)i;
                    const double a = (double)h_oref[i], b = (double)h_o[i];
                    const double dd = fabs(b - a) / (fabs(a) > 1e-30 ? fabs(a) : 1e-30);
                    if (dd > max_rel) max_rel = dd;
                }
            const int ok = (cs == 0 && co == 0);
            printf("G15_SELFTEST|%s|mode=%d(%s)|step=%d|memcmp_s=%d|memcmp_o=%d|"
                   "first_bad=%d|max_rel=%.3e\n",
                   ok ? "BITEXACT" : "MISMATCH", mode, orn_dn_state_mode_name(mode), st, cs, co, first_bad, max_rel);
            if (!ok) rc = 1;
        }
    }
    if (rc != 0) {
        printf("G15_SELFTEST|summary|status=FAIL\n");
        return rc;
    }

    /* ---- 2. timing, same buffers, back to back --------------------------- */
    const int reps = 200;
    for (int mode = 0; mode < G15_NMODE; mode++) {
        cudaEvent_t e0, e1;
        CUCHK(cudaEventCreate(&e0)); CUCHK(cudaEventCreate(&e1));
        /* warm up */
        for (int r = 0; r < 20; r++) orn_dn_state_var(d_q, d_k, d_v, d_g, d_b, d_sm[0], d_o, nk, nv, Sd, mode);
        CUCHK(cudaDeviceSynchronize());
        CUCHK(cudaEventRecord(e0, 0));
        for (int r = 0; r < reps; r++) orn_dn_state_var(d_q, d_k, d_v, d_g, d_b, d_sm[0], d_o, nk, nv, Sd, mode);
        CUCHK(cudaEventRecord(e1, 0));
        CUCHK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUCHK(cudaEventElapsedTime(&ms, e0, e1));
        const double per_layer = (double)ms / (double)reps;
        /* passes over s, fp32: mode 0 = 3R+2W, modes 1-2 = 2R+2W, slab = 1R+1W */
        const double passes = (mode == 0) ? 5.0 : ((mode >= 3) ? 2.0 : 4.0);
        const double bytes = passes * 4.0 * (double)ssz;
        printf("G15_SELFTEST|time|mode=%d(%s)|ms_per_call=%.4f|GB_per_s=%.1f\n",
               mode, orn_dn_state_mode_name(mode), per_layer, (bytes / (per_layer * 1e-3)) / 1e9);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    /* ---- 3. G19: beta + alpha + gate, one launch vs the original three ---
     * three seeds, the real per-card shape; a mismatch here is a FAIL of the
     * whole selftest, because the fused path is only allowed to exist if it
     * reproduces the original bit for bit. */
    {
        const unsigned seeds[3] = { 20260101u, 777u, 424242u };
        for (int i = 0; i < 3; i++)
            if (ba1_test(nv, 2048, seeds[i]) != 0) rc = 1;
        if (rc != 0) { printf("G15_SELFTEST|summary|status=FAIL\n"); return rc; }
    }

    printf("G15_SELFTEST|summary|status=PASS\n");
    return 0;
}