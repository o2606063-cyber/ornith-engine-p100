/* attn_prof.cu -- G15: sub-segment timeline inside the attn sub-layer.
 * See attn_prof.cuh for why this exists and what it may not cost.
 *
 * Output lines (all stderr, ASCII):
 *   ATTN_PROF|pos=%d|tok=%ld|card=%d|seg=%s|dev=%.3f|host=%.3f|n=%ld
 *       one line per segment, first token only (the per-token shape)
 *   ATTN_PROF_AVG|tokens=%ld|seg=%s|dev0=%.3f|dev1=%.3f|host0=%.3f|host1=%.3f|
 *       |n0=%.1f|n1=%.1f|starv0=%.3f|starv1=%.3f|per_layer0=%.3f|per_layer1=%.3f
 *       averaged per token; per_layer divides by that segment's marker count
 *       (30 deltanet layers, 10 full-attn layers per token), which is the
 *       number to compare against the byte-based roofline.
 *   ATTN_PROF_SUM|card=%d|segs_dev=%.3f|segs_host=%.3f|recon_with_attn=%.3f
 *       segs_dev is the summed children; compare with TIME_ACCT_AVG seg=attn
 *       dev on the same run -- they must agree within 5%.
 *
 * ASCII only.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>

#include "attn_prof.cuh"

#define AP_CAP   512   /* markers per card per token: 40 layers * 9 + slack     */
#define AP_NDEV  4     /* device index slots (this box only ever uses 2)        */

int orn_ap_on = 0;

static const char *const ap_name[AP_NSEG_] = {
    "none",
    "dn_norm", "dn_qkv", "dn_conv", "dn_gate_z", "dn_qknrm", "dn_state",
    "dn_ngate", "dn_ssmout",
    "fn_norm", "fn_qkv", "fn_rope", "fn_kvwrite", "fn_scores", "fn_softmax",
    "fn_pv", "fn_gate", "fn_wo"
};

/* which segment is a delta-net one (30 layers) vs full attention (10) */
static int ap_is_dn(int seg)
{
    return seg > AP_NONE && seg < AP_FN_NORM;
}

static struct {
    int      on;
    int      cap;
    int      inited;
    int     *n;              /* [dev] markers recorded this token               */
    int     *open;           /* [dev] slot of the open marker, or -1            */
    int     *open_seg;       /* [dev] its segment id                            */
    int     *nest_err;       /* [dev] begin-while-open (must stay 0)            */
    int     *orphan;         /* [dev] end with nothing open (must stay 0)       */
    int    **seg;            /* [dev][cap]                                      */
    double **hs;             /* [dev][cap] host clock at begin                  */
    double **dev_ms;         /* [dev][cap] resolved device ms (relative to 0)   */
    cudaEvent_t *base;       /* [dev]                                          */
    cudaEvent_t **ev;        /* [dev][cap][2]                                   */
    double   dev[AP_NDEV][AP_NSEG_];
    double   host[AP_NDEV][AP_NSEG_];
    long     cnt[AP_NDEV][AP_NSEG_];
    double   acc_dev[AP_NDEV][AP_NSEG_];
    double   acc_host[AP_NDEV][AP_NSEG_];
    long     acc_cnt[AP_NDEV][AP_NSEG_];
    long     tok;
    int      detail_done;
} ap;

static double ap_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int ap_dev(void)
{
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= AP_NDEV) return -1;
    return d;
}

void orn_ap_free(void)
{
    int prev = -1;
    cudaGetDevice(&prev);
    if (!ap.inited) { ap.on = orn_ap_on = 0; return; }
    for (int d = 0; d < AP_NDEV; d++) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        if (ap.ev && ap.ev[d]) {
            for (int k = 0; k < ap.cap; k++) {
                if (ap.ev[d][k * 2 + 0]) cudaEventDestroy(ap.ev[d][k * 2 + 0]);
                if (ap.ev[d][k * 2 + 1]) cudaEventDestroy(ap.ev[d][k * 2 + 1]);
            }
            free(ap.ev[d]);
        }
        if (ap.base && ap.base[d]) cudaEventDestroy(ap.base[d]);
        if (ap.seg)  free(ap.seg[d]);
        if (ap.hs)   free(ap.hs[d]);
        if (ap.dev_ms) free(ap.dev_ms[d]);
    }
    free(ap.n); free(ap.open); free(ap.open_seg);
    free(ap.nest_err); free(ap.orphan);
    free(ap.seg); free(ap.hs); free(ap.dev_ms); free(ap.base); free(ap.ev);
    memset(&ap, 0, sizeof(ap));
    ap.inited = 0;
    orn_ap_on = 0;
    if (prev >= 0) cudaSetDevice(prev);
}

void orn_ap_init(void)
{
    const char *e = getenv("ORNITH_ATTN_PROF");
    int want = (e && e[0] >= '1' && e[0] <= '2') ? (e[0] - '0') : 0;
    orn_ap_on = want;
    if (!want) return;

    int prev = -1;
    cudaGetDevice(&prev);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        orn_ap_on = 0;
        return;
    }
    if (ndev > AP_NDEV) ndev = AP_NDEV;
    ap.cap = AP_CAP;
    ap.on  = want;

    ap.n        = (int *)calloc((size_t)AP_NDEV, sizeof(int));
    ap.open     = (int *)calloc((size_t)AP_NDEV, sizeof(int));
    ap.open_seg = (int *)calloc((size_t)AP_NDEV, sizeof(int));
    ap.nest_err = (int *)calloc((size_t)AP_NDEV, sizeof(int));
    ap.orphan   = (int *)calloc((size_t)AP_NDEV, sizeof(int));
    ap.seg      = (int **)calloc((size_t)AP_NDEV, sizeof(int *));
    ap.hs       = (double **)calloc((size_t)AP_NDEV, sizeof(double *));
    ap.dev_ms   = (double **)calloc((size_t)AP_NDEV, sizeof(double *));
    ap.base     = (cudaEvent_t *)calloc((size_t)AP_NDEV, sizeof(cudaEvent_t));
    ap.ev       = (cudaEvent_t **)calloc((size_t)AP_NDEV, sizeof(cudaEvent_t *));
    if (!ap.n || !ap.open || !ap.open_seg || !ap.nest_err || !ap.orphan ||
        !ap.seg || !ap.hs || !ap.dev_ms || !ap.base || !ap.ev) {
        fprintf(stderr, "INFO|g15_attn_prof|disabled (host alloc failed)\n");
        orn_ap_free();
        orn_ap_on = 0;
        return;
    }

    for (int d = 0; d < ndev; d++) {
        ap.open[d] = -1;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        ap.seg[d]    = (int *)calloc((size_t)ap.cap, sizeof(int));
        ap.hs[d]     = (double *)calloc((size_t)ap.cap, sizeof(double));
        ap.dev_ms[d] = (double *)calloc((size_t)ap.cap, sizeof(double));
        ap.ev[d]     = (cudaEvent_t *)calloc((size_t)ap.cap * 2u, sizeof(cudaEvent_t));
        if (!ap.seg[d] || !ap.hs[d] || !ap.dev_ms[d] || !ap.ev[d]) {
            fprintf(stderr, "INFO|g15_attn_prof|disabled (card %d alloc)\n", d);
            orn_ap_free();
            orn_ap_on = 0;
            return;
        }
        if (cudaEventCreateWithFlags(&ap.base[d], cudaEventDefault) != cudaSuccess) {
            fprintf(stderr, "INFO|g15_attn_prof|disabled (card %d base event)\n", d);
            orn_ap_free();
            orn_ap_on = 0;
            return;
        }
        for (int k = 0; k < ap.cap; k++) {
            if (cudaEventCreateWithFlags(&ap.ev[d][k * 2 + 0], cudaEventDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ap.ev[d][k * 2 + 1], cudaEventDefault) != cudaSuccess) {
                fprintf(stderr, "INFO|g15_attn_prof|disabled (card %d event %d)\n", d, k);
                orn_ap_free();
                orn_ap_on = 0;
                return;
            }
        }
    }
    ap.inited = 1;
    if (prev >= 0) cudaSetDevice(prev);
    fprintf(stderr, "INFO|g15_attn_prof|mode=%d|cap=%d|dev=%d\n", want, ap.cap, ndev);
    fflush(stderr);
}

void orn_ap_begin_(int seg)
{
    const int d = ap_dev();
    if (d < 0) return;
    if (ap.open[d] >= 0) { ap.nest_err[d]++; return; }
    if (ap.n[d] >= ap.cap) return;
    const int k = ap.n[d]++;
    ap.seg[d][k]   = seg;
    ap.hs[d][k]    = ap_now();
    ap.open[d]     = k;
    ap.open_seg[d] = seg;
    cudaEventRecord(ap.ev[d][k * 2 + 0], 0);
}

void orn_ap_end_(int seg)
{
    const int d = ap_dev();
    if (d < 0) return;
    const int k = ap.open[d];
    if (k < 0) { ap.orphan[d]++; return; }
    if (ap.seg[d][k] != seg) { ap.orphan[d]++; return; }
    cudaEventRecord(ap.ev[d][k * 2 + 1], 0);
    ap.host[d][seg] += (ap_now() - ap.hs[d][k]) * 1e3;
    ap.cnt[d][seg]++;
    ap.open[d] = -1;
}

void orn_ap_flush(int pos)
{
    if (!ap.on || !ap.inited) return;
    const int detail = !ap.detail_done;
    int prev = -1;
    cudaGetDevice(&prev);
    for (int d = 0; d < AP_NDEV; d++) {
        const int n = ap.n[d];
        if (n <= 0) continue;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        /* one sync per card: the last end event implies every earlier one done */
        if (cudaEventSynchronize(ap.ev[d][(n - 1) * 2 + 1]) != cudaSuccess) {
            fprintf(stderr, "ATTN_PROF|card=%d|events_incomplete|pos=%d\n", d, pos);
            continue;
        }
        for (int k = 0; k < n; k++) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, ap.ev[d][k * 2 + 0], ap.ev[d][k * 2 + 1]) != cudaSuccess)
                ms = 0.f;
            ap.dev_ms[d][k] = (double)ms;
            const int s = ap.seg[d][k];
            if (s > AP_NONE && s < AP_NSEG_) ap.dev[d][s] += (double)ms;
        }
        if (ap.nest_err[d] || ap.orphan[d])
            fprintf(stderr, "ATTN_PROF|card=%d|WARN|nest_err=%d|orphan=%d|pos=%d\n",
                    d, ap.nest_err[d], ap.orphan[d], pos);
        if (detail) {
            for (int s = 1; s < AP_NSEG_; s++) {
                if (ap.cnt[d][s] == 0 && ap.dev[d][s] == 0.0) continue;
                fprintf(stderr,
                        "ATTN_PROF|pos=%d|card=%d|seg=%-10s|dev=%7.3f|host=%7.3f|n=%3ld\n",
                        pos, d, ap_name[s], ap.dev[d][s], ap.host[d][s], ap.cnt[d][s]);
            }
            double sd = 0.0, sh = 0.0;
            for (int s = 1; s < AP_NSEG_; s++) { sd += ap.dev[d][s]; sh += ap.host[d][s]; }
            fprintf(stderr, "ATTN_PROF|pos=%d|card=%d|segs_dev=%.3f|segs_host=%.3f|%s\n",
                    pos, d, sd, sh, "sum_of_children");
        }
        for (int s = 0; s < AP_NSEG_; s++) {
            ap.acc_dev[d][s]  += ap.dev[d][s];
            ap.acc_host[d][s] += ap.host[d][s];
            ap.acc_cnt[d][s]  += ap.cnt[d][s];
            ap.dev[d][s] = 0.0; ap.host[d][s] = 0.0; ap.cnt[d][s] = 0;
        }
        ap.n[d] = 0;
        ap.open[d]     = -1;
        ap.open_seg[d] = AP_NONE;
        ap.nest_err[d] = 0;
        ap.orphan[d]   = 0;
    }
    if (detail) { ap.detail_done = 1; }
    ap.tok++;
    if (prev >= 0) cudaSetDevice(prev);
    fflush(stderr);
}

void orn_ap_summary(void)
{
    if (!ap.on || !ap.inited || ap.tok <= 0) return;
    const double nt = (double)ap.tok;
    fprintf(stderr, "ATTN_PROF_AVG|tokens=%ld|note=ms per token, per_layer = dev/count\n", ap.tok);
    for (int s = 1; s < AP_NSEG_; s++) {
        double d0 = ap.acc_dev[0][s] / nt, d1 = ap.acc_dev[1][s] / nt;
        double h0 = ap.acc_host[0][s] / nt, h1 = ap.acc_host[1][s] / nt;
        double n0 = (double)ap.acc_cnt[0][s] / nt, n1 = (double)ap.acc_cnt[1][s] / nt;
        if (d0 == 0.0 && d1 == 0.0 && h0 == 0.0 && h1 == 0.0) continue;
        fprintf(stderr,
                "ATTN_PROF_AVG|seg=%-10s|dev0=%7.3f|dev1=%7.3f|host0=%7.3f|host1=%7.3f|"
                "n0=%5.1f|n1=%5.1f|starv0=%7.3f|starv1=%7.3f|per_layer0=%7.4f|"
                "per_layer1=%7.4f|kind=%s\n",
                ap_name[s], d0, d1, h0, h1, n0, n1,
                h0 > d0 ? h0 - d0 : 0.0, h1 > d1 ? h1 - d1 : 0.0,
                n0 > 0.0 ? d0 / n0 : 0.0, n1 > 1e-9 ? d1 / n1 : 0.0,
                ap_is_dn(s) ? "deltanet" : "fullattn");
    }
    for (int d = 0; d < AP_NDEV; d++) {
        double sd = 0.0, sh = 0.0;
        for (int s = 1; s < AP_NSEG_; s++) { sd += ap.acc_dev[d][s]; sh += ap.acc_host[d][s]; }
        if (sd == 0.0 && sh == 0.0) continue;
        fprintf(stderr, "ATTN_PROF_SUM|card=%d|segs_dev=%.3f|segs_host=%.3f|"
                        "compare=TIME_ACCT_AVG seg=attn dev%d\n", d, sd / nt, sh / nt, d);
    }
    fflush(stderr);
}
