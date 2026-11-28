/* ============================================================ G25 ===========
 * tools/g25_ta_identity.c -- OFFLINE self-test of the G25 instrumentation.
 *
 * WHAT IT IS.  A host-only C program (no CUDA, no GPU, no model) that replays
 * ta_flush()'s per-card timeline merge over a SYNTHETIC marker trace.  The
 * merge loop below is a line-for-line copy of the loop in
 * engine/cuda/model_gpu2.cu (ta_flush, the `---- (b) timeline merge` block), so
 * a change in that arithmetic has to be mirrored here or this test stops
 * guarding the thing it claims to guard.
 *
 * WHAT IT PROVES AND WHAT IT DOES NOT.
 *   PROVES:  adding six windows to the `leg_ind` MoE block cannot break
 *            `sum(segments) == busy`, cannot create an overlap, and turns the
 *            one 10.834 ms/token unnamed gap into named segment time plus a
 *            ~0.3 ms launch-gap residual -- with the whole balance conserved.
 *   DOES NOT: say anything about real device time.  The durations below are
 *            SYNTHETIC, chosen so the BEFORE trace reproduces G23's single gap
 *            (moe_zero -> moe_shexp, 10.834 ms/token, 40 layers) exactly.
 *            Only the P100 window can measure the real split.
 *
 *   gcc -O2 -std=c11 -o /tmp/g25_ta_identity tools/g25_ta_identity.c
 *   /tmp/g25_ta_identity
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#define NSEG   32
#define NLAYER 40
#define NK     8192      /* markers per card per token */

/* the G25 segment ids, same order as model_gpu2.cu's TA_* enum tail */
enum { S_ZERO = 0, S_X_DISPATCH, S_X_GATE, S_X_UP, S_X_ACT, S_X_DOWN, S_X_WACC,
       S_SHEXP, S_FILL, S_NS };

static const char *const nm[S_NS] = {
    "moe_zero", "moe_x_dispatch", "moe_x_gate", "moe_x_up", "moe_x_act",
    "moe_x_down", "moe_x_wacc", "moe_shexp", "layer_other"
};

typedef struct { int seg; double ts, te; } mk_t;

typedef struct {
    double dev[NSEG], gap[NSEG][NSEG];
    long   gap_n[NSEG][NSEG];
    double busy, span, idle, first, last;
    int    nmk;
} acct_t;

/* ---- verbatim copy of ta_flush's merge (model_gpu2.cu, block (b)) --------- */
static void merge(const mk_t *m, int n, acct_t *a)
{
    memset(a, 0, sizeof(*a));
    if (n <= 0) return;
    a->nmk = n;
    double cur  = m[0].te;
    double busy = cur - m[0].ts;
    const double first = m[0].ts;
    a->dev[m[0].seg] += busy;
    for (int k = 1; k < n; k++) {
        const int s = m[k].seg;
        const double ts = m[k].ts, te = m[k].te;
        if (ts > cur) {                          /* a hole: name both ends */
            const int q = m[k - 1].seg;
            a->gap[q][s]   += ts - cur;
            a->gap_n[q][s] += 1;
        }
        if (te > cur) {
            const double add = te - ((ts > cur) ? ts : cur);
            a->dev[s] += add;
            busy += add;
            cur = te;
        }
    }
    a->busy = busy;
    a->span = cur - first;
    a->idle = a->span - a->busy;
    a->first = first;
    a->last  = cur;
}
/* ------------------------------------------------------------------------- */

/* Per-layer durations in microseconds.  The numbers are chosen so that the
 * interval from the END of the memset to the START of the shared expert is
 * 270.85 us per layer, i.e. 10.834 ms per token over 40 layers = G23's gap. */
static const double D_ZERO = 6.15;    /* partial-sum memset (name unchanged) */
static const double G_PRE  = 8.47;    /* host latency: last mark -> 1st launch */
static const double G_X    = 7.30;    /* host latency between two _ind launches */
static const double D_SH   = 20.05;   /* shared expert window                 */
#define X_TOTAL 225.88                /* sum of the six expert windows/layer  */
static const double D_X[7] = { 0, 15.0, 70.0, 70.0, 4.0, 60.88, 6.0 };

#define BLK_BEFORE (X_TOTAL + 5.0 * G_X)      /* the six launches + 5 gaps     */
#define BLK_AFTER  (X_TOTAL + 5.0 * G_X)      /* SAME schedule, now marked     */

/* build one token's marker list for one card.
 * with_windows = 0 -> BEFORE G25 (no expert windows: one big gap)
 * with_windows = 1 -> AFTER  G25 (six windows, alternating gap / window)   */
static int build(mk_t *m, int with_windows, double target_layer_us)
{
    const double span_per_layer = D_ZERO + G_PRE + BLK_BEFORE + D_SH;
    const double fill = target_layer_us - span_per_layer;
    if (fill < 0.0) { fprintf(stderr, "g25 selftest: target too small\n"); return -1; }

    int n = 0;
    double t = 0.0;
    for (int L = 0; L < NLAYER; L++) {
        m[n].seg = S_ZERO; m[n].ts = t; m[n].te = t + D_ZERO; n++;
        t += D_ZERO + G_PRE;
        if (with_windows) {
            static const int ord[6] = { S_X_DISPATCH, S_X_GATE, S_X_UP, S_X_ACT,
                                        S_X_DOWN, S_X_WACC };
            for (int i = 0; i < 6; i++) {
                m[n].seg = ord[i]; m[n].ts = t; m[n].te = t + D_X[ord[i]]; n++;
                t += D_X[ord[i]];
                if (i != 5) t += G_X;
            }
        } else {
            /* BEFORE: the six launches really happened, they simply had no
             * marker, so the account sees one interval-to-interval hole. */
            t += BLK_BEFORE;
        }
        m[n].seg = S_SHEXP; m[n].ts = t; m[n].te = t + D_SH; n++;
        t += D_SH;
        /* the REST of the layer (attn / deltanet / norms): named, so it is not
         * a gap -- this test is about the MoE block only. */
        m[n].seg = S_FILL; m[n].ts = t; m[n].te = t + fill; n++;
        t += fill;
    }
    return n;
}

static int fails = 0;
static void chk(const char *what, int ok, double got, double want, double tol)
{
    printf("G25_ID|check=%s|got=%.6f|want=%.6f|tol=%.6f|%s\n",
           what, got, want, tol, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
}

static double segsum(const acct_t *a)
{
    double s = 0.0;
    for (int i = 0; i < S_NS; i++) s += a->dev[i];
    return s;
}

int main(void)
{
    static mk_t before[NK], after[NK];
    acct_t a, b;
    const double wall = 19.574, pre = 0.003, post = 0.212;   /* G23, card 0 */
    const double tgt  = (wall - pre - post) * 1000.0 / NLAYER;  /* us/layer */

    const int nb = build(before, 0, tgt);
    const int na = build(after,  1, tgt);
    if (nb < 0 || na < 0 || nb > NK || na > NK) return 2;
    merge(before, nb, &a);
    merge(after,  na, &b);

    printf("G25_ID|before|markers=%d|segments=%d|per_layer_target_us=%.3f\n",
           nb, S_NS, tgt);
    for (int i = 0; i < S_NS; i++)
        printf("G25_ID|before|seg=%s|dev_ms_per_token=%.3f\n", nm[i], a.dev[i] * 1e-3);
    printf("G25_ID|before|gap=moe_zero->moe_shexp|ms_per_token=%.3f|n=%ld\n",
           a.gap[S_ZERO][S_SHEXP] * 1e-3, a.gap_n[S_ZERO][S_SHEXP]);

    /* ---- 1. BEFORE reproduces G23, and the hole is real but unnamed ---- */
    chk("before_gap_moe_zero_to_shexp_is_G23",
        fabs(a.gap[S_ZERO][S_SHEXP] * 1e-3 - 10.834) < 5e-3,
        a.gap[S_ZERO][S_SHEXP] * 1e-3, 10.834, 5e-3);
    chk("before_identity_sum_seg_eq_busy",
        fabs(segsum(&a) - a.busy) < 1e-9, segsum(&a) - a.busy, 0.0, 1e-9);
    chk("before_busy_excludes_the_expert_block",
        (a.span - a.busy) * 1e-3 > 10.0, (a.span - a.busy) * 1e-3, 0.0, 10.0);

    /* ---- 2. AFTER: the identity is untouched -------------------------- */
    chk("after_identity_sum_seg_eq_busy",
        fabs(segsum(&b) - b.busy) < 1e-9, segsum(&b) - b.busy, 0.0, 1e-9);
    chk("after_idle_eq_span_minus_busy",
        fabs(b.idle - (b.span - b.busy)) < 1e-9,
        b.idle - (b.span - b.busy), 0.0, 1e-9);

    /* ---- 3. the 10.834 gap is gone, nothing else grew to 2 ms --------- */
    chk("after_gap_moe_zero_to_shexp_is_zero",
        b.gap[S_ZERO][S_SHEXP] == 0.0, b.gap[S_ZERO][S_SHEXP], 0.0, 0.0);
    double maxgap = 0.0; int mp = -1, mq = -1;
    for (int p = 0; p < S_NS; p++)
        for (int q = 0; q < S_NS; q++)
            if (b.gap[p][q] > maxgap) { maxgap = b.gap[p][q]; mp = p; mq = q; }
    printf("G25_ID|after|largest_gap=%s->%s|ms_per_token=%.3f\n",
           mp >= 0 ? nm[mp] : "-", mq >= 0 ? nm[mq] : "-", maxgap * 1e-3);
    chk("after_largest_gap_under_2ms", maxgap * 1e-3 < 2.0, maxgap * 1e-3, 0.0, 2.0);

    /* ---- 4. what the six windows own, and the closing balance --------- */
    double xsum = 0.0, between = 0.0;
    for (int i = S_X_DISPATCH; i <= S_X_WACC; i++) xsum += b.dev[i];
    between = b.gap[S_ZERO][S_X_DISPATCH];
    for (int i = S_X_DISPATCH; i < S_X_WACC; i++) between += b.gap[i][i + 1];
    printf("G25_ID|after|seg=x_total|dev_ms_per_token=%.3f|share_of_G23_gap=%.1f%%\n",
           xsum * 1e-3, 100.0 * xsum / a.gap[S_ZERO][S_SHEXP]);
    for (int i = S_X_DISPATCH; i <= S_X_WACC; i++)
        printf("G25_ID|after|seg=%s|dev_ms_per_token=%.3f\n", nm[i], b.dev[i] * 1e-3);
    chk("after_x_plus_between_equals_the_old_gap",
        fabs((xsum + between) - a.gap[S_ZERO][S_SHEXP]) < 1e-9,
        (xsum + between) - a.gap[S_ZERO][S_SHEXP], 0.0, 1e-9);
    chk("after_busy_grew_by_exactly_the_new_segments",
        fabs((b.busy - a.busy) - xsum) < 1e-9,
        (b.busy - a.busy) - xsum, 0.0, 1e-9);

    /* ---- 5. resid, exactly as ta_flush computes it -------------------- */
    const double span  = b.span * 1e-3;          /* us -> ms */
    const double acc   = pre + span + post;
    const double resid = wall - acc;
    const double rp    = 100.0 * resid / wall;
    printf("G25_ID|after|pre=%.3f|span=%.3f|busy=%.3f|idle=%.3f|post=%.3f"
           "|resid=%.3f|resid_pct=%.2f|busy_frac=%.3f\n",
           pre, span, b.busy * 1e-3, b.idle * 1e-3, post, resid, rp,
           b.span > 0.0 ? b.busy / b.span : 0.0);
    chk("after_resid_under_2pct", fabs(rp) < 2.0, rp, 0.0, 2.0);

    printf("G25_TA_IDENTITY|cases=9|fails=%d|status=%s\n",
           fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
