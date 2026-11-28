/* g39_kvscan.cu -- G39 bench: what ONE decode step of ONE full-attention layer
 * costs as a function of the position it has reached, for fp16 and fp32 KV.
 *
 * WHY this exists: filling a 512K context for real costs hours on this box
 * (prefill runs at decode speed, ~80 tok/s at short ctx), so an end-to-end
 * tok/s number at 512K cannot be measured inside a window.  What CAN be
 * measured cheaply is the only term that grows with the context: the KV scan
 * (B9a scores q.K over 0..pos and B9c PV accumulation).  This probe allocates a
 * real KV cache, writes nothing but the row at `pos`, and times
 * orn_attn_layer_decode end to end at several positions.
 *
 * The measured quantity is a whole layer (GEMVs + RoPE + scan), so the reported
 * `delta_ms` against the smallest position is the context-dependent part with
 * every position-independent launch and GEMV already cancelled out.  Multiply
 * by 10 (the number of full-attention layers) and add the measured short-context
 * token wall to get the composed per-token cost used in the G39 report.
 *
 * KV rows past the written position are zero (orn_kv_new memsets), so softmax
 * sees uniform scores -- numerically boring, which is what we want from a
 * bandwidth probe.  No weights are read from disk: the GEMV operands are
 * synthetic F32, so this builds and runs on ONE P100 with no model file.
 *
 *   make -f Makefile.g6 kvscan        -> bin/g39-kvscan
 *   ./bin/g39-kvscan --n-ctx 1048576 --type f16 --pos 4096,32768,131072,262144,524288
 *
 * ASCII only.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>

#include "common.cuh"
#include "attn.cuh"
#include "attn_prof.cuh"   /* G43: per-segment split (ORNITH_ATTN_PROF=1) */

#define KVSCAN_MAXPOS 32

static void die(const char *step, cudaError_t e)
{
    fprintf(stderr, "KVSCAN|status=FAIL|step=%s|err=%s\n", step, cudaGetErrorString(e));
    exit(2);
}

/* deterministic filler so two runs time the same bytes */
__global__ void fill_kernel(float *p, size_t n, float lo, float hi, unsigned seed)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned s = (unsigned)(i * 2654435761u) ^ (seed * 2246822519u);
    s ^= s >> 13; s *= 1274126177u; s ^= s >> 16;
    const float u = (float)(s & 0xffffff) / (float)0xffffff;
    p[i] = lo + (hi - lo) * u;
}

static float *dev_fill(size_t n, float lo, float hi, unsigned seed)
{
    float *p = NULL;
    if (cudaMalloc(&p, sizeof(float) * n) != cudaSuccess) die("cudaMalloc", cudaGetLastError());
    const int threads = 256;
    fill_kernel<<<(unsigned)((n + threads - 1) / threads), threads>>>(p, n, lo, hi, seed);
    if (cudaDeviceSynchronize() != cudaSuccess) die("fill_kernel", cudaGetLastError());
    return p;
}

/* returns per-call ms */
static double time_pos(const orn_attn_w *w, const float *x, float *out, void *kv,
                       int layer, int pos, struct orn_attn_ws *ws, int n_head,
                       int n_head_kv, int hd, int nrot, const float *invf, float eps,
                       int reps)
{
    const int ne = 2048;
    /* warm-up: also writes the KV row, so the timed calls see a settled cache */
    for (int i = 0; i < 2; i++) {
        const int rc = orn_attn_layer_decode(w, x, 0, out, kv, layer, pos, ws, ne,
                                            n_head, n_head_kv, hd, nrot, invf, eps);
        if (rc != 0) {
            fprintf(stderr, "KVSCAN|status=FAIL|step=decode|pos=%d|rc=%d\n", pos, rc);
            exit(3);
        }
    }
    cudaEvent_t e0, e1;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
        die("eventCreate", cudaGetLastError());
    cudaEventRecord(e0, 0);
    for (int i = 0; i < reps; i++) {
        const int rc = orn_attn_layer_decode(w, x, 0, out, kv, layer, pos, ws, ne,
                                            n_head, n_head_kv, hd, nrot, invf, eps);
        if (rc != 0) {
            fprintf(stderr, "KVSCAN|status=FAIL|step=decode|pos=%d|rc=%d\n", pos, rc);
            exit(3);
        }
    }
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double)ms / (double)reps;
}

int main(int argc, char **argv)
{
    int n_ctx = 1048576;
    int kvtype = ORN_KV_F16;
    int reps = 12;
    int n_pos = 0;
    int poslist[KVSCAN_MAXPOS];

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n-ctx") && i + 1 < argc)      n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc)  reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--type") && i + 1 < argc) {
            const char *t = argv[++i];
            kvtype = (t[0] == 'f' && t[1] == '1') ? ORN_KV_F16 : ORN_KV_F32;
        } else if (!strcmp(argv[i], "--pos") && i + 1 < argc) {
            char *s = argv[++i];
            char *tok = strtok(s, ",");
            while (tok && n_pos < KVSCAN_MAXPOS) {
                poslist[n_pos++] = atoi(tok);
                tok = strtok(NULL, ",");
            }
        } else {
            fprintf(stderr, "g39-kvscan: unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (n_pos == 0) {
        const int def[5] = { 4096, 32768, 131072, 524288, 1048576 };
        for (int i = 0; i < 5; i++) poslist[n_pos++] = def[i];
    }
    if (reps < 2) reps = 2;

    /* G43: with ORNITH_ATTN_PROF=1/2 the per-segment event table is resolved
     * once per position (n = warm-up + reps calls), printed as one
     * ATTN_PROF line per segment; per-call ms = dev/n.  Off = no change. */
    orn_ap_init();

    /* production per-card geometry of the full-attention layers */
    const int n_head = 8, n_head_kv = 1, hd = 256, nrot = 64, ne = 2048;
    const float eps = 1e-6f;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) die("cudaGetDevice", cudaGetLastError());
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) die("cudaGetDeviceProperties", cudaGetLastError());
    fprintf(stderr, "KVSCAN|device=%d|name=%s|sm=%d.%d|n_ctx=%d|type=%s|reps=%d|visible=%d\n",
            dev, prop.name, prop.major, prop.minor, n_ctx,
            (kvtype == ORN_KV_F16) ? "f16" : "f32", reps, 1);

    /* ---- operands: synthetic F32 weights at the production shapes --------- */
    const size_t nq = (size_t)ne * (size_t)(2 * n_head * hd);
    const size_t nkv = (size_t)ne * (size_t)(n_head_kv * hd);
    const size_t no = (size_t)(n_head * hd) * (size_t)ne;
    float *wq = dev_fill(nq, -0.05f, 0.05f, 11u);
    float *wk = dev_fill(nkv, -0.05f, 0.05f, 12u);
    float *wv = dev_fill(nkv, -0.05f, 0.05f, 13u);
    float *wo = dev_fill(no, -0.05f, 0.05f, 14u);
    float *bnorm = dev_fill((size_t)ne, 0.9f, 1.1f, 15u);
    float *qn = dev_fill((size_t)hd, 0.9f, 1.1f, 16u);
    float *kn = dev_fill((size_t)hd, 0.9f, 1.1f, 17u);
    float *x   = dev_fill((size_t)ne, -1.0f, 1.0f, 18u);
    float *out = dev_fill((size_t)ne, 0.0f, 0.0f, 19u);

    /* inv_freq: the model's own table shape (nrot/2 = 32) */
    float h_invf[64];
    const int half = nrot / 2;
    for (int j = 0; j < half; j++)
        h_invf[j] = (float)pow(10000000.0, -(double)j / (double)half);
    float *dinvf = NULL;
    if (cudaMalloc(&dinvf, sizeof(float) * (size_t)half) != cudaSuccess) die("malloc invf", cudaGetLastError());
    if (cudaMemcpy(dinvf, h_invf, sizeof(float) * (size_t)half, cudaMemcpyHostToDevice) != cudaSuccess)
        die("memcpy invf", cudaGetLastError());

    orn_attn_w w;
    memset(&w, 0, sizeof(w));
    w.wq = wq; w.type_q = ORN_T_F32;
    w.wk = wk; w.type_k = ORN_T_F32;
    w.wv = wv; w.type_v = ORN_T_F32;
    w.wo = wo; w.type_o = ORN_T_F32;
    w.attn_norm = bnorm;
    w.q_norm = qn;
    w.k_norm = kn;

    struct orn_attn_ws *ws = orn_attn_ws_new(n_ctx, n_head, n_head_kv, hd, ne);
    if (!ws) { fprintf(stderr, "KVSCAN|status=FAIL|step=ws_new\n"); return 4; }
    if (orn_attn_ws_set_inv_freq(ws, h_invf, nrot) != 0) {
        fprintf(stderr, "KVSCAN|status=FAIL|step=set_inv_freq\n");
        return 4;
    }
    /* ONE slot: the probe needs no layer table, so kvcache keeps the 1-slot
     * (untrimmed) layout and the scan cost per layer is the production one. */
    void *kv = orn_kv_new(1, n_ctx, n_head_kv, hd, kvtype);
    if (!kv) { fprintf(stderr, "KVSCAN|status=FAIL|step=kv_new\n"); return 4; }

    double ms[KVSCAN_MAXPOS];
    for (int i = 0; i < n_pos; i++) {
        const int p = poslist[i];
        if (p < 0 || p >= n_ctx) {
            fprintf(stderr, "KVSCAN|status=SKIP|pos=%d|reason=pos>=n_ctx(%d)\n", p, n_ctx);
            ms[i] = -1.0;
            continue;
        }
        ms[i] = time_pos(&w, x, out, kv, 0, p, ws, n_head, n_head_kv, hd, nrot,
                         dinvf, eps, reps);
        if (orn_ap_on) orn_ap_flush(p);   /* G43: per-segment split, opt-in */
        /* bytes touched by the scan in this one layer, both directions */
        const double bytes = 2.0 * (double)(p + 1) * (double)(n_head_kv * hd) *
                             ((kvtype == ORN_KV_F16) ? 2.0 : 4.0);
        fprintf(stderr, "KVSCAN|type=%s|pos=%d|layer_call_ms=%.4f|scan_bytes=%.0f|"
                        "scan_gbs=%.1f\n",
                (kvtype == ORN_KV_F16) ? "f16" : "f32", p, ms[i], bytes,
                (ms[i] > 0.0) ? (bytes / (ms[i] * 1e-3) / 1e9) : 0.0);
    }

    /* delta against the smallest measured position = the context term */
    int base = -1;
    for (int i = 0; i < n_pos; i++) if (ms[i] >= 0.0) { base = i; break; }
    if (base >= 0) {
        for (int i = 0; i < n_pos; i++) {
            if (ms[i] < 0.0) continue;
            fprintf(stderr, "KVSCAN|delta|type=%s|pos=%d|vs_pos=%d|delta_ms=%.4f|"
                            "x10_layers_ms=%.3f\n",
                    (kvtype == ORN_KV_F16) ? "f16" : "f32", poslist[i],
                    poslist[base], ms[i] - ms[base], 10.0 * (ms[i] - ms[base]));
        }
    }
    fprintf(stderr, "KVSCAN|status=PASS\n");

    orn_kv_free(kv);
    orn_attn_ws_free(ws);
    cudaFree(wq); cudaFree(wk); cudaFree(wv); cudaFree(wo);
    cudaFree(bnorm); cudaFree(qn); cudaFree(kn); cudaFree(x); cudaFree(out);
    cudaFree(dinvf);
    return 0;
}
