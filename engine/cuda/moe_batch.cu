/* moe_batch.cu -- G50: batched MoE helpers.  See moe_batch.cuh.
 *
 * Build: nvcc -O3 -std=c++17 -arch=sm_60 -c moe_batch.cu
 * ASCII only.
 */
#include "moe_batch.cuh"

#include <cstdio>

/* ------------------------------------------------------------------ count */
__global__ void moe_count_kernel(const int32_t *__restrict__ idx, int M, int k,
                                 int e0, int nlocal, int32_t *__restrict__ cnt)
{
    const long long n = (long long)M * k;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        const int gi = idx[i] - e0;
        if (gi >= 0 && gi < nlocal) atomicAdd(&cnt[gi], 1);
    }
}

/* offsets: one thread, nlocal <= 512 -- keeps the order canonical. */
__global__ void moe_offsets_kernel(const int32_t *__restrict__ cnt, int nlocal,
                                   int32_t *__restrict__ off,
                                   int32_t *__restrict__ cursor)
{
    if (threadIdx.x || blockIdx.x) return;
    int acc = 0;
    for (int e = 0; e < nlocal; e++) {
        off[e] = acc;
        cursor[e] = acc;
        acc += cnt[e];
    }
    off[nlocal] = acc;
}

/* ----------------------------------------------------------------- scatter */
__global__ void moe_scatter_in_kernel(const int32_t *__restrict__ idx,
                                      const float *__restrict__ wsel,
                                      int M, int k, int e0, int nlocal, int cap,
                                      const int32_t *__restrict__ off,
                                      int32_t *__restrict__ cursor,
                                      int32_t *__restrict__ tok,
                                      int32_t *__restrict__ slot,
                                      float *__restrict__ w)
{
    const long long n = (long long)M * k;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        const int t  = (int)(i / k);
        const int j  = (int)(i - (long long)t * k);
        const int gi = idx[i] - e0;
        if (gi < 0 || gi >= nlocal) continue;
        const int pos = atomicAdd(&cursor[gi], 1);
        /* tok/slot/w hold ONE ENTRY PER PAIR (M*k), not one per expert row:
         * `cap` is the per-expert row capacity and must not bound this index.
         * sum(cnt) <= M*k always, so this never drops a pair. */
        const int npair = M * k;
        if (pos < npair) {
            tok[pos]  = t;
            slot[pos] = gi * cap + (pos - off[gi]);
            w[pos]    = wsel[i];
        }
        (void)j;
    }
}

/* slot map: row pos of expert e -> its activation-slot row e*cap + r.
 * Recomputed from off/cnt instead of trusting the scatter order, so it is
 * correct no matter how the atomic ticket order came out. */
__global__ void moe_slot_fill_kernel(int32_t *__restrict__ slot,
                                     const int32_t *__restrict__ off,
                                     const int32_t *__restrict__ cnt,
                                     int cap, int nlocal)
{
    const int e = blockIdx.x;
    if (e >= nlocal) return;
    for (int r = threadIdx.x; r < cnt[e]; r += blockDim.x)
        slot[off[e] + r] = e * cap + r;
}

/* ----------------------------------------------------------------- swiglu */
__global__ void moe_swiglu_kernel(const float *__restrict__ g,
                                  const float *__restrict__ u,
                                  float *__restrict__ act, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const float x = g[i];
        act[i] = (x / (1.0f + __expf(-x))) * u[i];
    }
}

/* --------------------------------------------------------------- gather X */
__global__ void moe_gather_x_kernel(const float *__restrict__ X,
                                    const int32_t *__restrict__ tok,
                                    const int32_t *__restrict__ off,
                                    const int32_t *__restrict__ cnt,
                                    float *__restrict__ Xg, int cap, int K)
{
    const int e = blockIdx.y;
    const int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= cnt[e]) return;
    const int t = tok[off[e] + r];
    const float *src = X + (size_t)t * K;
    float *dst = Xg + (size_t)((size_t)e * cap + r) * K;
    for (int c = threadIdx.x; c < K; c += blockDim.x) dst[c] = src[c];
}

/* ------------------------------------------------------- scatter out (add) */
__global__ void moe_scatter_out_kernel(const float *__restrict__ Dg,
                                       const int32_t *__restrict__ tok,
                                       const float *__restrict__ w,
                                       const int32_t *__restrict__ off,
                                       const int32_t *__restrict__ cnt,
                                       float *__restrict__ Y, int cap,
                                       int M, int ncol)
{
    const int e = blockIdx.z;
    const int r = blockIdx.y;
    if (r >= cnt[e]) return;
    const int t = tok[off[e] + r];
    const float ww = w[off[e] + r];
    const float *src = Dg + (size_t)((size_t)e * cap + r) * ncol;
    float *dst = Y + (size_t)t * ncol;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncol;
         c += gridDim.x * blockDim.x)
        atomicAdd(&dst[c], ww * src[c]);
}


/* ================================================== G73: padded-prefix group
 * The G72 group gave EVERY expert the same `cap` rows and `cap` tracked the
 * busiest expert (maxcnt ~ 0.96*n here), so the activation buffers grew as
 * 128*maxcnt rows -- 3968*128 at n=4096, 6.2 GB, OOM.  G73 addresses the rows
 * through a per-expert PADDED PREFIX instead:
 *
 *     padoff[e] = sum_{f<e} ceil(cnt[f]/128)*128 ,  padoff[nlocal] = rows
 *
 * so the buffer carries the routed pairs plus <128 slack rows per expert
 * (<= 16256 in total) and does not depend on how lopsided the router is.
 * padoff is built on the HOST from the cnt[] readback the caller already pays
 * for, so nothing is estimated and no extra kernel is added.
 * ------------------------------------------------------------------------- */

int orn_moe_count(const int32_t *idx, int M, int k, int e0, int nlocal,
                  int32_t *cnt, cudaStream_t stream)
{
    if (!idx || !cnt) return -1;
    if (M < 1 || k < 1 || nlocal < 1) return -1;
    cudaMemsetAsync(cnt, 0, sizeof(int32_t) * (size_t)(nlocal + 1), stream);
    const long long n = (long long)M * k;
    const int thr = 256;
    long long bl = (n + thr - 1) / thr;
    if (bl > 4096) bl = 4096;
    if (bl < 1) bl = 1;
    moe_count_kernel<<<(int)bl, thr, 0, stream>>>(idx, M, k, e0, nlocal, cnt);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int orn_moe_pad_off(const int32_t *h_cnt, int nlocal, int32_t *h_padoff,
                    int32_t *h_off, int *rows)
{
    if (!h_cnt || !h_padoff || !rows) return -1;
    if (nlocal < 1) return -1;
    int acc = 0, pad = 0;
    for (int e = 0; e < nlocal; e++) {
        if (h_off) h_off[e] = acc;
        acc += h_cnt[e];
        h_padoff[e] = pad;
        pad += ((h_cnt[e] + 127) / 128) * 128;
    }
    if (h_off) h_off[nlocal] = acc;
    h_padoff[nlocal] = pad;
    *rows = pad;
    return 0;
}

/* cursor[e] must start at off[e]: reset it from off, not from cnt. */
__global__ void moe_cursor_reset_kernel(const int32_t *__restrict__ off,
                                        int32_t *__restrict__ cursor, int nlocal)
{
    if (threadIdx.x || blockIdx.x) return;
    for (int e = 0; e < nlocal; e++) cursor[e] = off[e];
}

__global__ void moe_scatter_in_pad_kernel(const int32_t *__restrict__ idx,
                                          const float *__restrict__ wsel,
                                          int M, int k, int e0, int nlocal,
                                          const int32_t *__restrict__ off,
                                          int32_t *__restrict__ cursor,
                                          const int32_t *__restrict__ padoff,
                                          int32_t *__restrict__ tok,
                                          int32_t *__restrict__ slot,
                                          int32_t *__restrict__ pdst,
                                          float *__restrict__ w)
{
    const long long n = (long long)M * k;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        const int t  = (int)(i / k);
        const int gi = idx[i] - e0;
        if (gi < 0 || gi >= nlocal) {          /* the other card owns it */
            if (pdst) pdst[i] = -1;
            continue;
        }
        const int pos = atomicAdd(&cursor[gi], 1);
        const int row = padoff[gi] + (pos - off[gi]);
        if (pos < (int)n) {
            tok[pos]  = t;
            slot[pos] = row;
            w[pos]    = wsel[i];
            if (pdst) pdst[i] = row;
        } else if (pdst) {
            pdst[i] = -1;
        }
    }
}

int orn_moe_fill_pad(const int32_t *idx, const float *wsel, int M, int k,
                     int e0, int nlocal, const int32_t *off,
                     const int32_t *padoff, int32_t *cursor, int32_t *tok,
                     int32_t *slot, int32_t *pdst, float *w,
                     cudaStream_t stream)
{
    if (!idx || !wsel || !off || !padoff || !cursor || !tok || !slot || !w)
        return -1;
    if (M < 1 || k < 1 || nlocal < 1) return -1;
    const long long n = (long long)M * k;
    const int thr = 256;
    long long bl = (n + thr - 1) / thr;
    if (bl > 4096) bl = 4096;
    if (bl < 1) bl = 1;
    moe_cursor_reset_kernel<<<1, 1, 0, stream>>>(off, cursor, nlocal);
    if (cudaGetLastError() != cudaSuccess) return -2;
    moe_scatter_in_pad_kernel<<<(int)bl, thr, 0, stream>>>(idx, wsel, M, k, e0,
                                                           nlocal, off, cursor,
                                                           padoff, tok, slot,
                                                           pdst, w);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

/* ---- G73: the routed epilogue, in ASCENDING top-k order ------------------
 * Y[t] = sum_j fmaf(w[t*k+j], Dg[pdst[t*k+j]][:]) for j = 0 .. k-1, skipping
 * the pairs the other card owns (pdst == -1).
 *
 * This is the association order the per-position g6_moe() uses -- it walks the
 * top-k ids ascending and accumulates `out += w*down` with the same fmaf form
 * -- so a token's routed partial produced here is bit-for-bit the reference's
 * and only the two-card reduction (unchanged) remains.  The atomicAdd scatter
 * this replaces added the k terms in whatever order the atomic tickets came
 * out; at n=2048 that fp32 difference was amplified by the delta-net
 * recurrence and flipped the GEN32 stream at position 4.
 * Deterministic by construction: the loop order is the pair index order, so
 * the ticket order can no longer reach the arithmetic at all. */
__global__ void moe_acc_rows_kernel(float *__restrict__ Y,
                                    const float *__restrict__ Dg,
                                    const int32_t *__restrict__ pdst,
                                    const float *__restrict__ wsel,
                                    int k, int ncol)
{
    const int t   = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const int32_t *pi = pdst + (size_t)t * (size_t)k;
    const float   *wi = wsel + (size_t)t * (size_t)k;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        const int r = pi[j];
        if (r < 0) continue;
        acc = fmaf(wi[j], Dg[(size_t)r * (size_t)ncol + (size_t)col], acc);
    }
    Y[(size_t)t * (size_t)ncol + (size_t)col] = acc;
}

int orn_moe_acc_rows(float *Y, const float *Dg, const int32_t *pdst,
                     const float *wsel, int n, int k, int ncol,
                     cudaStream_t stream)
{
    if (!Y || !Dg || !pdst || !wsel) return -1;
    if (n < 1 || k < 1 || ncol < 1) return -1;
    const int tx = 128;
    dim3 grd((ncol + tx - 1) / tx, n, 1);
    moe_acc_rows_kernel<<<grd, tx, 0, stream>>>(Y, Dg, pdst, wsel, k, ncol);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

/* --------------------------------------------------------------- entries */
int orn_moe_group(const int32_t *idx, const float *wsel, int M, int k,
                  int e0, int nlocal, int cap,
                  int32_t *cnt, int32_t *off, int32_t *cursor,
                  int32_t *tok, int32_t *slot, float *w, cudaStream_t stream)
{
    if (!idx || !wsel || !cnt || !off || !cursor || !tok || !slot || !w) return -1;
    if (M < 1 || k < 1 || nlocal < 1 || cap < 1) return -1;
    cudaMemsetAsync(cnt, 0, sizeof(int32_t) * (size_t)(nlocal + 1), stream);
    const long long n = (long long)M * k;
    const int thr = 256;
    long long bl = (n + thr - 1) / thr;
    if (bl > 4096) bl = 4096;
    if (bl < 1) bl = 1;
    moe_count_kernel<<<(int)bl, thr, 0, stream>>>(idx, M, k, e0, nlocal, cnt);
    if (cudaGetLastError() != cudaSuccess) return -2;
    moe_offsets_kernel<<<1, 1, 0, stream>>>(cnt, nlocal, off, cursor);
    if (cudaGetLastError() != cudaSuccess) return -3;
    moe_scatter_in_kernel<<<(int)bl, thr, 0, stream>>>(idx, wsel, M, k, e0,
                                                       nlocal, cap, off, cursor,
                                                       tok, slot, w);
    if (cudaGetLastError() != cudaSuccess) return -4;
    moe_slot_fill_kernel<<<nlocal, 128, 0, stream>>>(slot, off, cnt, cap, nlocal);
    if (cudaGetLastError() != cudaSuccess) return -5;
    return 0;
}

int orn_moe_swiglu(const float *gate, const float *up, float *act,
                   size_t n, cudaStream_t stream)
{
    if (!gate || !up || !act || n == 0) return -1;
    const int thr = 256;
    long long bl = (long long)((n + thr - 1) / thr);
    if (bl > 65535) bl = 65535;
    moe_swiglu_kernel<<<(int)bl, thr, 0, stream>>>(gate, up, act, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int orn_moe_gather_x(const float *X, const int32_t *tok, const int32_t *off,
                     const int32_t *cnt, float *Xg, int nlocal, int cap,
                     int K, cudaStream_t stream)
{
    if (!X || !tok || !off || !cnt || !Xg) return -1;
    if (nlocal < 1 || cap < 1 || K < 1) return -1;
    dim3 thr(64, 4, 1);
    dim3 grd((cap + thr.y - 1) / thr.y, nlocal, 1);
    moe_gather_x_kernel<<<grd, thr, 0, stream>>>(X, tok, off, cnt, Xg, cap, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int orn_moe_scatter(const float *Dg, const int32_t *tok, const float *w,
                    const int32_t *off, const int32_t *cnt,
                    float *Y, int nlocal, int cap, int M, int ncol,
                    cudaStream_t stream)
{
    if (!Dg || !tok || !w || !off || !cnt || !Y) return -1;
    if (nlocal < 1 || cap < 1 || M < 1 || ncol < 1) return -1;
    const int tx = 64;
    dim3 grd((ncol + tx - 1) / tx, cap, nlocal);
    moe_scatter_out_kernel<<<grd, dim3(tx, 1, 1), 0, stream>>>(
        Dg, tok, w, off, cnt, Y, cap, M, ncol);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
