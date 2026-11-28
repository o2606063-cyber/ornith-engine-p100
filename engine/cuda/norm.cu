/* norm.cu -- G1 RMSNorm.
 *
 *   y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]      (w optional)
 *   mean(x^2) = sum(x^2) / n, all accumulation in fp32.
 *
 * The model value is read from GGUF
 * (attention.layer_norm_rms_epsilon = 9.999999974752427e-07 as an f32 bit
 * pattern, i.e. 1e-6f); it is passed in so the same kernel also serves the
 * GDN per-head norms (n = 256) and ssm_norm (n = 128).
 *
 * One warp per row.  Four independent fp32 accumulator chains per lane keep the
 * summation error well under the 1e-6 relative gate -- a single chain over 64
 * values per lane would sit at the edge of it.  No half2 anywhere.
 *
 * ASCII only.
 */

#include <cstdint>
#include <cuda_fp16.h>

#include "common.cuh"

#define NORM_WARPS 8

__global__ __launch_bounds__(NORM_WARPS * 32)
void rmsnorm_kernel(const float *__restrict__ x, const float *__restrict__ w,
                    float *__restrict__ y, int nrows, int n, float eps)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * NORM_WARPS + warp;
    if (row >= nrows) return;

    const float *p = x + (size_t)row * n;
    float       *o = y + (size_t)row * n;

    const int n4 = n >> 2;
    const int vec_ok = ((n & 3) == 0);

    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    if (vec_ok) {
        const float4 *p4 = reinterpret_cast<const float4 *>(p);
        for (int i = lane; i < n4; i += 32) {
            const float4 v = p4[i];
            s0 = fmaf(v.x, v.x, s0);
            s1 = fmaf(v.y, v.y, s1);
            s2 = fmaf(v.z, v.z, s2);
            s3 = fmaf(v.w, v.w, s3);
        }
    } else {
        for (int i = lane; i < n; i += 32) s0 = fmaf(p[i], p[i], s0);
    }

    float ss = (s0 + s1) + (s2 + s3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);

    const float mean = ss / (float)n;
    /* 1/sqrt in rn mode, exactly like the CPU reference (no rsqrtf: it is a
     * 2-ulp approximation and the norm gate is 1e-6) */
    const float sc = 1.0f / sqrtf(mean + eps);

    if (w == 0) {
        if (vec_ok) {
            float4 *o4 = reinterpret_cast<float4 *>(o);
            const float4 *p4 = reinterpret_cast<const float4 *>(p);
            for (int i = lane; i < n4; i += 32) {
                float4 v = p4[i];
                v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
                o4[i] = v;
            }
        } else {
            for (int i = lane; i < n; i += 32) o[i] = p[i] * sc;
        }
    } else {
        if (vec_ok) {
            float4 *o4 = reinterpret_cast<float4 *>(o);
            const float4 *p4 = reinterpret_cast<const float4 *>(p);
            const float4 *w4 = reinterpret_cast<const float4 *>(w);
            for (int i = lane; i < n4; i += 32) {
                const float4 a = p4[i];
                const float4 b = w4[i];
                float4 v;
                v.x = a.x * sc * b.x;
                v.y = a.y * sc * b.y;
                v.z = a.z * sc * b.z;
                v.w = a.w * sc * b.w;
                o4[i] = v;
            }
        } else {
            for (int i = lane; i < n; i += 32) o[i] = p[i] * sc * w[i];
        }
    }
}

extern "C" void orn_rmsnorm(const float *x, const float *w, float *y,
                           int nrows, int n, float eps)
{
    if (n <= 0 || nrows <= 0) return;
    rmsnorm_kernel<<<(nrows + NORM_WARPS - 1) / NORM_WARPS, NORM_WARPS * 32>>>(
        x, w, y, nrows, n, eps);
}

