/* gating.cu -- G1 elementwise activations and MoE gate combination.
 *
 *   silu(x)     = x * sigmoid(x)          (delta-net z gate, SwiGLU gate)
 *   sigmoid(x)  = 1 / (1 + e^-x)          (shared-expert scalar gate, attn gate)
 *   softplus(x) = log(1 + e^x)            (stable form; router SQRT_SOFTPLUS)
 *   swiglu      = silu(gate) * up         (one pass, no temp buffer)
 *   mul / add                             (weighted expert sum, residual adds)
 *
 * All fp32.  sigmoid is evaluated branchlessly in the overflow-free form
 * (1/(1+e^-x) for x >= 0, e^x/(1+e^x) for x < 0) so a large |activation|
 * cannot produce inf/inf.  The 1e-6 gate in selftest is measured against a
 * double reference.
 *
 * ASCII only.
 */

#include <cstdint>
#include <math.h>

#include "common.cuh"

#define GATE_BLOCK 256

__device__ __forceinline__ float dev_sigmoid(float x)
{
    if (x >= 0.f) {
        const float e = expf(-x);
        return 1.f / (1.f + e);
    }
    const float e = expf(x);
    return e / (1.f + e);
}

__device__ __forceinline__ float dev_silu(float x)
{
    return x * dev_sigmoid(x);
}

__device__ __forceinline__ float dev_softplus(float x)
{
    /* max(x,0) + log1p(e^-|x|): exact for both tails, no overflow */
    const float ax = fabsf(x);
    return (x > 0.f ? x : 0.f) + log1pf(expf(-ax));
}

__global__ void silu_kernel(const float *__restrict__ x, float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = dev_silu(x[i]);
}

__global__ void sigmoid_kernel(const float *__restrict__ x, float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = dev_sigmoid(x[i]);
}

__global__ void softplus_kernel(const float *__restrict__ x, float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = dev_softplus(x[i]);
}

__global__ void swiglu_kernel(const float *__restrict__ g, const float *__restrict__ u,
                              float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = dev_silu(g[i]) * u[i];
}

__global__ void mul_kernel(const float *__restrict__ a, const float *__restrict__ b,
                           float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a[i] * b[i];
}

__global__ void add_kernel(const float *__restrict__ a, const float *__restrict__ b,
                           float *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a[i] + b[i];
}

static inline int gate_grid(int n)
{
    int g = (n + GATE_BLOCK - 1) / GATE_BLOCK;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return g;
}

extern "C" void orn_silu(const float *x, float *y, int n)
{
    if (n <= 0) return;
    silu_kernel<<<gate_grid(n), GATE_BLOCK>>>(x, y, n);
}

extern "C" void orn_sigmoid(const float *x, float *y, int n)
{
    if (n <= 0) return;
    sigmoid_kernel<<<gate_grid(n), GATE_BLOCK>>>(x, y, n);
}

extern "C" void orn_softplus(const float *x, float *y, int n)
{
    if (n <= 0) return;
    softplus_kernel<<<gate_grid(n), GATE_BLOCK>>>(x, y, n);
}

extern "C" void orn_swiglu(const float *g, const float *u, float *y, int n)
{
    if (n <= 0) return;
    swiglu_kernel<<<gate_grid(n), GATE_BLOCK>>>(g, u, y, n);
}

extern "C" void orn_mul(const float *a, const float *b, float *y, int n)
{
    if (n <= 0) return;
    mul_kernel<<<gate_grid(n), GATE_BLOCK>>>(a, b, y, n);
}

extern "C" void orn_add(const float *a, const float *b, float *y, int n)
{
    if (n <= 0) return;
    add_kernel<<<gate_grid(n), GATE_BLOCK>>>(a, b, y, n);
}

