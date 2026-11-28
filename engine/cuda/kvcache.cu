/* kvcache.cu -- G2 KV cache for the 10 full-attention layers.
 *
 * Storage: one device block per direction (K, V), laid out
 *     [n_slot][n_ctx][n_head_kv * head_dim]
 * so `row` for position p of layer L is
 *     base(slot_of[L]) + ((size_t)p) * (n_head_kv * head_dim)
 *
 * Element type is chosen at creation:
 *     ORN_KV_F16  fp16, __float2half_rn on write (round-to-nearest-even, the
 *                 same rounding as host_f32_to_f16 in common.cuh, so the CPU
 *                 side can predict every stored value bit for bit)
 *     ORN_KV_F32  fp32, no conversion
 * int8 / ggml q8_0 is the intended follow-up (docs/design/04-longctx-verify.md
 * s1); the layout above already leaves room for a per-block scale array.
 *
 * G37 -- slot compaction.  Only 10 of the 40 layers are full attention (layer
 * ids 3, 7, ... 39 -- the driver's own layer table decides); the other 30 are
 * delta-net and keep their recurrence in the ssm state, so they never touch
 * this cache.  The old layout reserved a full [n_ctx] slot for EVERY layer id
 * and therefore wasted 75% of the KV VRAM: at n_ctx = 131072 one direction was
 * 5368709120 B = 40 slots x 128 MiB.  The cache is now allocated with one slot
 * per full-attention layer and `slot_of[layer]` maps a layer id to its compact
 * slot 0..n_slot-1.  Nothing else changes, so the same budget buys 4x the
 * context.
 *
 * The public API is deliberately UNCHANGED: callers keep passing the LAYER ID
 * and the compaction is internal, which means every layer's rows still hold
 * exactly the same values in the same order as before.  That is what keeps the
 * dump gate bit-for-bit identical: no kernel, no arithmetic and no row order
 * moved, only the layout of the unused slots went away.
 *
 * ORNITH_KV_TRIM=0 falls back to the old 40-slot, layer-id-indexed layout (4x
 * the VRAM -- debug / bisect only).  A link that does not include the driver
 * (attn_selftest, which uses synthetic layer ids) also keeps the old layout,
 * because there is then no layer table to ask.
 *
 * Everything is fp32 in registers/accumulators; fp16 exists only as the stored
 * format.  No half2 arithmetic anywhere (that path measured 2.2% logit error).
 *
 * ASCII only.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "common.cuh"
#include "attn.cuh"

/* The full-attention / delta-net layer table is NOT duplicated here.  The
 * driver owns exactly one copy of it (model_gpu2.cu, g6_is_full_attn) and
 * exports it under this name; asking it keeps the two from drifting apart.
 * The reference is weak on purpose: a build without the driver still links,
 * and then there is no table to ask, so the old 40-slot layout is used. */
extern "C" int orn_g6_is_full_attn(int il) __attribute__((weak));

struct orn_kvcache {
    int    n_layer;
    int    n_ctx;
    int    n_head_kv;
    int    head_dim;
    int    type;         /* ORN_KV_F16 / ORN_KV_F32 */
    int    n_slot;       /* slots allocated: #full-attn layers, or n_layer   */
    int    trim;         /* 1: layer id -> compact slot, 0: slot == layer id */
    int   *slot_of;      /* [n_layer] -> 0..n_slot-1, -1 when the layer has no
                          * KV at all (delta-net)                           */
    size_t row_elems;    /* n_head_kv * head_dim */
    size_t slot_elems;   /* n_ctx * row_elems */
    size_t elem_bytes;   /* 2 or 4 */
    void  *dk;
    void  *dv;
};

/* layer id -> slot, or -1 (bad layer / a layer that has no KV slot) */
static int kv_slot(const orn_kvcache *kv, int layer)
{
    if (!kv || !kv->slot_of) return -1;
    if (layer < 0 || layer >= kv->n_layer) return -1;
    return kv->slot_of[layer];
}

/* --------------------------------------------------------------- append --- */

__global__ void kv_append_kernel(void *__restrict__ dstk, void *__restrict__ dstv,
                                 int type, const float *__restrict__ k,
                                 const float *__restrict__ v, size_t base, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (type == ORN_KV_F16) {
        reinterpret_cast<__half *>(dstk)[base + i] = __float2half_rn(k[i]);
        reinterpret_cast<__half *>(dstv)[base + i] = __float2half_rn(v[i]);
    } else {
        reinterpret_cast<float *>(dstk)[base + i] = k[i];
        reinterpret_cast<float *>(dstv)[base + i] = v[i];
    }
}

extern "C" void *orn_kv_new(int n_layer, int n_ctx, int n_head_kv, int head_dim,
                            int type)
{
    if (n_layer <= 0 || n_ctx <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0;
    if (type != ORN_KV_F16 && type != ORN_KV_F32) return 0;

    /* G37: trim the dead slots.  Default ON.  ORNITH_KV_TRIM=0 restores the
     * historical one-slot-per-layer-id layout. */
    int trim = (orn_g6_is_full_attn != 0) ? 1 : 0;
    const char *env_trim = getenv("ORNITH_KV_TRIM");
    if (env_trim && env_trim[0] == '0' && env_trim[1] == '\0') trim = 0;

    orn_kvcache *kv = (orn_kvcache *)calloc(1, sizeof(orn_kvcache));
    if (!kv) return 0;
    kv->n_layer   = n_layer;
    kv->n_ctx     = n_ctx;
    kv->n_head_kv = n_head_kv;
    kv->head_dim  = head_dim;
    kv->type      = type;
    kv->row_elems = (size_t)n_head_kv * (size_t)head_dim;
    kv->slot_elems = kv->row_elems * (size_t)n_ctx;
    kv->elem_bytes = (type == ORN_KV_F16) ? 2u : 4u;
    kv->trim      = trim;

    kv->slot_of = (int *)malloc(sizeof(int) * (size_t)n_layer);
    if (!kv->slot_of) { free(kv); return 0; }
    int n_slot = 0;
    for (int il = 0; il < n_layer; il++) {
        /* trim off      -> every layer id keeps its own slot (old layout)
         * trim on       -> only the layers the driver calls full attention */
        const int full = trim ? orn_g6_is_full_attn(il) : 1;
        kv->slot_of[il] = full ? n_slot++ : -1;
    }
    if (n_slot <= 0) {
        fprintf(stderr, "orn_kv_new: the layer table reports no full-attention "
                        "layer at all (n_layer=%d); refusing a 0-slot cache\n",
                n_layer);
        free(kv->slot_of);
        free(kv);
        return 0;
    }
    kv->n_slot = n_slot;

    const size_t bytes = kv->slot_elems * (size_t)n_slot * kv->elem_bytes;

    /* K and V are TWO allocations of the same size.  The old code put both in
     * one if() and then printed a single byte count when the FIRST one failed,
     * which reads as if the whole cache needed only that much ("cudaMalloc
     * 5368709120 B failed" at n_ctx=131072 while the real demand was twice
     * that).  Each failure now names the buffer it was for and states the pair
     * total, and the success line states what was actually taken from VRAM. */
    cudaError_t err = cudaMalloc(&kv->dk, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr,
                "orn_kv_new: K cudaMalloc %zu B failed: %s\n"
                "orn_kv_new:   K alone needs %zu B and V needs the same again, "
                "so this cache would need %zu B in total (%d slot(s) over %d "
                "layer(s), n_ctx=%d, %s, trim=%d)\n",
                bytes, cudaGetErrorString(err), bytes, bytes * 2,
                n_slot, n_layer, n_ctx,
                (type == ORN_KV_F16) ? "f16" : "f32", trim);
        free(kv->slot_of);
        free(kv);
        return 0;
    }
    err = cudaMalloc(&kv->dv, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr,
                "orn_kv_new: V cudaMalloc %zu B failed: %s\n"
                "orn_kv_new:   K is already held (%zu B), so this cache needs "
                "%zu B in total (%d slot(s) over %d layer(s), n_ctx=%d, %s, "
                "trim=%d)\n",
                bytes, cudaGetErrorString(err), bytes, bytes * 2,
                n_slot, n_layer, n_ctx,
                (type == ORN_KV_F16) ? "f16" : "f32", trim);
        cudaFree(kv->dk);
        free(kv->slot_of);
        free(kv);
        return 0;
    }
    fprintf(stderr,
            "orn_kv_new: %d slot(s) over %d layer(s), trim=%d, %s, n_ctx=%d: "
            "K %zu B + V %zu B = %zu B on this card\n",
            n_slot, n_layer, trim, (type == ORN_KV_F16) ? "f16" : "f32", n_ctx,
            bytes, bytes, bytes * 2);

    /* zero it: an unwritten slot must read as 0, not as whatever was in VRAM */
    cudaMemset(kv->dk, 0, bytes);
    cudaMemset(kv->dv, 0, bytes);
    return (void *)kv;
}

extern "C" void orn_kv_free(void *kvp)
{
    orn_kvcache *kv = (orn_kvcache *)kvp;
    if (!kv) return;
    if (kv->dk) cudaFree(kv->dk);
    if (kv->dv) cudaFree(kv->dv);
    free(kv->slot_of);
    free(kv);
}

extern "C" int orn_kv_append(void *kvp, int layer, int pos, const float *k,
                             const float *v)
{
    orn_kvcache *kv = (orn_kvcache *)kvp;
    if (!kv || !k || !v) return -1;
    if (layer < 0 || layer >= kv->n_layer) return -1;
    if (pos < 0 || pos >= kv->n_ctx) return -1;
    const int slot = kv_slot(kv, layer);
    if (slot < 0) return -1;   /* layer has no KV slot: it is a delta-net one */

    const size_t base = (size_t)slot * kv->slot_elems + (size_t)pos * kv->row_elems;
    const int n = (int)kv->row_elems;
    const int threads = 128;
    kv_append_kernel<<<(n + threads - 1) / threads, threads>>>(
        kv->dk, kv->dv, kv->type, k, v, base, n);
    return 0;
}

/* Debug only: copy one stored row back to the host as fp32 so the selftest can
 * check the write->read round trip directly (which: 0 = K, 1 = V). */
extern "C" int orn_kv_row_to_host(const void *kvp, int layer, int pos, int which,
                                  float *dst, int cap)
{
    const orn_kvcache *kv = (const orn_kvcache *)kvp;
    if (!kv || !dst) return -1;
    if (layer < 0 || layer >= kv->n_layer) return -1;
    if (pos < 0 || pos >= kv->n_ctx) return -1;
    const int slot = kv_slot(kv, layer);
    if (slot < 0) return -1;
    const int n = (int)kv->row_elems;
    if (n > cap) return -1;
    const size_t base = (size_t)slot * kv->slot_elems + (size_t)pos * kv->row_elems;
    const void *src = which ? kv->dv : kv->dk;
    if (kv->type == ORN_KV_F16) {
        uint16_t *tmp = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)n);
        if (!tmp) return -1;
        if (cudaMemcpy(tmp, (const char *)src + base * 2u, sizeof(uint16_t) * (size_t)n,
                       cudaMemcpyDeviceToHost) != cudaSuccess) { free(tmp); return -1; }
        /* host_f16_to_f32 from common.cuh: exact for every half value and it
         * avoids depending on __half2float being host-callable */
        for (int i = 0; i < n; i++) dst[i] = host_f16_to_f32(tmp[i]);
        free(tmp);
    } else {
        if (cudaMemcpy(dst, (const char *)src + base * 4u, sizeof(float) * (size_t)n,
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    }
    return n;
}
extern "C" int orn_kv_type(const void *kvp)
{
    const orn_kvcache *kv = (const orn_kvcache *)kvp;
    return kv ? kv->type : -1;
}

extern "C" int orn_kv_n_ctx(const void *kvp)
{
    const orn_kvcache *kv = (const orn_kvcache *)kvp;
    return kv ? kv->n_ctx : 0;
}

extern "C" int orn_kv_row_elems(const void *kvp)
{
    const orn_kvcache *kv = (const orn_kvcache *)kvp;
    return kv ? (int)kv->row_elems : 0;
}

extern "C" void *orn_kv_kptr(void *kvp, int layer)
{
    orn_kvcache *kv = (orn_kvcache *)kvp;
    const int slot = kv_slot(kv, layer);
    if (slot < 0) return 0;
    return (char *)kv->dk + (size_t)slot * kv->slot_elems * kv->elem_bytes;
}

extern "C" void *orn_kv_vptr(void *kvp, int layer)
{
    orn_kvcache *kv = (orn_kvcache *)kvp;
    const int slot = kv_slot(kv, layer);
    if (slot < 0) return 0;
    return (char *)kv->dv + (size_t)slot * kv->slot_elems * kv->elem_bytes;
}
