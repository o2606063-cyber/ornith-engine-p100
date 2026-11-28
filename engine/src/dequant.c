/* dequant.c -- row dequantization for the ggml types the Ornith model uses.
 *
 * Stage 1 supports F32, F16, Q4_K and Q6_K only; everything else is an error.
 * Block layouts follow ggml-common.h exactly:
 *
 *   block_q4_K : d(fp16) dmin(fp16) scales[12] qs[128]              = 144 B / 256 w
 *   block_q6_K : ql[128] qh[64] scales[16](int8) d(fp16)           = 210 B / 256 w
 *
 * ASCII only.
 */
#include "ornith.h"

#include <string.h>

#define QK_K 256

/* IEEE half -> float without relying on F16C. */
static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            /* Subnormal half: value = mant * 2^-24.  Normalize so the leading
             * one lands in bit 10, then the float exponent field becomes
             * 127 - 14 - shift (NOT 127 - 15 - shift: the implicit leading one
             * costs one, and the subnormal bias costs a second). */
            int shift = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                shift++;
            }
            mant &= 0x3FFu;
            bits = (sign << 31) | ((uint32_t)(113 - shift) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);   /* inf / nan */
    } else {
        bits = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    {
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
}

/* llama.cpp's get_scale_min_k4: unpacks one 6-bit scale and one 6-bit min. */
static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static void dequant_q4_K(const uint8_t *src, float *dst, int64_t n_blocks)
{
    int64_t i;
    for (i = 0; i < n_blocks; i++) {
        const uint8_t *blk = src + i * 144;
        uint16_t dh, dminh;
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;
        float d, dmin;
        int is = 0;
        int j;

        memcpy(&dh, blk + 0, 2);
        memcpy(&dminh, blk + 2, 2);
        d = f16_to_f32(dh);
        dmin = f16_to_f32(dminh);

        for (j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            float d1, m1, d2, m2;
            int l;

            get_scale_min_k4(is + 0, scales, &sc, &m);
            d1 = d * (float)sc;
            m1 = dmin * (float)m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            d2 = d * (float)sc;
            m2 = dmin * (float)m;

            for (l = 0; l < 32; l++) *dst++ = d1 * (float)(q[l] & 0x0Fu) - m1;
            for (l = 0; l < 32; l++) *dst++ = d2 * (float)(q[l] >> 4) - m2;

            q += 32;
            is += 2;
        }
    }
}

static void dequant_q6_K(const uint8_t *src, float *dst, int64_t n_blocks)
{
    int64_t i;
    for (i = 0; i < n_blocks; i++) {
        const uint8_t *blk = src + i * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        uint16_t dh;
        float d;
        int n;

        memcpy(&dh, blk + 208, 2);
        d = f16_to_f32(dh);

        for (n = 0; n < QK_K; n += 128) {
            int l;
            for (l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;

                dst[l +  0] = d * (float)sc[is + 0] * (float)q1;
                dst[l + 32] = d * (float)sc[is + 2] * (float)q2;
                dst[l + 64] = d * (float)sc[is + 4] * (float)q3;
                dst[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            dst += 128;
            ql  += 64;
            qh  += 32;
            sc  += 8;
        }
    }
}

int ornith_dequant_row(int32_t type, const void *row_data, int64_t n_elements, float *dst)
{
    if (!row_data || !dst || n_elements < 0) return -1;

    switch (type) {
    case 0: { /* F32 */
        memcpy(dst, row_data, (size_t)n_elements * sizeof(float));
        return 0;
    }
    case 1: { /* F16 */
        const uint16_t *s = (const uint16_t *)row_data;
        int64_t i;
        for (i = 0; i < n_elements; i++) dst[i] = f16_to_f32(s[i]);
        return 0;
    }
    case 12: { /* Q4_K */
        if (n_elements % QK_K != 0) return -1;
        dequant_q4_K((const uint8_t *)row_data, dst, n_elements / QK_K);
        return 0;
    }
    case 14: { /* Q6_K */
        if (n_elements % QK_K != 0) return -1;
        dequant_q6_K((const uint8_t *)row_data, dst, n_elements / QK_K);
        return 0;
    }
    default:
        return -1;
    }
}

