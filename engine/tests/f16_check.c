/* f16_check.c -- exhaustive bit-level check of the half->float conversion used in
 * tests/ref_impl.c, against an independent ldexp()-based reference.
 * Exhaustive over all 65536 half patterns. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/* verbatim copy of ref_impl.c:f16_to_f32 */
static inline float mine_f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15) & 1u;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) { out = s << 31; }
        else {
            int exp = -1;
            do { m <<= 1; exp++; } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            out = (s << 31) | ((uint32_t)(127 - 15 - exp) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        out = (s << 31) | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float ref_half(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0) v = ldexp((double)m, -24);
    else if (e == 31) return m ? (float)NAN : (s ? -(float)INFINITY : (float)INFINITY);
    else v = ldexp((double)(1024 + m), e - 25);
    return (float)(s ? -v : v);
}

int main(void)
{
    int bad = 0, nsub = 0, nsubbad = 0;
    for (uint32_t h = 0; h <= 0xFFFF; h++) {
        float a = mine_f16_to_f32((uint16_t)h);
        float b = ref_half((uint16_t)h);
        int is_nan = ((h & 0x7C00u) == 0x7C00u) && (h & 0x3FFu);
        if (((h >> 10) & 0x1F) == 0 && (h & 0x3FFu)) nsub++;
        if (is_nan) {
            if (!isnan(a) || !isnan(b)) { bad++; printf("NaN mismatch %04x\n", h); }
            continue;
        }
        if (bits(a) != bits(b)) {
            bad++;
            if (((h >> 10) & 0x1F) == 0 && (h & 0x3FFu)) nsubbad++;
            if (bad <= 8) printf("MISMATCH h=%04x mine=%.9g (%08x) ref=%.9g (%08x)\n", h, a,
                                 bits(a), b, bits(b));
        }
    }
    printf("f16 exhaustive: patterns=65536 subnormals=%d mismatches=%d (subnormal mismatches=%d)\n",
           nsub, bad, nsubbad);

    /* the 16 boundary patterns the Router asked about */
    static const uint16_t pats[] = {0x0000, 0x0001, 0x0002, 0x0003, 0x0004, 0x0010,
                                    0x01FF, 0x0200, 0x03FF, 0x0400, 0x0401, 0x3BFF,
                                    0x3C00, 0x7BFF, 0x7C00, 0x8000};
    printf("\n boundary patterns:\n");
    for (unsigned i = 0; i < sizeof pats / sizeof pats[0]; i++) {
        uint16_t h = pats[i];
        float a = mine_f16_to_f32(h), b = ref_half(h);
        printf("  h=%04x mine=%.9g %s ref=%.9g (bits %08x vs %08x) %s\n", h, a,
               bits(a) == bits(b) || (isnan(a) && isnan(b)) ? "==" : "!=", b, bits(a), bits(b),
               bits(a) == bits(b) || (isnan(a) && isnan(b)) ? "OK" : "BAD");
    }
    return bad != 0;
}
