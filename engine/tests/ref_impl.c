/* ref_impl.c -- INTERIM reference GGUF loader + dequant + byte-level BPE.
 * Lives in engine/tests/ on purpose: it exists only so the E2 forward pass can be
 * validated before worker A delivers src/gguf.c, src/dequant.c, src/tokenizer.c.
 * Link this instead of those files while they are missing.
 * ASCII only. */
#define _GNU_SOURCE
#include "ornith.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------ types */

typedef struct {
    char    *key;
    uint32_t type;
    uint64_t uval;
    double   dval;
    char    *sval;      /* STRING: NUL-terminated copy */
    uint32_t item_type; /* ARRAY */
    uint64_t nitems;
    const uint8_t *items; /* ARRAY: first item */
} ggkv;

struct ornith_gguf {
    void    *map;
    size_t   mapsz;
    int      fd;
    ggkv    *kv;
    int64_t  nkv;
    ornith_tensor *t;
    int64_t  nt;
    const uint8_t *data;
    const char *namearena;
};

static int64_t type_size(int32_t t)
{
    switch (t) {
        case 0:  return 4;         /* F32  */
        case 1:  return 2;         /* F16  */
        case 2:  return 18;        /* Q4_0 */
        case 3:  return 20;        /* Q4_1 */
        case 6:  return 22;        /* Q5_0 */
        case 7:  return 24;        /* Q5_1 */
        case 8:  return 34;        /* Q8_0 */
        case 9:  return 36;        /* Q8_1 */
        case 10: return 84;        /* Q2_K */
        case 11: return 110;       /* Q3_K */
        case 12: return 144;       /* Q4_K */
        case 13: return 176;       /* Q5_K */
        case 14: return 210;       /* Q6_K */
        case 15: return 292;       /* Q8_K */
        case 30: return 2;         /* BF16 */
        default: return 0;
    }
}

static int64_t type_blck(int32_t t)
{
    switch (t) {
        case 0: case 1: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15: return 256;
        default: return 1;
    }
}

/* ------------------------------------------------------------------ reader */

typedef struct { const uint8_t *p; const uint8_t *end; } rd;

static uint32_t rd_u32(rd *r) { uint32_t v; memcpy(&v, r->p, 4); r->p += 4; return v; }
static uint64_t rd_u64(rd *r) { uint64_t v; memcpy(&v, r->p, 8); r->p += 8; return v; }

static char *rd_str(rd *r, uint64_t *len_out)
{
    uint64_t n = rd_u64(r);
    char *s = (char *)malloc((size_t)n + 1);
    memcpy(s, r->p, (size_t)n);
    s[n] = 0;
    r->p += n;
    if (len_out) *len_out = n;
    return s;
}

static void skip_val(rd *r, uint32_t type);

static void skip_val(rd *r, uint32_t type)
{
    switch (type) {
        case 0: case 1: case 7: r->p += 1; break;
        case 2: case 3: r->p += 2; break;
        case 4: case 5: case 6: r->p += 4; break;
        case 10: case 11: case 12: r->p += 8; break;
        case 8: { uint64_t n = rd_u64(r); r->p += n; break; }
        case 9: {
            uint32_t it = rd_u32(r);
            uint64_t n = rd_u64(r);
            for (uint64_t i = 0; i < n; i++) skip_val(r, it);
            break;
        }
        default: fprintf(stderr, "gguf: bad kv type %u\n", type); r->p = r->end; break;
    }
}

static void rd_scalar(rd *r, uint32_t type, ggkv *k)
{
    switch (type) {
        case 0: { uint8_t v = *r->p++; k->uval = v; k->dval = v; break; }
        case 1: { int8_t v; memcpy(&v, r->p, 1); r->p += 1; k->uval = (uint64_t)(int64_t)v; k->dval = v; break; }
        case 2: { uint16_t v; memcpy(&v, r->p, 2); r->p += 2; k->uval = v; k->dval = v; break; }
        case 3: { int16_t v; memcpy(&v, r->p, 2); r->p += 2; k->uval = (uint64_t)(int64_t)v; k->dval = v; break; }
        case 4: { uint32_t v; memcpy(&v, r->p, 4); r->p += 4; k->uval = v; k->dval = v; break; }
        case 5: { int32_t v; memcpy(&v, r->p, 4); r->p += 4; k->uval = (uint64_t)(int64_t)v; k->dval = v; break; }
        case 6: { float v; memcpy(&v, r->p, 4); r->p += 4; k->dval = v; k->uval = (uint64_t)v; break; }
        case 7: { uint8_t v = *r->p++; k->uval = v; k->dval = v; break; }
        case 10: { uint64_t v = rd_u64(r); k->uval = v; k->dval = (double)v; break; }
        case 11: { int64_t v; memcpy(&v, r->p, 8); r->p += 8; k->uval = (uint64_t)v; k->dval = (double)v; break; }
        case 12: { double v; memcpy(&v, r->p, 8); r->p += 8; k->dval = v; k->uval = (uint64_t)v; break; }
        case 8: { uint64_t n; k->sval = rd_str(r, &n); break; }
        default: skip_val(r, type); break;
    }
}

ornith_gguf *ornith_gguf_open(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); close(fd); return NULL; }

    struct ornith_gguf *g = (struct ornith_gguf *)calloc(1, sizeof(*g));
    g->map = map; g->mapsz = (size_t)st.st_size; g->fd = fd;

    rd r = { (const uint8_t *)map, (const uint8_t *)map + st.st_size };
    uint32_t magic = rd_u32(&r);
    if (magic != 0x46554747u) { fprintf(stderr, "gguf: bad magic\n"); return NULL; }
    uint32_t ver = rd_u32(&r);
    uint64_t n_tensors = rd_u64(&r);
    uint64_t n_kv = rd_u64(&r);
    fprintf(stderr, "gguf: v%u tensors=%llu kv=%llu\n", ver, (unsigned long long)n_tensors,
            (unsigned long long)n_kv);

    g->nkv = (int64_t)n_kv;
    g->kv = (ggkv *)calloc((size_t)n_kv, sizeof(ggkv));
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        ggkv *k = &g->kv[i];
        uint64_t klen;
        k->key = rd_str(&r, &klen);
        k->type = rd_u32(&r);
        if (k->type == 9) {
            k->item_type = rd_u32(&r);
            k->nitems = rd_u64(&r);
            k->items = r.p;
            for (uint64_t j = 0; j < k->nitems; j++) skip_val(&r, k->item_type);
        } else {
            rd_scalar(&r, k->type, k);
        }
        if (strcmp(k->key, "general.alignment") == 0 && k->uval) alignment = k->uval;
    }

    g->nt = (int64_t)n_tensors;
    g->t = (ornith_tensor *)calloc((size_t)n_tensors, sizeof(ornith_tensor));
    uint64_t *off = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nlen;
        char *name = rd_str(&r, &nlen);
        uint32_t nd = rd_u32(&r);
        ornith_tensor *t = &g->t[i];
        t->name = name;
        t->n_dims = (int32_t)nd;
        t->n_elements = 1;
        for (uint32_t d = 0; d < nd; d++) {
            t->ne[d] = (int64_t)rd_u64(&r);
            t->n_elements *= t->ne[d];
        }
        for (uint32_t d = nd; d < 4; d++) t->ne[d] = 1;
        t->type = (int32_t)rd_u32(&r);
        off[i] = rd_u64(&r);
        int64_t bpe = type_size(t->type), tb = type_blck(t->type);
        t->nbytes = (bpe > 0) ? (t->n_elements / tb) * bpe : 0;
    }
    /* data section starts at next `alignment` boundary */
    uintptr_t base = (uintptr_t)g->map;
    uintptr_t cur = (uintptr_t)r.p;
    uintptr_t dstart = (cur + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
    g->data = (const uint8_t *)dstart;
    for (uint64_t i = 0; i < n_tensors; i++) g->t[i].data = g->data + off[i];
    free(off);
    (void)base;
    return g;
}

void ornith_gguf_close(ornith_gguf *g)
{
    if (!g) return;
    for (int64_t i = 0; i < g->nkv; i++) { free(g->kv[i].key); free(g->kv[i].sval); }
    free(g->kv);
    for (int64_t i = 0; i < g->nt; i++) free((void *)g->t[i].name);
    free(g->t);
    if (g->map && g->map != MAP_FAILED) munmap(g->map, g->mapsz);
    if (g->fd >= 0) close(g->fd);
    free(g);
}

static ggkv *find_kv(ornith_gguf *g, const char *key)
{
    for (int64_t i = 0; i < g->nkv; i++)
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    return NULL;
}

uint64_t ornith_gguf_get_u64(ornith_gguf *g, const char *key)
{
    ggkv *k = find_kv(g, key);
    return k ? k->uval : 0;
}
int64_t ornith_gguf_get_i64(ornith_gguf *g, const char *key)
{
    ggkv *k = find_kv(g, key);
    return k ? (int64_t)k->uval : 0;
}
double ornith_gguf_get_f64(ornith_gguf *g, const char *key)
{
    ggkv *k = find_kv(g, key);
    return k ? k->dval : 0.0;
}
const char *ornith_gguf_get_str(ornith_gguf *g, const char *key)
{
    ggkv *k = find_kv(g, key);
    return (k && k->type == 8) ? k->sval : NULL;
}

int64_t ornith_gguf_array_len(ornith_gguf *g, const char *key)
{
    ggkv *k = find_kv(g, key);
    return (k && k->type == 9) ? (int64_t)k->nitems : 0;
}

static const char *array_str_item(ggkv *k, int64_t idx, uint64_t *len)
{
    if (!k || k->type != 9 || k->item_type != 8 || idx < 0 || (uint64_t)idx >= k->nitems) return NULL;
    rd r = { k->items, k->items + ((uint64_t)1 << 62) };
    for (int64_t i = 0; i < idx; i++) { uint64_t n = rd_u64(&r); r.p += n; }
    uint64_t n = rd_u64(&r);
    if (len) *len = n;
    return (const char *)r.p;
}

const char *ornith_gguf_array_str(ornith_gguf *g, const char *key, int64_t i)
{
    uint64_t n = 0;
    const char *p = array_str_item(find_kv(g, key), i, &n);
    if (!p) return NULL;
    static char buf[512];
    if (n >= sizeof buf) n = sizeof buf - 1;
    memcpy(buf, p, n);
    buf[n] = 0;
    return buf;
}

int32_t ornith_gguf_array_i32(ornith_gguf *g, const char *key, int64_t i)
{
    ggkv *k = find_kv(g, key);
    if (!k || k->type != 9 || i < 0 || (uint64_t)i >= k->nitems) return 0;
    rd r = { k->items, k->items + ((uint64_t)1 << 62) };
    for (int64_t j = 0; j < i; j++) skip_val(&r, k->item_type);
    int32_t v = 0;
    switch (k->item_type) {
        case 5: memcpy(&v, r.p, 4); break;
        case 4: { uint32_t u; memcpy(&u, r.p, 4); v = (int32_t)u; break; }
        case 0: v = *r.p; break;
        default: break;
    }
    return v;
}

ornith_tensor *ornith_gguf_find(ornith_gguf *g, const char *name)
{
    for (int64_t i = 0; i < g->nt; i++)
        if (strcmp(g->t[i].name, name) == 0) return &g->t[i];
    return NULL;
}

/* -------------------------------------------------------------- dequantize */

static inline float f16_to_f32(uint16_t h)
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

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q4k(const uint8_t *x, int64_t n, float *y)
{
    const int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *blk = x + i * 144;
        uint16_t dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * (float)sc, m1 = dmin * (float)m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_q6k(const uint8_t *x, int64_t n, float *y)
{
    const int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *blk = x + i * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = f16_to_f32(dh);
        for (int nn = 0; nn < 256; nn += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

int ornith_dequant_row(int32_t type, const void *row_data, int64_t n_elements, float *dst)
{
    switch (type) {
        case 0:
            memcpy(dst, row_data, (size_t)n_elements * sizeof(float));
            return 0;
        case 1: {
            const uint16_t *s = (const uint16_t *)row_data;
            for (int64_t i = 0; i < n_elements; i++) dst[i] = f16_to_f32(s[i]);
            return 0;
        }
        case 12: dequant_q4k((const uint8_t *)row_data, n_elements, dst); return 0;
        case 14: dequant_q6k((const uint8_t *)row_data, n_elements, dst); return 0;
        default: return -1;
    }
}

/* --------------------------------------------------------------- tokenizer */

struct ornith_tokenizer {
    ornith_gguf *g;
    int32_t n_vocab;
    char   *arena;
    size_t  arena_used, arena_cap;
    struct { const char *s; uint32_t len; int32_t id; } *tab;
    uint32_t tmask;
    struct { uint64_t key; uint32_t rank; int32_t res; } *mtab;
    uint32_t mmask;
    int32_t bos, eos;
    char    outbuf[8][1024];
    int     obi;
};

static uint64_t fnv(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static void tok_insert(ornith_tokenizer *t, const char *s, uint32_t len, int32_t id)
{
    uint32_t h = (uint32_t)fnv(s, len) & t->tmask;
    while (t->tab[h].s) h = (h + 1) & t->tmask;
    t->tab[h].s = s; t->tab[h].len = len; t->tab[h].id = id;
}

static int32_t tok_lookup(const ornith_tokenizer *t, const char *s, uint32_t len)
{
    uint32_t h = (uint32_t)fnv(s, len) & t->tmask;
    while (t->tab[h].s) {
        if (t->tab[h].len == len && memcmp(t->tab[h].s, s, len) == 0) return t->tab[h].id;
        h = (h + 1) & t->tmask;
    }
    return -1;
}

static uint16_t b2c[256];
static int32_t  c2b[512];
static int      maps_ready;

static void build_byte_maps(void)
{
    if (maps_ready) return;
    int bs[256]; int n = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (printable) bs[b] = b; else { bs[b] = 256 + n; n++; }
    }
    for (int b = 0; b < 256; b++) { b2c[b] = (uint16_t)bs[b]; }
    for (int i = 0; i < 512; i++) c2b[i] = -1;
    for (int b = 0; b < 256; b++) if (bs[b] < 512) c2b[bs[b]] = b;
    maps_ready = 1;
}

static int u8_encode(uint32_t cp, char *o)
{
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    o[2] = (char)(0x80 | (cp & 0x3F)); return 3;
}

ornith_tokenizer *ornith_tokenizer_new(ornith_gguf *g)
{
    build_byte_maps();
    ornith_tokenizer *t = (ornith_tokenizer *)calloc(1, sizeof(*t));
    t->g = g;
    int64_t nv = ornith_gguf_array_len(g, "tokenizer.ggml.tokens");
    if (nv <= 0) { fprintf(stderr, "tok: no tokenizer.ggml.tokens\n"); free(t); return NULL; }
    t->n_vocab = (int32_t)nv;

    t->arena_cap = 8u << 20;
    t->arena = (char *)malloc(t->arena_cap);
    t->tmask = (1u << 20) - 1u;
    t->tab = (void *)calloc(((size_t)t->tmask + 1), sizeof(*t->tab));

    ggkv *tk = find_kv(g, "tokenizer.ggml.tokens");
    rd r = { tk->items, tk->items + ((uint64_t)1 << 62) };
    for (int64_t i = 0; i < nv; i++) {
        uint64_t n;
        const uint8_t *p = r.p;
        n = rd_u64(&r);
        const uint8_t *s = r.p;
        r.p += n;
        if (t->arena_used + n + 1 > t->arena_cap) {
            t->arena_cap *= 2;
            t->arena = (char *)realloc(t->arena, t->arena_cap);
        }
        char *dst = t->arena + t->arena_used;
        memcpy(dst, s, (size_t)n);
        dst[n] = 0;
        t->arena_used += n + 1;
        tok_insert(t, dst, (uint32_t)n, (int32_t)i);
        (void)p;
    }

    /* merges: "A B" -> rank, result id = id(A+B) */
    t->mmask = (1u << 20) - 1u;
    t->mtab = (void *)calloc(((size_t)t->mmask + 1), sizeof(*t->mtab));
    int64_t nm = ornith_gguf_array_len(g, "tokenizer.ggml.merges");
    int64_t nvalid = 0, nbadab = 0, nbadres = 0, nbadsplit = 0;
    if (nm > 0) {
        ggkv *mk = find_kv(g, "tokenizer.ggml.merges");
        rd mr = { mk->items, mk->items + ((uint64_t)1 << 62) };
        char merged[512];
        for (int64_t i = 0; i < nm; i++) {
            uint64_t n = rd_u64(&mr);
            const char *s = (const char *)mr.p;
            mr.p += n;
            if (n < 3 || n >= sizeof merged - 1) { nbadsplit++; continue; }
            /* split at the single ASCII space separating the two pieces */
            uint64_t sp = 0;
            for (uint64_t j = 0; j < n; j++) if (s[j] == ' ') { sp = j; break; }
            if (!sp) { nbadsplit++; continue; }
            int32_t a = tok_lookup(t, s, (uint32_t)sp);
            int32_t b = tok_lookup(t, s + sp + 1, (uint32_t)(n - sp - 1));
            if (a < 0 || b < 0) { nbadab++; continue; }
            memcpy(merged, s, (size_t)sp);
            memcpy(merged + sp, s + sp + 1, (size_t)(n - sp - 1));
            int32_t res = tok_lookup(t, merged, (uint32_t)(n - 1));
            if (res < 0) { nbadres++; continue; }
            nvalid++;
            uint64_t key = (uint64_t)(uint32_t)a * 262144ULL + (uint64_t)(uint32_t)b;
            uint32_t h = (uint32_t)fnv(&key, 8) & t->mmask;
            while (t->mtab[h].key) {
                if (t->mtab[h].key == key + 1) break;
                h = (h + 1) & t->mmask;
            }
            t->mtab[h].key = key + 1;   /* +1 so 0 marks an empty slot */
            t->mtab[h].rank = (uint32_t)i;
            t->mtab[h].res = res;
        }
    }

    t->bos = (int32_t)ornith_gguf_get_u64(g, "tokenizer.ggml.bos_token_id");
    t->eos = (int32_t)ornith_gguf_get_u64(g, "tokenizer.ggml.eos_token_id");
    if (!find_kv(g, "tokenizer.ggml.eos_token_id")) t->eos = -1;
    if (!find_kv(g, "tokenizer.ggml.bos_token_id")) t->bos = -1;
    fprintf(stderr, "tok: vocab=%d merges=%lld valid=%lld badab=%lld badres=%lld badsplit=%lld bos=%d eos=%d\n",
            t->n_vocab, (long long)nm, (long long)nvalid, (long long)nbadab,
            (long long)nbadres, (long long)nbadsplit, t->bos, t->eos);
    return t;
}

void ornith_tokenizer_free(ornith_tokenizer *t)
{
    if (!t) return;
    free(t->arena);
    free(t->tab);
    free(t->mtab);
    free(t);
}

static int merge_rank(const ornith_tokenizer *t, int32_t a, int32_t b, int32_t *res)
{
    uint64_t base = (uint64_t)(uint32_t)a * 262144ULL + (uint64_t)(uint32_t)b;
    uint32_t h = (uint32_t)fnv(&base, 8) & t->mmask;
    while (t->mtab[h].key) {
        if (t->mtab[h].key == base + 1ULL) { *res = t->mtab[h].res; return (int)t->mtab[h].rank; }
        h = (h + 1) & t->mmask;
    }
    return -1;
}

/* byte class: 0 space, 1 letter, 2 digit, 3 symbol, 4 newline */
static int bclass(unsigned char c)
{
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return (c == '\r' || c == '\n') ? 4 : 0;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) return 1;
    if (c >= '0' && c <= '9') return 2;
    return 3;
}

/* BPE over one chunk of raw bytes; appends ids */
static int bpe_chunk(ornith_tokenizer *t, const unsigned char *s, int n, int32_t *out, int cap,
                     int *nout)
{
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        char u[4];
        int ul = u8_encode(b2c[s[i]], u);
        int32_t id = tok_lookup(t, u, (uint32_t)ul);
        if (id < 0) { fprintf(stderr, "tok: no symbol for byte %02x\n", s[i]); free(ids); return -1; }
        ids[cnt++] = id;
    }
    for (;;) {
        int best = -1, bestrank = 0, bestres = 0;
        for (int i = 0; i + 1 < cnt; i++) {
            int32_t res;
            int rk = merge_rank(t, ids[i], ids[i + 1], &res);
            if (rk >= 0 && (best < 0 || rk < bestrank)) { best = i; bestrank = rk; bestres = res; }
        }
        if (best < 0) break;
        ids[best] = bestres;
        memmove(ids + best + 1, ids + best + 2, (size_t)(cnt - best - 2) * sizeof(int32_t));
        cnt--;
    }
    for (int i = 0; i < cnt; i++) {
        if (*nout >= cap) { free(ids); return -1; }
        out[(*nout)++] = ids[i];
    }
    free(ids);
    return 0;
}

int32_t ornith_tokenize(ornith_tokenizer *t, const char *text, int add_bos, int32_t *out,
                        int32_t out_cap)
{
    if (!t || !text || !out) return -1;
    int n = 0;
    if (add_bos && t->bos >= 0 && n < out_cap) out[n++] = t->bos;
    const unsigned char *s = (const unsigned char *)text;
    int len = (int)strlen(text);
    int i = 0;
    while (i < len) {
        int j = i;
        int c = bclass(s[i]);
        if (c == 0 && i + 1 < len && bclass(s[i + 1]) == 1) {
            j = i + 1;
            while (j < len && bclass(s[j]) == 1) j++;
        } else if (c == 1) {
            while (j < len && bclass(s[j]) == 1) j++;
        } else if (c == 2) {
            j = i + 1;
        } else if (c == 3 || (c == 0 && i + 1 < len && bclass(s[i + 1]) == 3)) {
            if (c == 0) j++;
            while (j < len && bclass(s[j]) == 3) j++;
            while (j < len && bclass(s[j]) == 4) j++;
        } else if (c == 4) {
            while (j < len && bclass(s[j]) == 4) j++;
        } else { /* whitespace run */
            j = i;
            while (j < len && bclass(s[j]) == 0) j++;
            if (j < len && j - i > 1) j--;   /* leave the last space for the next chunk */
        }
        if (j <= i) j = i + 1;
        if (bpe_chunk(t, s + i, j - i, out, out_cap, &n) != 0) return -1;
        i = j;
    }
    return n;
}

const char *ornith_token_text(ornith_tokenizer *t, int32_t id)
{
    if (!t || id < 0 || id >= t->n_vocab) return NULL;
    static char *pieces = NULL;
    static size_t pcap = 0;
    if (!pieces) { pcap = (size_t)t->n_vocab * 32 + 4096; pieces = (char *)malloc(pcap); }
    (void)pieces;
    uint64_t n = 0;
    const char *src = array_str_item(find_kv(t->g, "tokenizer.ggml.tokens"), id, &n);
    if (!src) return NULL;
    char *buf = t->outbuf[t->obi];
    t->obi = (t->obi + 1) & 7;
    size_t o = 0;
    uint64_t i = 0;
    while (i < n && o + 8 < sizeof t->outbuf[0]) {
        uint32_t cp = 0;
        unsigned char c = (unsigned char)src[i];
        int extra = 0;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
        else { cp = c; extra = 0; }
        i++;
        for (int k = 0; k < extra && i < n; k++, i++)
            cp = (cp << 6) | ((unsigned char)src[i] & 0x3F);
        int b = (cp < 512) ? c2b[cp] : -1;
        buf[o++] = (char)(b >= 0 ? b : (int)(cp & 0xFF));
    }
    buf[o] = 0;
    return buf;
}

int32_t ornith_token_eos(ornith_tokenizer *t) { return t ? t->eos : -1; }
int32_t ornith_token_bos(ornith_tokenizer *t) { return t ? t->bos : -1; }

