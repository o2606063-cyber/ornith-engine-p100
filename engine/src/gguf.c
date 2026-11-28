/* gguf.c -- GGUF v3 reader for the Ornith engine.
 *
 * Design: the model is 21.7 GB, so we never read tensor data into memory.
 * The whole file is mmap()ed read-only and ornith_tensor.data points straight
 * into the mapping. Only metadata (keys, strings, tensor index) is copied to
 * the heap.
 *
 * ASCII only.
 */
#include "ornith.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* GGUF metadata value types (v2/v3). */
enum {
    GV_UINT8 = 0, GV_INT8 = 1, GV_UINT16 = 2, GV_INT16 = 3,
    GV_UINT32 = 4, GV_INT32 = 5, GV_FLOAT32 = 6, GV_BOOL = 7,
    GV_STRING = 8, GV_ARRAY = 9,
    GV_UINT64 = 10, GV_INT64 = 11, GV_FLOAT64 = 12
};

typedef struct {
    char     *key;
    uint32_t  vtype;
    /* scalars */
    uint64_t  u;
    int64_t   i;
    double    f;
    char     *str;
    /* arrays */
    uint64_t  count;
    uint32_t  atype;
    char    **strs;    /* when atype == GV_STRING */
    int32_t  *i32;     /* when atype is a 32-bit integer kind */
} kv_entry;

struct ornith_gguf {
    int      fd;
    void    *base;
    size_t   size;
    uint64_t n_kv;
    kv_entry *kv;
    uint64_t n_tensors;
    ornith_tensor *ts;
};

/* ------------------------------------------------------------ byte cursor */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int            err;
} cursor;

static void cur_init(cursor *c, const void *base, size_t size, size_t off)
{
    c->p = (const uint8_t *)base + off;
    c->end = (const uint8_t *)base + size;
    c->err = off > size;
}

static int cur_need(cursor *c, size_t n)
{
    if (c->err) return 0;
    if ((size_t)(c->end - c->p) < n) { c->err = 1; return 0; }
    return 1;
}

static uint64_t rd_u64(cursor *c)
{
    uint64_t v = 0;
    if (!cur_need(c, 8)) return 0;
    memcpy(&v, c->p, 8);          /* little-endian host assumed */
    c->p += 8;
    return v;
}

static uint32_t rd_u32(cursor *c)
{
    uint32_t v = 0;
    if (!cur_need(c, 4)) return 0;
    memcpy(&v, c->p, 4);
    c->p += 4;
    return v;
}

static int64_t rd_i64(cursor *c) { return (int64_t)rd_u64(c); }

static void rd_bytes(cursor *c, void *dst, size_t n)
{
    if (!cur_need(c, n)) return;
    memcpy(dst, c->p, n);
    c->p += n;
}

/* GGUF string: uint64 length + raw bytes (not NUL terminated). */
static char *rd_str(cursor *c, uint32_t *len_out)
{
    uint64_t n = rd_u64(c);
    char *s;
    if (c->err || n > (uint64_t)(c->end - c->p)) { c->err = 1; return NULL; }
    s = (char *)malloc((size_t)n + 1);
    if (!s) { c->err = 1; return NULL; }
    memcpy(s, c->p, (size_t)n);
    s[n] = '\0';
    c->p += n;
    if (len_out) *len_out = (uint32_t)n;
    return s;
}

/* Read one scalar of the given type into the kv entry. */
static void rd_scalar(cursor *c, uint32_t t, kv_entry *e)
{
    switch (t) {
    case GV_UINT8:  { uint8_t  v = 0; rd_bytes(c, &v, 1); e->u = v; e->i = (int64_t)v; e->f = (double)v; break; }
    case GV_INT8:   { int8_t   v = 0; rd_bytes(c, &v, 1); e->u = (uint64_t)v; e->i = v; e->f = (double)v; break; }
    case GV_UINT16: { uint16_t v = 0; rd_bytes(c, &v, 2); e->u = v; e->i = (int64_t)v; e->f = (double)v; break; }
    case GV_INT16:  { int16_t  v = 0; rd_bytes(c, &v, 2); e->u = (uint64_t)v; e->i = v; e->f = (double)v; break; }
    case GV_UINT32: { uint32_t v = 0; rd_bytes(c, &v, 4); e->u = v; e->i = (int64_t)v; e->f = (double)v; break; }
    case GV_INT32:  { int32_t  v = 0; rd_bytes(c, &v, 4); e->u = (uint64_t)v; e->i = v; e->f = (double)v; break; }
    case GV_FLOAT32:{ float    v = 0.0f; rd_bytes(c, &v, 4); e->f = (double)v; e->i = (int64_t)v; e->u = 0; break; }
    case GV_BOOL:   { uint8_t  v = 0; rd_bytes(c, &v, 1); e->u = v ? 1 : 0; e->i = v ? 1 : 0; e->f = (double)(v ? 1 : 0); break; }
    case GV_UINT64: { e->u = rd_u64(c); e->i = (int64_t)e->u; e->f = (double)e->u; break; }
    case GV_INT64:  { e->i = rd_i64(c); e->u = (uint64_t)e->i; e->f = (double)e->i; break; }
    case GV_FLOAT64:{ double v = 0.0; rd_bytes(c, &v, 8); e->f = v; e->i = (int64_t)v; break; }
    default:        c->err = 1; break;
    }
}

/* Block layout of the ggml types we care about: bytes per block / block size. */
static int ggml_type_layout(int32_t t, int *block_elems, int *block_bytes)
{
    switch (t) {
    case 0:  *block_elems = 1;   *block_bytes = 4;   return 0;  /* F32   */
    case 1:  *block_elems = 1;   *block_bytes = 2;   return 0;  /* F16   */
    case 2:  *block_elems = 32;  *block_bytes = 18;  return 0;  /* Q4_0  */
    case 3:  *block_elems = 32;  *block_bytes = 20;  return 0;  /* Q4_1  */
    case 6:  *block_elems = 32;  *block_bytes = 22;  return 0;  /* Q5_0  */
    case 7:  *block_elems = 32;  *block_bytes = 24;  return 0;  /* Q5_1  */
    case 8:  *block_elems = 32;  *block_bytes = 34;  return 0;  /* Q8_0  */
    case 9:  *block_elems = 32;  *block_bytes = 36;  return 0;  /* Q8_1  */
    case 10: *block_elems = 256; *block_bytes = 84;  return 0;  /* Q2_K  */
    case 11: *block_elems = 256; *block_bytes = 110; return 0;  /* Q3_K  */
    case 12: *block_elems = 256; *block_bytes = 144; return 0;  /* Q4_K  */
    case 13: *block_elems = 256; *block_bytes = 176; return 0;  /* Q5_K  */
    case 14: *block_elems = 256; *block_bytes = 210; return 0;  /* Q6_K  */
    case 15: *block_elems = 256; *block_bytes = 292; return 0;  /* Q8_K  */
    case 24: *block_elems = 1;   *block_bytes = 1;   return 0;  /* I8    */
    case 25: *block_elems = 1;   *block_bytes = 2;   return 0;  /* I16   */
    case 26: *block_elems = 1;   *block_bytes = 4;   return 0;  /* I32   */
    case 27: *block_elems = 1;   *block_bytes = 8;   return 0;  /* I64   */
    case 28: *block_elems = 1;   *block_bytes = 8;   return 0;  /* F64   */
    case 30: *block_elems = 1;   *block_bytes = 2;   return 0;  /* BF16  */
    default: return -1;
    }
}

/* ------------------------------------------------------------------ open */

ornith_gguf *ornith_gguf_open(const char *path)
{
    struct stat st;
    ornith_gguf *g = NULL;
    cursor c;
    char magic[4];
    uint32_t version;
    uint64_t i;
    uint32_t align = 32;
    uint64_t data_off;
    uint64_t *offs = NULL;
    int fd = -1;

    fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ornith_gguf_open: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        fprintf(stderr, "ornith_gguf_open: cannot stat / file too small: %s\n", path);
        close(fd);
        return NULL;
    }

    g = (ornith_gguf *)calloc(1, sizeof(*g));
    if (!g) { close(fd); return NULL; }
    g->fd = fd;
    g->size = (size_t)st.st_size;
    g->base = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g->base == MAP_FAILED) {
        fprintf(stderr, "ornith_gguf_open: mmap failed: %s\n", strerror(errno));
        g->base = NULL;
        close(fd);
        free(g);
        return NULL;
    }

    cur_init(&c, g->base, g->size, 0);
    rd_bytes(&c, magic, 4);
    version = rd_u32(&c);
    if (c.err || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "ornith_gguf_open: not a GGUF file\n");
        goto fail;
    }
    if (version < 2 || version > 3) {
        fprintf(stderr, "ornith_gguf_open: unsupported GGUF version %u\n", version);
        goto fail;
    }
    g->n_tensors = rd_u64(&c);
    g->n_kv = rd_u64(&c);
    if (c.err || g->n_kv > 1000000u || g->n_tensors > 10000000u) {
        fprintf(stderr, "ornith_gguf_open: implausible header\n");
        goto fail;
    }

    g->kv = (kv_entry *)calloc(g->n_kv ? g->n_kv : 1, sizeof(kv_entry));
    g->ts = (ornith_tensor *)calloc(g->n_tensors ? g->n_tensors : 1, sizeof(ornith_tensor));
    if (!g->kv || !g->ts) goto fail;

    for (i = 0; i < g->n_kv; i++) {
        kv_entry *e = &g->kv[i];
        e->key = rd_str(&c, NULL);
        e->vtype = rd_u32(&c);
        if (c.err) break;
        if (e->vtype == GV_STRING) {
            e->str = rd_str(&c, NULL);
        } else if (e->vtype == GV_ARRAY) {
            uint64_t k;
            e->atype = rd_u32(&c);
            e->count = rd_u64(&c);
            if (c.err) break;
            if (e->atype == GV_STRING) {
                e->strs = (char **)calloc(e->count ? e->count : 1, sizeof(char *));
                if (!e->strs) { c.err = 1; break; }
                for (k = 0; k < e->count; k++) {
                    e->strs[k] = rd_str(&c, NULL);
                    if (c.err) break;
                }
            } else if (e->atype == GV_UINT32 || e->atype == GV_INT32) {
                e->i32 = (int32_t *)malloc(sizeof(int32_t) * (size_t)(e->count ? e->count : 1));
                if (!e->i32) { c.err = 1; break; }
                for (k = 0; k < e->count; k++) e->i32[k] = (int32_t)rd_u32(&c);
            } else {
                /* Skip payloads we never consume (float/int64 arrays...). */
                for (k = 0; k < e->count; k++) {
                    kv_entry tmp;
                    memset(&tmp, 0, sizeof(tmp));
                    rd_scalar(&c, e->atype, &tmp);
                    if (c.err) break;
                }
            }
        } else {
            rd_scalar(&c, e->vtype, e);
        }
        if (c.err) break;
    }
    if (c.err) {
        fprintf(stderr, "ornith_gguf_open: truncated or malformed metadata\n");
        goto fail;
    }

    /* general.alignment defaults to 32. */
    for (i = 0; i < g->n_kv; i++) {
        if (g->kv[i].key && strcmp(g->kv[i].key, "general.alignment") == 0)
            align = (uint32_t)g->kv[i].u;
    }
    if (align == 0 || (align & (align - 1)) != 0) align = 32;

    offs = (uint64_t *)calloc(g->n_tensors ? g->n_tensors : 1, sizeof(uint64_t));
    if (!offs) goto fail;
    for (i = 0; i < g->n_tensors; i++) {
        ornith_tensor *t = &g->ts[i];
        uint32_t nd, k;
        int be, bb;
        t->name = rd_str(&c, NULL);
        nd = rd_u32(&c);
        if (c.err) break;
        if (nd > 4) {
            fprintf(stderr, "ornith_gguf_open: tensor with %u dims\n", nd);
            goto fail;
        }
        t->n_dims = (int32_t)nd;
        for (k = 0; k < nd; k++) t->ne[k] = (int64_t)rd_u64(&c);
        for (k = nd; k < 4; k++) t->ne[k] = 1;
        t->type = (int32_t)rd_u32(&c);
        offs[i] = rd_u64(&c);
        if (c.err) break;
        t->n_elements = 1;
        for (k = 0; k < nd; k++) t->n_elements *= t->ne[k];
        if (ggml_type_layout(t->type, &be, &bb) == 0)
            t->nbytes = t->n_elements / be * bb;
        else
            t->nbytes = 0;
        t->data = NULL;
    }
    if (c.err) {
        fprintf(stderr, "ornith_gguf_open: truncated tensor index\n");
        goto fail;
    }

    /* Tensor data section starts at the next `align` boundary after the index. */
    data_off = (uint64_t)(c.p - (const uint8_t *)g->base);
    data_off = (data_off + align - 1) / align * align;
    if (data_off > g->size) {
        fprintf(stderr, "ornith_gguf_open: data offset beyond file size\n");
        goto fail;
    }
    for (i = 0; i < g->n_tensors; i++) {
        ornith_tensor *t = &g->ts[i];
        uint64_t off = offs[i];
        if (off > g->size - data_off || (uint64_t)t->nbytes > g->size - data_off - off) {
            fprintf(stderr, "ornith_gguf_open: tensor %s out of bounds\n", t->name);
            goto fail;
        }
        t->data = (const uint8_t *)g->base + data_off + off;
    }

    free(offs);
    return g;

fail:
    free(offs);
    ornith_gguf_close(g);
    return NULL;
}

void ornith_gguf_close(ornith_gguf *g)
{
    uint64_t i;
    if (!g) return;
    if (g->ts) {
        for (i = 0; i < g->n_tensors; i++) free((void *)g->ts[i].name);
        free(g->ts);
    }
    if (g->kv) {
        for (i = 0; i < g->n_kv; i++) {
            uint64_t k;
            free(g->kv[i].key);
            free(g->kv[i].str);
            if (g->kv[i].strs) {
                for (k = 0; k < g->kv[i].count; k++) free(g->kv[i].strs[k]);
                free(g->kv[i].strs);
            }
            free(g->kv[i].i32);
        }
        free(g->kv);
    }
    if (g->base && g->base != MAP_FAILED) munmap(g->base, g->size);
    if (g->fd >= 0) close(g->fd);
    free(g);
}

/* ---------------------------------------------------------- metadata API */

static kv_entry *find_kv(ornith_gguf *g, const char *key)
{
    uint64_t i;
    if (!g || !key) return NULL;
    for (i = 0; i < g->n_kv; i++)
        if (g->kv[i].key && strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    return NULL;
}

uint64_t ornith_gguf_get_u64(ornith_gguf *g, const char *key)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype == GV_STRING || e->vtype == GV_ARRAY) return 0;
    return e->u;
}

int64_t ornith_gguf_get_i64(ornith_gguf *g, const char *key)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype == GV_STRING || e->vtype == GV_ARRAY) return 0;
    return e->i;
}

double ornith_gguf_get_f64(ornith_gguf *g, const char *key)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype == GV_STRING || e->vtype == GV_ARRAY) return 0.0;
    return e->f;
}

const char *ornith_gguf_get_str(ornith_gguf *g, const char *key)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype != GV_STRING) return NULL;
    return e->str;
}

int64_t ornith_gguf_array_len(ornith_gguf *g, const char *key)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype != GV_ARRAY) return 0;
    return (int64_t)e->count;
}

const char *ornith_gguf_array_str(ornith_gguf *g, const char *key, int64_t i)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype != GV_ARRAY || e->atype != GV_STRING) return NULL;
    if (i < 0 || (uint64_t)i >= e->count) return NULL;
    return e->strs[i];
}

int32_t ornith_gguf_array_i32(ornith_gguf *g, const char *key, int64_t i)
{
    kv_entry *e = find_kv(g, key);
    if (!e || e->vtype != GV_ARRAY || !e->i32) return 0;
    if (i < 0 || (uint64_t)i >= e->count) return 0;
    return e->i32[i];
}

ornith_tensor *ornith_gguf_find(ornith_gguf *g, const char *name)
{
    uint64_t i;
    if (!g || !name) return NULL;
    for (i = 0; i < g->n_tensors; i++)
        if (g->ts[i].name && strcmp(g->ts[i].name, name) == 0) return &g->ts[i];
    return NULL;
}

uint64_t ornith_gguf_n_tensors(ornith_gguf *g) { return g ? g->n_tensors : 0; }

ornith_tensor *ornith_gguf_tensor_at(ornith_gguf *g, uint64_t i)
{
    if (!g || i >= g->n_tensors) return NULL;
    return &g->ts[i];
}

