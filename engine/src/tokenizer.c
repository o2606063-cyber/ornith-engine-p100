/* tokenizer.c -- byte-level BPE (GPT-2 / Qwen style) rebuilt from GGUF metadata.
 *
 * Vocabulary layout of this model (verified against the file):
 *   ids 0..255        the 256 single-byte tokens, in GPT-2 bytes_to_unicode order
 *   ids ..248043      ordinary learned merges
 *   ids 248044..      control / user-defined specials ("<|im_start|>" ...)
 *     and "[PADnnnnnn]" placeholders (type 5 = unused)
 *
 * Encoding: GPT-2 style pre-tokenization (ASCII approximation of the Qwen regex)
 * followed by rank-ordered BPE merges. Decoding: reverse the unicode<->byte
 * mapping so that "G-dot" (U+0120) becomes a real space and "C-dot" (U+010A)
 * becomes a newline.
 *
 * ASCII only.
 */
#include "ornith.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CP_TAB 400u
#define GGUF_TOKEN_CONTROL      3
#define GGUF_TOKEN_USER_DEFINED 4

/* ------------------------------------------------------- string hash table */

typedef struct {
    uint64_t    h;
    const char *key;    /* borrowed pointer, stable for the tokenizer lifetime */
    uint32_t    klen;
    int32_t     val;
} hslot;

typedef struct {
    hslot   *s;
    uint32_t mask;
    uint32_t count;
} htab;

static uint64_t fnv1a(const char *p, uint32_t n)
{
    uint64_t h = 1469598103934665603ULL;
    uint32_t i;
    for (i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int ht_init(htab *t, uint32_t cap)
{
    uint32_t p = 16;
    t->s = NULL;
    t->mask = 0;
    t->count = 0;
    while (p < cap) p <<= 1;
    t->s = (hslot *)calloc(p, sizeof(hslot));
    if (!t->s) return -1;
    t->mask = p - 1;
    return 0;
}

static void ht_free(htab *t)
{
    free(t->s);
    t->s = NULL;
    t->mask = 0;
    t->count = 0;
}

static int32_t ht_get(const htab *t, const char *key, uint32_t klen)
{
    uint64_t h;
    uint32_t i;
    if (!t->s) return -1;
    h = fnv1a(key, klen);
    i = (uint32_t)h & t->mask;
    for (;;) {
        const hslot *sl = &t->s[i];
        if (!sl->key) return -1;
        if (sl->h == h && sl->klen == klen && memcmp(sl->key, key, klen) == 0)
            return sl->val;
        i = (i + 1) & t->mask;
    }
}

/* First insertion wins: for duplicate token spellings the lowest id is kept. */
static void ht_put(htab *t, const char *key, uint32_t klen, int32_t val)
{
    uint64_t h;
    uint32_t i;
    if (!t->s) return;
    h = fnv1a(key, klen);
    i = (uint32_t)h & t->mask;
    for (;;) {
        hslot *sl = &t->s[i];
        if (!sl->key) {
            sl->h = h;
            sl->key = key;
            sl->klen = klen;
            sl->val = val;
            t->count++;
            return;
        }
        if (sl->h == h && sl->klen == klen && memcmp(sl->key, key, klen) == 0) return;
        i = (i + 1) & t->mask;
    }
}

/* ---------------------------------------------------------------- structs */

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  id;
} sym_t;

struct ornith_tokenizer {
    ornith_gguf *g;
    int32_t      n_vocab;
    const char **tok;
    int32_t     *tok_type;
    char       **dec;      /* lazily decoded byte-mapped text per id */
    int32_t      bos;
    int32_t      eos;

    int32_t      byte_to_id[256];
    uint32_t     byte_to_cp[256];
    int16_t      cp_to_byte[CP_TAB];

    htab         vocab;    /* token text -> id */
    htab         merge;    /* merged pair text -> merge rank */

    int32_t     *spec;     /* ids that match literally inside the input text */
    uint32_t     n_spec;

    sym_t       *sym;
    uint32_t     sym_cap;
    char        *map;      /* raw bytes re-encoded as byte-level unicode text */
    uint32_t     map_cap;

    char        *arena;    /* owns merge-key bytes */
};

/* --------------------------------------------------------- byte<->unicode */

/* GPT-2 bytes_to_unicode(): byte -> codepoint, plus the inverse table. */
static void build_byte_maps(int16_t *cp_to_byte, uint32_t *byte_to_cp, int32_t *byte_rank)
{
    int32_t bs[256];
    int32_t cs[256];
    int nb = 0;
    int b, i;

    for (b = 33; b <= 126; b++) { bs[nb] = b; nb++; }
    for (b = 161; b <= 172; b++) { bs[nb] = b; nb++; }
    for (b = 174; b <= 255; b++) { bs[nb] = b; nb++; }
    for (i = 0; i < nb; i++) cs[i] = bs[i];
    {
        int extra = 0;
        for (b = 0; b < 256; b++) {
            int found = 0;
            for (i = 0; i < nb; i++) if (bs[i] == b) { found = 1; break; }
            if (!found) {
                bs[nb] = b;
                cs[nb] = 256 + extra;
                extra++;
                nb++;
            }
        }
    }

    for (i = 0; i < (int)CP_TAB; i++) cp_to_byte[i] = (int16_t)-1;
    for (i = 0; i < nb; i++) {
        if (cs[i] >= 0 && (uint32_t)cs[i] < CP_TAB) cp_to_byte[cs[i]] = (int16_t)bs[i];
        byte_to_cp[bs[i]] = (uint32_t)cs[i];
        byte_rank[bs[i]] = i;
    }
}

static int utf8_encode(uint32_t cp, char *out)
{
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int utf8_decode(const char *s, size_t n, uint32_t *cp)
{
    const unsigned char *u = (const unsigned char *)s;
    if (n == 0) return 0;
    if (u[0] < 0x80) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0) == 0xC0 && n >= 2) {
        *cp = ((uint32_t)(u[0] & 0x1F) << 6) | (u[1] & 0x3F);
        return 2;
    }
    if ((u[0] & 0xF0) == 0xE0 && n >= 3) {
        *cp = ((uint32_t)(u[0] & 0x0F) << 12) | ((uint32_t)(u[1] & 0x3F) << 6) | (u[2] & 0x3F);
        return 3;
    }
    if ((u[0] & 0xF8) == 0xF0 && n >= 4) {
        *cp = ((uint32_t)(u[0] & 0x07) << 18) | ((uint32_t)(u[1] & 0x3F) << 12) |
              ((uint32_t)(u[2] & 0x3F) << 6) | (u[3] & 0x3F);
        return 4;
    }
    *cp = u[0];
    return 1;
}

/* --------------------------------------------------------------- lifecycle */

/* Sort special tokens longest-first so greedy literal matching is unambiguous.
 * qsort has no context argument, so the tokenizer is passed through a file
 * scope pointer; ornith_tokenizer_new is not reentrant during this sort. */
static struct ornith_tokenizer *g_sort_tok;

static int cmp_spec_len(const void *a, const void *b)
{
    const ornith_tokenizer *t = g_sort_tok;
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    size_t la = strlen(t->tok[ia]);
    size_t lb = strlen(t->tok[ib]);
    if (la != lb) return (la < lb) ? 1 : -1;   /* longest first */
    return (ia < ib) ? -1 : (ia > ib);
}

ornith_tokenizer *ornith_tokenizer_new(ornith_gguf *g)
{
    ornith_tokenizer *t;
    int64_t n, nm, i;
    int32_t byte_rank[256];

    if (!g) return NULL;
    n = ornith_gguf_array_len(g, "tokenizer.ggml.tokens");
    if (n <= 0 || n > (int64_t)1 << 24) {
        fprintf(stderr, "ornith_tokenizer_new: no tokenizer.ggml.tokens in GGUF\n");
        return NULL;
    }

    t = (ornith_tokenizer *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->g = g;
    t->n_vocab = (int32_t)n;
    t->bos = (int32_t)ornith_gguf_get_i64(g, "tokenizer.ggml.bos_token_id");
    t->eos = (int32_t)ornith_gguf_get_i64(g, "tokenizer.ggml.eos_token_id");

    t->tok = (const char **)calloc((size_t)n, sizeof(char *));
    t->tok_type = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    t->dec = (char **)calloc((size_t)n, sizeof(char *));
    if (!t->tok || !t->tok_type || !t->dec) goto fail;

    for (i = 0; i < n; i++) {
        const char *s = ornith_gguf_array_str(g, "tokenizer.ggml.tokens", i);
        t->tok[i] = s ? s : "";
        t->tok_type[i] = ornith_gguf_array_i32(g, "tokenizer.ggml.token_type", i);
    }

    if (ht_init(&t->vocab, (uint32_t)(n * 2)) != 0) goto fail;
    for (i = 0; i < n; i++) {
        size_t len = strlen(t->tok[i]);
        ht_put(&t->vocab, t->tok[i], (uint32_t)len, (int32_t)i);
    }

    /* merges: "left right" -> the merged token is the string with that one
     * separating blank removed, which is also exactly the key BPE needs. */
    nm = ornith_gguf_array_len(g, "tokenizer.ggml.merges");
    if (nm > 0) {
        size_t total = 0;
        size_t pos = 0;
        if (ht_init(&t->merge, (uint32_t)(nm * 2)) != 0) goto fail;
        for (i = 0; i < nm; i++) {
            const char *m = ornith_gguf_array_str(g, "tokenizer.ggml.merges", i);
            if (m) total += strlen(m);
        }
        t->arena = (char *)malloc(total + 1);
        if (!t->arena) goto fail;
        for (i = 0; i < nm; i++) {
            const char *m = ornith_gguf_array_str(g, "tokenizer.ggml.merges", i);
            const char *sp;
            size_t llen, rlen, klen;
            char *dst;
            if (!m) continue;
            sp = strchr(m, ' ');
            if (!sp) continue;
            llen = (size_t)(sp - m);
            rlen = strlen(sp + 1);
            if (llen == 0 || rlen == 0) continue;
            klen = llen + rlen;
            dst = t->arena + pos;
            memcpy(dst, m, llen);
            memcpy(dst + llen, sp + 1, rlen);
            pos += klen;
            ht_put(&t->merge, dst, (uint32_t)klen, (int32_t)i);
        }
    }

    build_byte_maps(t->cp_to_byte, t->byte_to_cp, byte_rank);
    for (i = 0; i < 256; i++) {
        char u8[4];
        int len = utf8_encode(t->byte_to_cp[i], u8);
        int32_t id = ht_get(&t->vocab, u8, (uint32_t)len);
        t->byte_to_id[i] = (id >= 0) ? id : byte_rank[i];
    }

    /* literal special tokens */
    {
        uint32_t k = 0;
        t->spec = (int32_t *)calloc((size_t)n, sizeof(int32_t));
        if (!t->spec) goto fail;
        for (i = 0; i < n; i++) {
            int32_t ty = t->tok_type[i];
            if (ty == GGUF_TOKEN_CONTROL || ty == GGUF_TOKEN_USER_DEFINED)
                t->spec[k++] = (int32_t)i;
        }
        t->n_spec = k;
        g_sort_tok = t;
        qsort(t->spec, k, sizeof(int32_t), cmp_spec_len);
        g_sort_tok = NULL;
    }

    return t;

fail:
    ornith_tokenizer_free(t);
    return NULL;
}

void ornith_tokenizer_free(ornith_tokenizer *t)
{
    if (!t) return;
    if (t->dec) {
        int32_t i;
        for (i = 0; i < t->n_vocab; i++) free(t->dec[i]);
        free(t->dec);
    }
    free((void *)t->tok);
    free(t->tok_type);
    free(t->spec);
    free(t->sym);
    free(t->map);
    free(t->arena);
    ht_free(&t->vocab);
    ht_free(&t->merge);
    free(t);
}

int32_t ornith_token_eos(ornith_tokenizer *t) { return t ? t->eos : -1; }
int32_t ornith_token_bos(ornith_tokenizer *t) { return t ? t->bos : -1; }

/* ---------------------------------------------------------------- decoding */

const char *ornith_token_text(ornith_tokenizer *t, int32_t id)
{
    const char *s;
    size_t n, i, w;
    char *buf;

    if (!t || id < 0 || id >= t->n_vocab) return NULL;
    if (t->dec[id]) return t->dec[id];

    s = t->tok[id];
    n = strlen(s);
    buf = (char *)malloc(n + 1);
    if (!buf) return NULL;

    w = 0;
    i = 0;
    while (i < n) {
        uint32_t cp = 0;
        int adv = utf8_decode(s + i, n - i, &cp);
        if (adv <= 0) { buf[w++] = s[i]; i++; continue; }
        if (cp < CP_TAB && t->cp_to_byte[cp] >= 0) {
            buf[w++] = (char)t->cp_to_byte[cp];
        } else {
            memcpy(buf + w, s + i, (size_t)adv);
            w += (size_t)adv;
        }
        i += (size_t)adv;
    }
    buf[w] = '\0';
    t->dec[id] = buf;
    return buf;
}

/* ---------------------------------------------------------------- encoding */


/* Greedy literal match of a control / user-defined token at `pos`. */
static int match_special(const ornith_tokenizer *t, const char *s, size_t n,
                         size_t pos, int32_t *out_id)
{
    uint32_t k;
    for (k = 0; k < t->n_spec; k++) {
        int32_t id = t->spec[k];
        const char *tok = t->tok[id];
        size_t len = strlen(tok);
        if (len == 0 || pos + len > n) continue;
        if (s[pos] != tok[0]) continue;
        if (memcmp(s + pos, tok, len) == 0) { *out_id = id; return 1; }
    }
    return 0;
}

static int bpe_piece(ornith_tokenizer *t, const char *s, uint32_t n,
                     int32_t *out, int32_t cap, int32_t *cnt)
{
    uint32_t i, nsym, w, mlen;
    const char *map;

    if (n == 0) return 0;

    /* The vocabulary and the merge table are keyed by the byte-level unicode
     * spelling of each byte (space is stored as U+0120, two UTF-8 bytes), not by
     * the raw byte.  Re-encode the piece into that shape first; symbols are
     * slices of `map`, so merging stays a pure pointer/length operation. */
    if (2 * n + 8 > t->map_cap) {
        char *p = (char *)realloc(t->map, (size_t)2 * n + 8);
        if (!p) return -1;
        t->map = p;
        t->map_cap = 2 * n + 8;
    }
    if (n > t->sym_cap) {
        sym_t *p = (sym_t *)realloc(t->sym, sizeof(sym_t) * n);
        if (!p) return -1;
        t->sym = p;
        t->sym_cap = n;
    }

    map = t->map;
    mlen = 0;
    for (i = 0; i < n; i++) {
        unsigned char b = (unsigned char)s[i];
        int len = utf8_encode(t->byte_to_cp[b], t->map + mlen);
        t->sym[i].off = mlen;
        t->sym[i].len = (uint32_t)len;
        t->sym[i].id = t->byte_to_id[b];
        mlen += (uint32_t)len;
    }
    nsym = n;

    while (nsym >= 2) {
        int32_t bestrank = 0x7FFFFFFF;
        uint32_t best = 0;
        int have = 0;
        uint32_t bl, br, boff;
        int32_t nid;

        for (i = 0; i + 1 < nsym; i++) {
            uint32_t off = t->sym[i].off;
            uint32_t len = t->sym[i].len + t->sym[i + 1].len;
            int32_t r = ht_get(&t->merge, map + off, len);
            if (r >= 0 && r < bestrank) { bestrank = r; best = i; have = 1; }
        }
        if (!have) break;

        bl = t->sym[best].len;
        br = t->sym[best + 1].len;
        boff = t->sym[best].off;
        nid = ht_get(&t->vocab, map + boff, bl + br);
        if (nid < 0) break;

        w = 0;
        for (i = 0; i < nsym; ) {
            if (i + 1 < nsym && t->sym[i].len == bl && t->sym[i + 1].len == br &&
                memcmp(map + t->sym[i].off, map + boff, bl + br) == 0) {
                t->sym[w].off = t->sym[i].off;
                t->sym[w].len = bl + br;
                t->sym[w].id = nid;
                w++;
                i += 2;
            } else {
                t->sym[w] = t->sym[i];
                w++;
                i++;
            }
        }
        if (w == nsym) break;   /* safety: no progress */
        nsym = w;
    }

    for (i = 0; i < nsym; i++) {
        if (*cnt >= cap) return -1;
        out[(*cnt)++] = t->sym[i].id;
    }
    return 0;
}

/* Byte class, matching the Qwen/GPT-2 pre-tokenization regex:
 *   0 space/tab, 1 letter (every non-ASCII byte counts as a letter so CJK runs
 *   stay in one piece), 2 digit, 3 symbol, 4 CR/LF. */
static int bclass(unsigned char c)
{
    if (c == '\r' || c == '\n') return 4;
    if (c == ' ' || c == '\t') return 0;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) return 1;
    if (c >= '0' && c <= '9') return 2;
    return 3;
}

/* Pre-tokenization over one run of ordinary text; mirrors the regex
 *   [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
 *   | \s+(?!\S) | \s+
 * The leading "?single blank" is what turns " capital" into one piece, which is
 * what lets the merges produce a single "G-dot capital" token. */
static int encode_chunk(ornith_tokenizer *t, const char *s, uint32_t n,
                        int32_t *out, int32_t cap, int32_t *cnt)
{
    uint32_t i = 0;
    while (i < n) {
        uint32_t j = i;
        int c = bclass((unsigned char)s[i]);

        if (c == 0 && i + 1 < n && bclass((unsigned char)s[i + 1]) == 1) {
            j = i + 1;                                  /* blank + letters */
            while (j < n && bclass((unsigned char)s[j]) == 1) j++;
        } else if (c == 1) {
            while (j < n && bclass((unsigned char)s[j]) == 1) j++;
        } else if (c == 2) {
            j = i + 1;                                  /* one digit per piece */
        } else if (c == 3 || (c == 0 && i + 1 < n && bclass((unsigned char)s[i + 1]) == 3)) {
            if (c == 0) j++;                            /* blank + symbols */
            while (j < n && bclass((unsigned char)s[j]) == 3) j++;
            while (j < n && bclass((unsigned char)s[j]) == 4) j++;
        } else if (c == 4) {
            while (j < n && bclass((unsigned char)s[j]) == 4) j++;
        } else {
            j = i;
            while (j < n && bclass((unsigned char)s[j]) == 0) j++;
            if (j < n && j - i > 1) j--;                /* keep one blank for the next piece */
        }
        if (j <= i) j = i + 1;
        if (bpe_piece(t, s + i, j - i, out, cap, cnt) != 0) return -1;
        i = j;
    }
    return 0;
}
int32_t ornith_tokenize(ornith_tokenizer *t, const char *text, int add_bos,
                        int32_t *out, int32_t out_cap)
{
    size_t n, pos;
    int32_t cnt = 0;

    if (!t || !text || !out || out_cap <= 0) return -1;
    n = strlen(text);
    pos = 0;

    if (add_bos && t->bos >= 0) {
        if (cnt >= out_cap) return -1;
        out[cnt++] = t->bos;
    }

    while (pos < n) {
        int32_t sid;
        size_t chunk_end;

        if (match_special(t, text, n, pos, &sid)) {
            if (cnt >= out_cap) return -1;
            out[cnt++] = sid;
            pos += strlen(t->tok[sid]);
            continue;
        }

        chunk_end = pos;
        while (chunk_end < n) {
            int32_t dummy;
            if (match_special(t, text, n, chunk_end, &dummy)) break;
            chunk_end++;
        }
        if (encode_chunk(t, text + pos, (uint32_t)(chunk_end - pos),
                         out, out_cap, &cnt) != 0)
            return -1;
        pos = chunk_end;
    }

    return cnt;
}

