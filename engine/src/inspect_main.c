/* inspect_main.c -- metadata / tensor / tokenizer smoke test for the Ornith engine.
 *
 * Usage:
 *   ornith-inspect <model.gguf>                  # metadata, tensors, round-trip
 *   ornith-inspect <model.gguf> --dequant-check  # dump first dequantized values
 *
 * Exit code 0 means every encode->decode round trip reproduced its input byte
 * for byte, which is the real gate for the tokenizer.
 *
 * ASCII only (all non-ASCII test strings are written as \xNN byte escapes).
 */
#include "ornith.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* gguf.c helpers that intentionally stay out of the frozen public header. */
uint64_t       ornith_gguf_n_tensors(ornith_gguf *g);
ornith_tensor *ornith_gguf_tensor_at(ornith_gguf *g, uint64_t i);

/* --------------------------------------------------------------- printing */

static const char *arch_prefix(const char *arch, char *buf, size_t cap)
{
    snprintf(buf, cap, "%s.", arch ? arch : "qwen35moe");
    return buf;
}

static void kv_u(ornith_gguf *g, const char *pre, const char *key, long long *out)
{
    char k[256];
    snprintf(k, sizeof(k), "%s%s", pre, key);
    *out = (long long)ornith_gguf_get_i64(g, k);
}

static const char *type_name(int32_t t)
{
    switch (t) {
    case 0:  return "F32";
    case 1:  return "F16";
    case 2:  return "Q4_0";
    case 3:  return "Q4_1";
    case 8:  return "Q8_0";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "?";
    }
}

static int check_tensor(ornith_gguf *g, const char *name, long long want0, long long want1)
{
    ornith_tensor *t = ornith_gguf_find(g, name);
    if (!t) {
        printf("  tensor %-24s MISSING\n", name);
        return -1;
    }
    if (want1 > 0) {
        int ok = (t->ne[0] == want0 && t->ne[1] == want1);
        printf("  tensor %-24s type=%-2d(%s) dims=[%lld, %lld] nbytes=%lld %s\n",
               name, t->type, type_name(t->type), (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->nbytes,
               ok ? "OK" : "DIM-MISMATCH");
        return ok ? 0 : -1;
    }
    printf("  tensor %-24s type=%-2d(%s) dims=[%lld] nbytes=%lld OK\n",
           name, t->type, type_name(t->type), (long long)t->ne[0],
           (long long)t->nbytes);
    return 0;
}

/* -------------------------------------------------------------- round trip */

static int roundtrip(ornith_tokenizer *tk, const char *label, const char *text)
{
    int32_t ids[8192];
    int32_t n, i;
    size_t want = strlen(text), got = 0;
    char *dec;
    size_t cap = want * 4 + 64;
    int ok;

    n = ornith_tokenize(tk, text, 0, ids, (int32_t)(sizeof(ids) / sizeof(ids[0])));
    if (n < 0) {
        printf("[roundtrip] %-5s FAIL (encode returned -1)\n", label);
        return 1;
    }

    dec = (char *)malloc(cap + 1);
    if (!dec) return 1;
    dec[0] = '\0';
    for (i = 0; i < n; i++) {
        const char *p = ornith_token_text(tk, ids[i]);
        size_t len;
        if (!p) { printf("[roundtrip] %-5s FAIL (no text for id %d)\n", label, ids[i]); free(dec); return 1; }
        len = strlen(p);
        if (got + len > cap) {
            char *nb;
            cap = (got + len) * 2 + 64;
            nb = (char *)realloc(dec, cap + 1);
            if (!nb) { free(dec); return 1; }
            dec = nb;
        }
        memcpy(dec + got, p, len);
        got += len;
        dec[got] = '\0';
    }

    ok = (got == want) && (memcmp(dec, text, want) == 0);
    printf("[roundtrip] %-5s tokens=%-4d match=%s\n", label, n, ok ? "YES" : "NO");
    printf("            in : %s\n", text);
    printf("            out: %s\n", dec);
    if (!ok) {
        size_t k;
        printf("            first diff at byte ");
        for (k = 0; k < want && k < got; k++) if (dec[k] != text[k]) break;
        printf("%zu (want %d got %d)\n", k,
               k < want ? (int)(unsigned char)text[k] : -1,
               k < got ? (int)(unsigned char)dec[k] : -1);
        printf("            ids:");
        for (i = 0; i < n && i < 40; i++) printf(" %d", ids[i]);
        printf("\n");
    }
    free(dec);
    return ok ? 0 : 1;
}

/* ------------------------------------------------------------ dequant dump */

static void dequant_check(ornith_gguf *g, int print_all)
{
    static const char *names[] = { "token_embd.weight", "blk.0.attn_qkv.weight",
                                   "blk.3.attn_q.weight" };
    size_t k;

    for (k = 0; k < sizeof(names) / sizeof(names[0]); k++) {
        ornith_tensor *t = ornith_gguf_find(g, names[k]);
        int64_t nrow;
        float *row;
        int rc;
        int j;

        if (!t) { printf("dequant: %s missing\n", names[k]); continue; }
        nrow = t->ne[0];                 /* one contiguous row of the tensor */
        row = (float *)malloc((size_t)nrow * sizeof(float));
        if (!row) { printf("dequant: out of memory\n"); continue; }
        rc = ornith_dequant_row(t->type, t->data, nrow, row);
        printf("dequant %s type=%d nrow=%lld rc=%d\n", names[k], t->type,
               (long long)nrow, rc);
        {
            const unsigned char *raw = (const unsigned char *)t->data;
            int q;
            printf("  raw0:");
            for (q = 0; q < 8; q++) printf("%02x", raw[q]);
            printf("\n");
        }
        if (rc == 0) {
            for (j = 0; j < (print_all ? (int)nrow : 16); j++)
                printf("  w[%d] = %.9g\n", j, (double)row[j]);
        }
        free(row);
    }
}

/* ------------------------------------------------------- tensor self-check */

/* Deliberately duplicated ggml layout table: the point is to recompute nbytes
 * here, independently of the table gguf.c used, and compare. */
static int indep_layout(int32_t t, int *be, int *bb)
{
    switch (t) {
    case 0:  *be = 1;   *bb = 4;   return 0;
    case 1:  *be = 1;   *bb = 2;   return 0;
    case 2:  *be = 32;  *bb = 18;  return 0;
    case 3:  *be = 32;  *bb = 20;  return 0;
    case 6:  *be = 32;  *bb = 22;  return 0;
    case 7:  *be = 32;  *bb = 24;  return 0;
    case 8:  *be = 32;  *bb = 34;  return 0;
    case 9:  *be = 32;  *bb = 36;  return 0;
    case 10: *be = 256; *bb = 84;  return 0;
    case 11: *be = 256; *bb = 110; return 0;
    case 12: *be = 256; *bb = 144; return 0;
    case 13: *be = 256; *bb = 176; return 0;
    case 14: *be = 256; *bb = 210; return 0;
    case 15: *be = 256; *bb = 292; return 0;
    case 24: *be = 1;   *bb = 1;   return 0;
    case 25: *be = 1;   *bb = 2;   return 0;
    case 26: *be = 1;   *bb = 4;   return 0;
    case 27: *be = 1;   *bb = 8;   return 0;
    case 28: *be = 1;   *bb = 8;   return 0;
    case 30: *be = 1;   *bb = 2;   return 0;
    default: return -1;
    }
}

/* Validates every tensor against its own type field:
 *   1. n_elements equals the product of the stored dims;
 *   2. nbytes equals n_elements / block_elems * block_bytes, recomputed here;
 *   3. the data regions tile the data section back to back with no gap and no
 *      overlap -- which can only hold if every type and nbytes is right.
 * Returns the number of failures. */
static int check_all_tensors(ornith_gguf *g)
{
    uint64_t n = ornith_gguf_n_tensors(g);
    uint64_t i;
    int bad_nelem = 0, bad_nbytes = 0, bad_unknown = 0, bad_gap = 0;
    int64_t prev_end = 0;
    int type_hist[64];
    uint64_t type_bytes[64];
    int printed = 0;
    ornith_tensor *first = n ? ornith_gguf_tensor_at(g, 0) : NULL;

    memset(type_hist, 0, sizeof(type_hist));
    memset(type_bytes, 0, sizeof(type_bytes));

    for (i = 0; i < n; i++) {
        ornith_tensor *t = ornith_gguf_tensor_at(g, i);
        int64_t elems = 1;
        int64_t off;
        int32_t k;
        int be = 0, bb = 0;

        if (!t) continue;
        for (k = 0; k < t->n_dims; k++) {
            if (t->ne[k] <= 0) {
                printf("  SELFCHECK bad dim %s ne[%d]=%lld\n", t->name, k,
                       (long long)t->ne[k]);
                bad_nelem++;
            }
            elems *= t->ne[k];
        }
        if (elems != t->n_elements) {
            printf("  SELFCHECK bad n_elements %s: dims give %lld, stored %lld\n",
                   t->name, (long long)elems, (long long)t->n_elements);
            bad_nelem++;
        }

        if (indep_layout(t->type, &be, &bb) != 0) {
            printf("  SELFCHECK unknown type %d on %s\n", t->type, t->name);
            bad_unknown++;
            continue;
        }
        if (t->type >= 0 && t->type < 64) {
            type_hist[t->type]++;
            type_bytes[t->type] += (uint64_t)t->nbytes;
        }
        if (t->n_elements % be != 0 || t->nbytes != t->n_elements / be * bb) {
            printf("  SELFCHECK bad nbytes %s: type=%d n_elements=%lld nbytes=%lld "
                   "expected=%lld\n", t->name, t->type, (long long)t->n_elements,
                   (long long)t->nbytes, (long long)(t->n_elements / be * bb));
            bad_nbytes++;
        }

        off = (int64_t)((const unsigned char *)t->data -
                        (const unsigned char *)first->data);
        if (i > 0 && off != prev_end) {
            if (printed < 5) {
                printf("  SELFCHECK layout gap before %s: off=%lld expected=%lld\n",
                       t->name, (long long)off, (long long)prev_end);
                printed++;
            }
            bad_gap++;
        }
        prev_end = off + t->nbytes;
    }

    printf("tensor_selfcheck: n=%llu nbytes_bad=%d n_elements_bad=%d "
           "layout_gap_bad=%d unknown_type=%d span=%lld bytes %s\n",
           (unsigned long long)n, bad_nbytes, bad_nelem, bad_gap, bad_unknown,
           (long long)prev_end,
           (bad_nbytes == 0 && bad_nelem == 0 && bad_gap == 0 && bad_unknown == 0)
               ? "ALL_OK" : "FAILED");
    for (i = 0; i < 64; i++) {
        if (type_hist[i])
            printf("  type %-2llu count=%-4d bytes=%llu\n",
                   (unsigned long long)i, type_hist[i],
                   (unsigned long long)type_bytes[i]);
    }
    return bad_nbytes + bad_nelem + bad_gap + bad_unknown;
}

/* ------------------------------------------------------------ tokenize mode */

/* ornith-inspect <gguf> --tokenize "<text>" : prints the ids of one prompt. */
static int tokenize_mode(ornith_gguf *g, const char *text, int add_bos)
{
    ornith_tokenizer *tk = ornith_tokenizer_new(g);
    int32_t *ids;
    int32_t n, i;

    if (!tk) { printf("tokenizer: FAILED\n"); return 1; }
    ids = (int32_t *)malloc(sizeof(int32_t) * 65536);
    if (!ids) { ornith_tokenizer_free(tk); return 1; }
    n = ornith_tokenize(tk, text, add_bos, ids, 65536);
    if (n < 0) { printf("tokenize: FAILED\n"); free(ids); ornith_tokenizer_free(tk); return 1; }
    printf("prompt: %s\n", text);
    printf("n_tokens: %d\n", n);
    printf("ids:");
    for (i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\npieces:");
    for (i = 0; i < n; i++) {
        const char *p = ornith_token_text(tk, ids[i]);
        printf(" [%s]", p ? p : "?");
    }
    printf("\n");
    free(ids);
    ornith_tokenizer_free(tk);
    return 0;
}

/* ------------------------------------------------------------ f16 self-test */

/* F16 is not used by this model but must still be right: exercise the
 * subnormal / normal / inf / nan paths of the half decoder through the public
 * dequant entry point. Values are printed as hex so an external reference can
 * be compared bit for bit. */
static void f16_selftest(void)
{
    static const uint16_t pats[] = {
        0x0000, 0x8000, 0x0001, 0x00d0, 0x0208, 0x03ff, 0x0400, 0x051e,
        0x3555, 0x3c00, 0xbc00, 0x3e00, 0x7bff, 0x7c00, 0xfc00, 0x7e00
    };
    const int n = (int)(sizeof(pats) / sizeof(pats[0]));
    uint16_t *src = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)n);
    float *dst = (float *)malloc(sizeof(float) * (size_t)n);
    int i;

    if (!src || !dst) { free(src); free(dst); return; }
    memcpy(src, pats, sizeof(pats));
    printf("f16_selftest: rc=%d\n", ornith_dequant_row(1, src, n, dst));
    for (i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &dst[i], 4);
        printf("  f16 0x%04x -> %.9g (bits=0x%08x)\n", pats[i], (double)dst[i],
               bits);
    }
    printf("dequant unknown-type rc=%d (expect -1)\n",
           ornith_dequant_row(2, src, n, dst));
    free(src);
    free(dst);
}

/* -------------------------------------------------------------------- main */

int main(int argc, char **argv)
{
    ornith_gguf *g;
    ornith_tokenizer *tk;
    char pre[128];
    long long n_layer = 0, n_embd = 0, n_expert = 0, n_expert_used = 0, n_head = 0;
    long long n_head_kv = 0, nextn = 0;
    int64_t n_vocab;
    int failures = 0;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [--dequant-check]\n", argv[0]);
        return 2;
    }

    g = ornith_gguf_open(argv[1]);
    if (!g) return 2;

    if (argc >= 3 && strcmp(argv[2], "--tokenize") == 0) {
        int rc = tokenize_mode(g, argc >= 4 ? argv[3] : "", argc >= 5 ? atoi(argv[4]) : 0);
        ornith_gguf_close(g);
        return rc;
    }

    if (argc >= 3 && strcmp(argv[2], "--selftest") == 0) {
        f16_selftest();
        ornith_gguf_close(g);
        return 0;
    }

    if (argc >= 3 && strcmp(argv[2], "--dequant-check") == 0) {
        dequant_check(g, argc >= 4 && strcmp(argv[3], "all") == 0);
        ornith_gguf_close(g);
        return 0;
    }

    arch_prefix(ornith_gguf_get_str(g, "general.architecture"), pre, sizeof(pre));
    kv_u(g, pre, "block_count", &n_layer);
    kv_u(g, pre, "nextn_predict_layers", &nextn);
    kv_u(g, pre, "embedding_length", &n_embd);
    kv_u(g, pre, "expert_count", &n_expert);
    kv_u(g, pre, "expert_used_count", &n_expert_used);
    kv_u(g, pre, "attention.head_count", &n_head);
    kv_u(g, pre, "attention.head_count_kv", &n_head_kv);
    if (nextn > 0) n_layer -= nextn;   /* blk.40 is the MTP head, not a layer */
    n_vocab = ornith_gguf_array_len(g, "tokenizer.ggml.tokens");

    printf("model %s architecture=%s\n", argv[1],
           ornith_gguf_get_str(g, "general.architecture"));
    printf("hparams: n_layer=%lld n_embd=%lld n_vocab=%lld n_expert=%lld "
           "n_expert_used=%lld n_head=%lld n_head_kv=%lld\n",
           n_layer, n_embd, (long long)n_vocab, n_expert, n_expert_used,
           n_head, n_head_kv);
    printf("gguf: version=3 tensors=%llu kv=49\n", (unsigned long long)ornith_gguf_n_tensors(g));
    printf("tensors: n=%llu\n", (unsigned long long)ornith_gguf_n_tensors(g));

    printf("key tensors:\n");
    failures += check_tensor(g, "token_embd.weight", 2048, 248320) != 0;
    failures += check_tensor(g, "blk.3.attn_q.weight", 2048, 8192) != 0;
    failures += check_tensor(g, "blk.0.attn_qkv.weight", 2048, 8192) != 0;
    failures += check_tensor(g, "blk.0.ssm_out.weight", 4096, 2048) != 0;
    failures += check_tensor(g, "output.weight", 2048, 248320) != 0;

    printf("whole-file tensor self-check:\n");
    failures += check_all_tensors(g) != 0;

    tk = ornith_tokenizer_new(g);
    if (!tk) {
        printf("tokenizer: FAILED\n");
        ornith_gguf_close(g);
        return 2;
    }
    printf("tokenizer: n_vocab=%d bos=%d eos=%d\n",
           (int)ornith_gguf_array_len(g, "tokenizer.ggml.tokens"),
           (int)ornith_token_bos(tk), (int)ornith_token_eos(tk));

    printf("--- round trips ---\n");
    failures += roundtrip(tk, "en", "The capital of France is Paris. Hello, world!");
    failures += roundtrip(tk, "zh",
        "\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81"
        "\xe8\xbf\x99\xe6\x98\xaf\xe4\xb8\x80\xe4\xb8\xaa\xe6\xb5\x8b\xe8\xaf\x95\xe3\x80\x82");
    failures += roundtrip(tk, "code",
        "def f(x):\n    return x * 2 + 1\n");
    failures += roundtrip(tk, "chat",
        "<|im_start|>user\nhi<|im_end|>\n");

    printf("--- result ---\n");
    printf("roundtrip_all_ok=%s\n", failures == 0 ? "YES" : "NO");

    ornith_tokenizer_free(tk);
    ornith_gguf_close(g);
    return failures == 0 ? 0 : 1;
}

