/* q6x.c -- bit-exactness of our dequant vs llama.cpp's own to_float()
 * (ggml_get_type_traits(type)->to_float), on the SAME raw bytes from the gguf.
 *
 *   gcc -O2 -Iinclude -I<llama.cpp>/ggml/include q6x.c src/gguf.c src/dequant.c \
 *       -o bin/q6x -lm -L<llama.cpp>/build-multi/bin -lggml-base
 *   LD_LIBRARY_PATH=<llama.cpp>/build-multi/bin ./bin/q6x <model.gguf>
 *
 * Reports, per (tensor,row): element count, #mismatched floats, max ULP gap.
 */
#include "ornith.h"
#include "ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int32_t mono(float f)
{
    int32_t b;
    memcpy(&b, &f, 4);
    return (b < 0) ? (int32_t)(0x80000000u - (uint32_t)b) : b;
}

static void check(ornith_gguf *g, const char *name, long long rowidx)
{
    const ornith_tensor *t = ornith_gguf_find(g, name);
    if (!t) { printf("%-28s row %-7lld MISSING\n", name, rowidx); return; }

    const int64_t ne0   = t->ne[0];
    const int64_t rows  = t->ne[1] * t->ne[2] * t->ne[3];
    const int64_t rb    = t->nbytes / rows;
    const char   *p     = (const char *)t->data + rowidx * rb;

    float *ours   = (float *)malloc((size_t)ne0 * sizeof(float));
    float *theirs = (float *)malloc((size_t)ne0 * sizeof(float));
    if (!ours || !theirs) { printf("oom\n"); exit(1); }

    int rc1 = ornith_dequant_row(t->type, p, ne0, ours);
    const struct ggml_type_traits *tt = ggml_get_type_traits((enum ggml_type)t->type);
    if (rc1 != 0 || !tt || !tt->to_float) {
        printf("%-28s row %-7lld type=%d rc1=%d to_float=%p NO_COMPARE\n",
               name, rowidx, t->type, rc1, tt ? (void *)tt->to_float : NULL);
        goto out;
    }
    tt->to_float(p, theirs, (int64_t)ne0);

    long long nbad = 0, maxulp = 0, nzero = 0, nnan = 0;
    double maxabs = 0.0;
    int64_t first_bad = -1;
    for (int64_t i = 0; i < ne0; i++) {
        if (isnan(ours[i]) || isnan(theirs[i])) { nnan++; continue; }
        if (ours[i] == 0.0f && theirs[i] == 0.0f) { nzero++; continue; }
        long long d = (long long)mono(ours[i]) - (long long)mono(theirs[i]);
        if (d < 0) d = -d;
        if (d) {
            nbad++;
            if (first_bad < 0) first_bad = i;
            if (d > maxulp) maxulp = d;
            double a = fabs((double)ours[i] - (double)theirs[i]);
            if (a > maxabs) maxabs = a;
        }
    }
    printf("%-28s row %-7lld type=%2d n=%-5lld rowbytes=%-6lld mismatched=%lld "
           "max_ulp=%lld max_abs=%.3e first_bad=%lld  ex[0..3] ours=%a %a %a %a "
           "llama=%a %a %a %a\n",
           name, rowidx, t->type, (long long)ne0, (long long)rb, nbad, maxulp,
           maxabs, (long long)first_bad,
           ours[0], ours[1], ours[2], ours[3],
           theirs[0], theirs[1], theirs[2], theirs[3]);
out:
    free(ours); free(theirs);
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 2; }
    ornith_gguf *g = ornith_gguf_open(argv[1]);
    if (!g) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    /* Q6_K: lm_head decides the logits -> highest leverage */
    check(g, "output.weight", 0);
    check(g, "output.weight", 11751);
    check(g, "output.weight", 100000);
    check(g, "output.weight", 248319);
    /* Q6_K elsewhere */
    check(g, "blk.0.attn_qkv.weight", 0);
    check(g, "blk.0.attn_qkv.weight", 5000);
    /* Q4_K spot checks */
    check(g, "blk.0.ffn_down_exps.weight", 70LL * 2048);
    check(g, "blk.0.ffn_down_exps.weight", 0);
    check(g, "blk.3.attn_q.weight", 0);
    check(g, "blk.20.ffn_up_exps.weight", 1234);
    ornith_gguf_close(g);
    return 0;
}
