/* xrow.c -- canonical dequant row dump. Build it twice:
 *   gcc -O2 -Iinclude tests/xrow.c src/gguf.c src/dequant.c -o bin/xrow_e1 -lm
 *   gcc -O2 -Iinclude tests/xrow.c tests/ref_impl.c      -o bin/xrow_ref -lm
 * and diff the output: identical numbers => both dequant paths agree. */
#include "ornith.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static void row(const ornith_tensor *t, long long rowidx, const char *why)
{
    if (!t) { printf("%-22s MISSING\n", why); return; }
    int64_t in = t->ne[0];
    int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    int64_t rb = t->nbytes / rows;
    float *b = (float *)malloc((size_t)in * sizeof(float));
    const void *p = (const char *)t->data + rowidx * rb;
    if (ornith_dequant_row(t->type, p, in, b) != 0) { printf("%-22s DEQUANT_FAIL\n", why); return; }
    double sum = 0.0, ss = 0.0;
    for (int64_t i = 0; i < in; i++) { sum += b[i]; ss += (double)b[i] * b[i]; }
    printf("%-22s type=%2d n=%5lld sum=%+.8f rms=%.8f first=%+.8f %+.8f %+.8f %+.8f\n", why,
           t->type, (long long)in, sum, sqrt(ss / (double)in), b[0], b[1], b[2], b[3]);
    free(b);
}

int main(int argc, char **argv)
{
    ornith_gguf *g = ornith_gguf_open(argv[1]);
    if (!g) return 1;
    row(ornith_gguf_find(g, "token_embd.weight"), 760, "token_embd[760]");
    row(ornith_gguf_find(g, "blk.0.attn_qkv.weight"), 0, "blk.0.attn_qkv[0]");
    row(ornith_gguf_find(g, "blk.0.attn_qkv.weight"), 5000, "blk.0.attn_qkv[5000]");
    row(ornith_gguf_find(g, "blk.3.attn_q.weight"), 0, "blk.3.attn_q[0]");
    row(ornith_gguf_find(g, "blk.0.ffn_down_exps.weight"), 70LL * 2048, "blk.0.down_exps[70]");
    row(ornith_gguf_find(g, "output.weight"), 11751, "output[11751]");
    ornith_gguf_close(g);
    return 0;
}
