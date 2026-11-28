#!/usr/bin/env python3
"""G126: batch the MoE half of the prefill cross-card reduce.

`g71_moe_tail()` (model_gpu2.cu:6230) is called once per position from the
layer-major loop at 7200-7204 and does, for each row i of the batched MoE
result:  reduce(part) -> residual 2.  `gb[c].Yb` is a contiguous n-row buffer,
so all n rows can be exchanged in a handful of chunked round trips instead of n.

The batched form is BIT IDENTICAL: every row is summed on its own as
Yb0[row][j] + Yb1[row][j] and written back to both cards, exactly as the
per-row path does.

Guard: ORNITH_PREFILL_BATCH_REDUCE=1 (default 0 -> the original loop runs
unchanged, so the default binary cannot change behaviour).  The per-position
alignment path (`pf_align`) keeps the original loop, because it deliberately
forces a rendezvous on every row.

ASCII only.  Byte-level edit; line endings preserved exactly.
"""
import hashlib, sys

import os
TREE = sys.argv[1] if len(sys.argv) > 1 else "/home/yu/g126tree"
P = os.path.join(TREE, "engine/cuda/model_gpu2.cu")

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()

raw = open(P, "rb").read()
uses_crlf = b"\r\n" in raw
eol = "\r\n" if uses_crlf else "\n"
src = raw.decode("utf-8")
before = md5(P)

# ---- 1. the batched tail, right after g71_moe_tail's closing brace -------
ANCHOR1 = '''    for (int c = 0; c < 2; c++) g->d[c].part = saved[c];
    return rc;
}
'''.replace("\n", eol)

NEWFN = r'''    for (int c = 0; c < 2; c++) g->d[c].part = saved[c];
    return rc;
}

/* G126: the same reduction + residual for ALL n rows at once.
 * One chunked exchange of gb[*].Yb instead of n single-row exchanges, then the
 * per-position residual adds.  Bit identical to n calls of g71_moe_tail():
 * every row is summed as Yb0[row][j] + Yb1[row][j], in the same order. */
static int g71_moe_tail_batch(orn_gpu2_model *g, int il, int n, g71_buf *b,
                              float *const *xr)
{
    const int ne = g->hp.n_embd;
    if (n <= 0) return 0;
    if (g6_reduce_rows(g, il, "moe", b[0].Yb, b[1].Yb, n) != 0) return -9;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 2; c++) {
            g6_card *dc = &g->d[c];
            if (g6_use(g, c) != 0) return -2;
            orn_add(xr[c] + (size_t)i * (size_t)ne,
                    b[c].Yb + (size_t)i * (size_t)ne,
                    xr[c] + (size_t)i * (size_t)ne, ne);   /* residual 2 */
        }
    }
    return 0;
}
'''.replace("\n", eol)

n1 = src.count(ANCHOR1)
print("  g71_moe_tail tail anchor hits = %d" % n1)
if n1 != 1:
    sys.exit("!! expected 1, got %d" % n1)
src = src.replace(ANCHOR1, NEWFN, 1)

# ---- 2. replace the per-position loop at the call site -------------------
OLD2 = '''        /* (c) per position: the SAME reduce and residual add, on that
         * position's row of the batched result (dc->part points at it). */
        for (int32_t i = 0; i < n && rc == 0; i++) {
            for (int c = 0; c < 2; c++)
                g->d[c].x = lx[c] + (size_t)i * (size_t)ne;
            rc = g71_moe_tail(g, il, i, gb);
            if (rc != 0) break;'''.replace("\n", eol)

NEW2 = '''        /* (c) per position: the SAME reduce and residual add, on that
         * position's row of the batched result (dc->part points at it).
         * G126: with ORNITH_PREFILL_BATCH_REDUCE=1 the n per-row exchanges
         * collapse into one chunked exchange over gb[*].Yb.  The per-row
         * align path (pf_align) keeps the original loop on purpose. */
        if (g125_batch_red_on() && n > 1 && !pf_align) {
            if (rc == 0)
                rc = g71_moe_tail_batch(g, il, (int)n, gb, lx);
        } else
        for (int32_t i = 0; i < n && rc == 0; i++) {
            for (int c = 0; c < 2; c++)
                g->d[c].x = lx[c] + (size_t)i * (size_t)ne;
            rc = g71_moe_tail(g, il, i, gb);
            if (rc != 0) break;'''.replace("\n", eol)

n2 = src.count(OLD2)
print("  call-site loop anchor hits = %d" % n2)
if n2 != 1:
    sys.exit("!! expected 1, got %d" % n2)
src = src.replace(OLD2, NEW2, 1)

out = src.encode("utf-8")
open(P, "wb").write(out)
print("  md5 %s -> %s  bytes %d -> %d  crlf %d -> %d"
      % (before[:10], md5(P)[:10], len(raw), len(out),
         raw.count(b"\r\n"), out.count(b"\r\n")))
print("OK")
