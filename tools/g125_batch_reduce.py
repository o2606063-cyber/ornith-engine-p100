#!/usr/bin/env python3
"""G125: batch the per-position cross-card reduce of prefill section (4).

WHY.  G124 measured the per-position `g6_reduce` at 19.3% of prefill wall:
327,680 calls x 20.7 us = 6.78 s of a 35.1 s run.  Every one of them is a full
two-card barrier (rmode==2: two 1-block spin kernels).  The rows are already
contiguous (b[c].out + i*ne), so all n of them can be exchanged in a handful
of round trips instead of n.

WHAT THIS ADDS.
  g6_reduce_rows(g, il, what, base0, base1, nrows)  -- new, self-contained
  It stages through its own lazily-allocated pinned buffer, chunked so the
  staging stays small, and does plain synchronous memcpy.  It is BIT
  IDENTICAL to calling the existing per-row path nrows times: each row is
  summed independently as a[i]+b[i] and written back to both cards.

WHAT IT CHANGES.
  g75_dense_batch section (4) gets ONE batched reduce over all n rows before
  the per-position loop, and the loop's per-row g6_reduce is removed.  Guarded
  by ORNITH_PREFILL_BATCH_REDUCE (default 0 -> the old per-position code runs
  unchanged, so the default binary cannot change behaviour).

ASCII only.  Byte-level edit; line endings preserved exactly.
"""
import hashlib, sys

import os
TREE = sys.argv[1] if len(sys.argv) > 1 else "/home/yu/g125tree"
P = os.path.join(TREE, "engine/cuda/model_gpu2.cu")

def md5(p): return hashlib.md5(open(p,"rb").read()).hexdigest()

raw = open(P, "rb").read()
uses_crlf = b"\r\n" in raw
eol = "\r\n" if uses_crlf else "\n"
src = raw.decode("utf-8")
before = md5(P)

# ---------------------------------------------------------------- 1. helper
NEW_FN = r'''/* ---- G125: batched cross-card reduce ---------------------------------
 * One call reduces `nrows` contiguous rows of `base0`/`base1` (n_embd floats
 * each) instead of one call per row.  The per-row arithmetic is untouched:
 * every row is summed on its own as base0[i]+base1[i], so the result is bit
 * identical to nrows calls of the per-row path.
 * Staging is chunked so the pinned buffer stays small; it is allocated once.
 * Returns 0 on success. */
static int g6_reduce_rows(orn_gpu2_model *g, int il, const char *what,
                          float *base0, float *base1, int nrows)
{
    const int ne = g->hp.n_embd;
    if (nrows <= 0) return 0;
    if (!base0 || !base1) return -1;

    static float *s0 = NULL, *s1 = NULL, *ss = NULL;
    static size_t scap = 0;                    /* floats per staging buffer */
    const int chunk_rows = 2048;               /* cap: 2048*ne*4 B per buffer */
    const int want = (nrows < chunk_rows ? nrows : chunk_rows) * ne;
    if ((size_t)want > scap) {
        if (s0) cudaFreeHost(s0);
        if (s1) cudaFreeHost(s1);
        if (ss) cudaFreeHost(ss);
        if (cudaMallocHost((void **)&s0, sizeof(float) * (size_t)want) != cudaSuccess ||
            cudaMallocHost((void **)&s1, sizeof(float) * (size_t)want) != cudaSuccess ||
            cudaMallocHost((void **)&ss, sizeof(float) * (size_t)want) != cudaSuccess) {
            g6_err(g, -9, "L%02d %s reduce_rows: host alloc %d floats failed",
                   il, what, want);
            s0 = s1 = ss = NULL; scap = 0;
            return -1;
        }
        scap = (size_t)want;
    }

    g6_card *a = &g->d[0], *b = &g->d[1];
    for (int r0 = 0; r0 < nrows; r0 += chunk_rows) {
        const int rr = (nrows - r0 < chunk_rows) ? (nrows - r0) : chunk_rows;
        const size_t nf = (size_t)rr * (size_t)ne;
        float *p0 = base0 + (size_t)r0 * (size_t)ne;
        float *p1 = base1 + (size_t)r0 * (size_t)ne;

        if (cudaSetDevice(a->id) != cudaSuccess) { g6_err(g, -9, "setdev0"); return -1; }
        cudaError_t e = cudaMemcpy(s0, p0, sizeof(float) * nf, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { g6_err(g, -9, "L%02d %s rows D2H c0: %s", il, what,
                                      cudaGetErrorString(e)); return -1; }
        if (cudaSetDevice(b->id) != cudaSuccess) { g6_err(g, -9, "setdev1"); return -1; }
        e = cudaMemcpy(s1, p1, sizeof(float) * nf, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { g6_err(g, -9, "L%02d %s rows D2H c1: %s", il, what,
                                      cudaGetErrorString(e)); return -1; }

        for (size_t i = 0; i < nf; i++) ss[i] = s0[i] + s1[i];

        if (cudaSetDevice(a->id) != cudaSuccess) { g6_err(g, -9, "setdev0"); return -1; }
        e = cudaMemcpy(p0, ss, sizeof(float) * nf, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { g6_err(g, -9, "L%02d %s rows H2D c0: %s", il, what,
                                      cudaGetErrorString(e)); return -1; }
        if (cudaSetDevice(b->id) != cudaSuccess) { g6_err(g, -9, "setdev1"); return -1; }
        e = cudaMemcpy(p1, ss, sizeof(float) * nf, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { g6_err(g, -9, "L%02d %s rows H2D c1: %s", il, what,
                                      cudaGetErrorString(e)); return -1; }

        g->tm.n_reduce++;
        g->tm.reduce_kib += 4.0 * (double)nf * sizeof(float) / 1024.0;
    }

    const double t0 = g6_now();
    g->tm.sync_ms += (g6_now() - t0) * 1e3;
    return 0;
}

'''
anchor = "static int g6_reduce(orn_gpu2_model *g, int il, const char *what, int use_part)\n{"
anchor = anchor.replace("\n", eol)
n = src.count(anchor)
print("  g6_reduce definition hits = %d" % n)
if n != 1:
    sys.exit("!! expected 1, got %d" % n)
src = src.replace(anchor, NEW_FN.replace("\n", eol) + anchor, 1)

# ------------------------------------------------- 2. section (4) batched path
OLD = '''    /* ---------- (4) reduce, residual 1, post_attention_norm, per position - */
    for (int32_t i = 0; i < n && rc == 0; i++) {
        for (int c = 0; c < 2; c++) {
            g->d[c].x   = xr[c] + (size_t)i * (size_t)ne;
            g->d[c].pn  = pnr[c] + (size_t)i * (size_t)ne;
            g->d[c].att = b[c].out + (size_t)i * (size_t)ne;
        }
        if (g6_reduce(g, il, "dense", 0) != 0) { rc = -9; break; }'''.replace("\n", eol)

NEW = '''    /* ---------- (4) reduce, residual 1, post_attention_norm, per position - */
    /* G125: when ORNITH_PREFILL_BATCH_REDUCE=1 the n per-row cross-card
     * barriers of this section collapse into a handful of chunked exchanges.
     * The rows are contiguous in b[c].out, so the batched sum is bit identical
     * to running the per-row path n times. */
    const int batch_red = g125_batch_red_on();
    if (batch_red && rc == 0 && n > 1) {
        if (g6_reduce_rows(g, il, "dense", b[0].out, b[1].out, (int)n) != 0) {
            rc = -9;
        }
    }
    for (int32_t i = 0; i < n && rc == 0; i++) {
        for (int c = 0; c < 2; c++) {
            g->d[c].x   = xr[c] + (size_t)i * (size_t)ne;
            g->d[c].pn  = pnr[c] + (size_t)i * (size_t)ne;
            g->d[c].att = b[c].out + (size_t)i * (size_t)ne;
        }
        if (!(batch_red && n > 1)) {
            if (g6_reduce(g, il, "dense", 0) != 0) { rc = -9; break; }
        }'''.replace("\n", eol)

n2 = src.count(OLD)
print("  section(4) block hits = %d" % n2)
if n2 != 1:
    sys.exit("!! expected 1, got %d" % n2)
src = src.replace(OLD, NEW, 1)

# --------------------------------------------------------- 3. the switch
SW = r'''/* G125 switch: read once, default 0 (the per-position path is unchanged). */
static int g125_batch_red_on(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
    const char *e = getenv("ORNITH_PREFILL_BATCH_REDUCE");
    cached = (e && e[0] == '1') ? 1 : 0;
    fprintf(stderr, "PREFILL_BATCH_REDUCE|on=%d\n", cached);
    fflush(stderr);
    return cached;
}

'''
src = src.replace(anchor, SW.replace("\n", eol) + anchor, 1)

out = src.encode("utf-8")
# NO blanket newline conversion: the string already carries the right EOL.
open(P, "wb").write(out)
exp_crlf = raw.count(b"\r\n") + (src.count(eol) - raw.decode("utf-8").count(eol)) if uses_crlf else 0
print("  md5 %s -> %s  bytes %d -> %d  crlf %d -> %d"
      % (before[:10], md5(P)[:10], len(raw), len(out),
         raw.count(b"\r\n"), out.count(b"\r\n")))
print("OK")
