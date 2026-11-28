#!/usr/bin/env python3
"""G122: env guards around the per-position CORE calls in g75_dense_batch,
so the wall share of the attention core and the delta-net core can be
measured.  Guards wrap ONE call each -- no brace/scope surgery.

  ORNITH_SK_ATTN_CORE=1   skip orn_attn_core      (full-attn layers, 10 of 40)
  ORNITH_SK_DN_CORE=1     skip orn_dn_core        (delta-net layers, 30 of 40)

Both default 0 (off).  Skipping makes the output WRONG; they exist only to
be turned on one at a time while reading wall_ms.

ASCII only.  Prints md5 before/after.
"""
import hashlib, sys

P = "/home/yu/g122tree/engine/cuda/model_gpu2.cu"

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

before = md5(P)
raw = open(P, "rb").read()
crlf = raw.count(b"\r\n")
src = raw.decode("utf-8")

HELPER = r'''
/* ---- G122 core-skip guards (MEASUREMENT ONLY, default off) --------------
 * Wrapping the per-position core call lets us read the wall share of the
 * attention core and the delta-net core without touching either kernel.
 * Turn one on, read wall_ms, turn it off again.  Output is WRONG while on. */
static int g122_sk(const char *name)
{
    const char *e = getenv(name);
    return (e && e[0] == '1') ? 1 : 0;
}
'''

# 1) helper at file scope, after the last #include
lines = src.split("\n")
last_inc = max(i for i, l in enumerate(lines) if l.lstrip().startswith("#include"))
lines.insert(last_inc + 1, HELPER)
src = "\n".join(lines)
print("  helper inserted after line %d" % (last_inc + 1))

# 2) wrap orn_attn_core
a_old = """                const int arc = orn_attn_core(dc->kv, il, (int)(pos0 + i), ws[c],
                                              g->n_head_c, g->n_kv_c, g->hd,
                                              g->hp.rope_dim);
                if (arc != 0) {
                    g6_err(g, -4, "batched attn core L%02d pos %d rc=%d",
                           il, (int)(pos0 + i), arc);
                    rc = -4;
                    break;
                }"""
a_new = """                if (!g122_sk("ORNITH_SK_ATTN_CORE")) {
                const int arc = orn_attn_core(dc->kv, il, (int)(pos0 + i), ws[c],
                                              g->n_head_c, g->n_kv_c, g->hd,
                                              g->hp.rope_dim);
                if (arc != 0) {
                    g6_err(g, -4, "batched attn core L%02d pos %d rc=%d",
                           il, (int)(pos0 + i), arc);
                    rc = -4;
                    break;
                }
                }"""
assert src.count(a_old) == 1, "attn core block not unique (count=%d)" % src.count(a_old)
src = src.replace(a_old, a_new, 1)
print("  guarded orn_attn_core")

# 3) wrap orn_dn_core
d_old = """                orn_dn_core(&dw[c], &dcc[c], &dc->dn_cfg,
                            b[c].sc + (size_t)i * (size_t)b[c].S);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    g6_err(g, -5, "batched dn core L%02d pos %d: %s", il,
                           (int)(pos0 + i), cudaGetErrorString(e));
                    rc = -5;
                    break;
                }"""
d_new = """                if (!g122_sk("ORNITH_SK_DN_CORE")) {
                orn_dn_core(&dw[c], &dcc[c], &dc->dn_cfg,
                            b[c].sc + (size_t)i * (size_t)b[c].S);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    g6_err(g, -5, "batched dn core L%02d pos %d: %s", il,
                           (int)(pos0 + i), cudaGetErrorString(e));
                    rc = -5;
                    break;
                }
                }"""
assert src.count(d_old) == 1, "dn core block not unique (count=%d)" % src.count(d_old)
src = src.replace(d_old, d_new, 1)
print("  guarded orn_dn_core")

out = src.encode("utf-8")
if crlf:
    out = out.replace(b"\n", b"\r\n")
open(P, "wb").write(out)
print("md5 before=%s after=%s  bytes %d -> %d  (crlf_pairs=%d preserved=%s)" %
      (before[:12], md5(P)[:12], len(raw), len(out), crlf, (out.count(b"\r\n") == crlf)))
