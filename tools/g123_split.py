#!/usr/bin/env python3
"""G123: split the 23.4 s of dense_ms into GEMM / reduce / rest.

Installs an early return at the top of three functions (indentation-agnostic,
one statement each, zero scope surgery):

  gemm_q4k.cu : orn_launch        <- ALL batched GEMM (attn+dn projections)
  gemm_q4k.cu : orn_launch_rows   <- MoE expert GEMMs
  model_gpu2.cu : g6_reduce       <- the cross-card reduction

Env:
  ORNITH_SK_GEMM=1        skips both GEMM entry points
  ORNITH_SK_REDUCE_CALL=1 skips g6_reduce

Default off.  Output is WRONG while on.  ASCII only.
"""
import hashlib, re, sys

def md5(p): return hashlib.md5(open(p,"rb").read()).hexdigest()

def inject(path, fn, env, ret, tag):
    before = md5(path)
    raw = open(path,"rb").read(); crlf = raw.count(b"\r\n")
    src = raw.decode("utf-8")
    # anchor: a non-indented line that mentions fn followed by "("
    pat = re.compile(r"^[A-Za-z_][^\n]*\b" + re.escape(fn) + r"\s*\(", re.M)
    hits = list(pat.finditer(src))
    if not hits:
        print("!! %s: %s not found" % (path, fn)); sys.exit(1)
    # prefer one that is a definition (not a call): the line must contain "(" and
    # the matching '{' must appear before any ';'
    chosen = None
    for m in hits:
        brace = src.find("{", m.start()); semi = src.find(";", m.start())
        if brace > 0 and (semi < 0 or brace < semi):
            chosen = (m, brace); break
    if not chosen:
        print("!! %s: no definition with '{' for %s" % (path, fn)); sys.exit(1)
    m, brace = chosen
    line_no = src[:m.start()].count("\n") + 1
    inject_txt = ('\n    if (getenv("%s") && atoi(getenv("%s")) == 1) %s  /* G123: %s */'
                  % (env, env, ret, tag))
    src = src[:brace+1] + inject_txt + src[brace+1:]
    out = src.encode("utf-8")
    if crlf: out = out.replace(b"\n", b"\r\n")
    open(path,"wb").write(out)
    print("  %-18s %-14s line %-5d md5 %s -> %s  crlf %d->%d"
          % (fn, path.split("/")[-1], line_no, before[:10], md5(path)[:10],
             crlf, out.count(b"\r\n")))

T = "/home/yu/g123tree/engine/cuda/"
inject(T+"gemm_q4k.cu",   "orn_launch",      "ORNITH_SK_GEMM",       "return 0;", "skip GEMM")
inject(T+"gemm_q4k.cu",   "orn_launch_rows", "ORNITH_SK_GEMM",       "return 0;", "skip GEMM rows")
inject(T+"model_gpu2.cu", "g6_reduce",       "ORNITH_SK_REDUCE_CALL","return 0;", "skip reduce")
print("OK")
