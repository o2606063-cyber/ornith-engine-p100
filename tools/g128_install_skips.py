#!/usr/bin/env python3
"""G128: install the three measurement skips on ANY tree, by function-entry
early return (indentation-agnostic, zero scope surgery).

  ORNITH_SK_ATTN_CORE=1   orn_attn_core  returns at once
  ORNITH_SK_DN_CORE=1     orn_dn_core    returns at once
  ORNITH_SK_GEMM=1        orn_launch / orn_launch_rows return at once

Default off; output WRONG while on; measurement only.
Usage: g128_install_skips.py <tree-root>
"""
import hashlib, os, re, sys

TREE = sys.argv[1]
T = os.path.join(TREE, "engine/cuda")

TARGETS = [
    ("attn.cu",      "orn_attn_core",    "ORNITH_SK_ATTN_CORE", "return 0;"),
    ("deltanet.cu",  "orn_dn_core",      "ORNITH_SK_DN_CORE",   "return;"),
    ("gemm_q4k.cu",  "orn_launch",       "ORNITH_SK_GEMM",      "return 0;"),
    ("gemm_q4k.cu",  "orn_launch_rows",  "ORNITH_SK_GEMM",      "return 0;"),
]

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()

for fname, fn, env, ret in TARGETS:
    P = os.path.join(T, fname)
    raw = open(P, "rb").read()
    crlf = b"\r\n" in raw
    eol = "\r\n" if crlf else "\n"
    src = raw.decode("utf-8")
    before = md5(P)

    pat = re.compile(r"^[A-Za-z_][^\n]*\b" + re.escape(fn) + r"\s*\(", re.M)
    chosen = None
    for m in pat.finditer(src):
        brace = src.find("{", m.start())
        semi = src.find(";", m.start())
        if brace > 0 and (semi < 0 or brace < semi):
            # must be a definition: ensure the line is not a call statement
            line_start = src.rfind("\n", 0, m.start()) + 1
            prefix = src[line_start:m.start()]
            if prefix.strip() == "" or prefix.strip().endswith("static") or \
               "static" in prefix or prefix.strip().split()[0] in ("int", "void", "extern"):
                chosen = brace
                break
    if chosen is None:
        sys.exit("!! %s: no definition of %s in %s" % (fname, fn, P))

    inject = ('\n    if (getenv("%s") && atoi(getenv("%s")) == 1) %s  /* G128: MEASURE */'
              % (env, env, ret)).replace("\n", eol)
    src = src[:chosen + 1] + inject + src[chosen + 1:]
    out = src.encode("utf-8")
    open(P, "wb").write(out)
    print("  %-18s %-12s md5 %s -> %s  crlf %d -> %d"
          % (fn, fname, before[:10], md5(P)[:10], raw.count(b"\r\n"), out.count(b"\r\n")))
print("OK")
