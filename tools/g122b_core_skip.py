#!/usr/bin/env python3
"""G122b: measure the wall share of the two per-position CORES by making the
callee return immediately.  Installs an early return at the TOP of
orn_attn_core() and orn_dn_core() -- one statement each, indentation-agnostic,
zero scope surgery.

  ORNITH_SK_ATTN_CORE=1   orn_attn_core returns at once (10 full-attn layers)
  ORNITH_SK_DN_CORE=1     orn_dn_core   returns at once (30 delta-net layers)

Default off.  Output is WRONG while on; these exist only for wall_ms readings.
ASCII only.
"""
import hashlib, re, sys

TARGETS = [
    ("/home/yu/g122tree/engine/cuda/attn.cu",      "orn_attn_core", "ORNITH_SK_ATTN_CORE", "return 0;"),
    ("/home/yu/g122tree/engine/cuda/deltanet.cu",  "orn_dn_core",   "ORNITH_SK_DN_CORE",   "return;"),
]

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

for path, fn, env, ret in TARGETS:
    before = md5(path)
    raw = open(path, "rb").read()
    crlf = raw.count(b"\r\n")
    src = raw.decode("utf-8")

    # locate the function definition: first occurrence of "fn(" at a line start
    # (definitions in these files are not indented) then its opening brace.
    pat = re.compile(r"^[A-Za-z_][^\n]*\b" + re.escape(fn) + r"\s*\(", re.M)
    m = pat.search(src)
    if not m:
        print("!! %s: definition of %s not found" % (path, fn)); sys.exit(1)
    brace = src.find("{", m.start())
    if brace < 0:
        print("!! %s: no '{' after %s" % (path, fn)); sys.exit(1)

    inject = ('\n    if (getenv("%s") && atoi(getenv("%s")) == 1) %s  /* G122b: MEASURE ONLY */'
              % (env, env, ret))
    src2 = src[:brace + 1] + inject + src[brace + 1:]

    out = src2.encode("utf-8")
    if crlf:
        out = out.replace(b"\n", b"\r\n")
    open(path, "wb").write(out)
    print("  %-22s %s  md5 %s -> %s  (crlf %d -> %d)"
          % (fn, path.split("/")[-1], before[:10], md5(path)[:10],
             crlf, out.count(b"\r\n")))
print("OK")
