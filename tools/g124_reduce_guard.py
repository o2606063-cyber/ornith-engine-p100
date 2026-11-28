#!/usr/bin/env python3
"""G124: verify the per-position reduce hypothesis.

Early return at the TOP of g6_reduce (exact signature match) so the 327,680
cross-card reductions of one prefll run can be priced in a single measurement.

  ORNITH_SK_REDUCE_CALL=1   g6_reduce returns at once

Default off; output WRONG while on.  ASCII only.

Line endings: this file is edited BYTE-wise.  If the source already uses CRLF
the injected text uses CRLF too, and nothing else is touched.  A blanket
"\\n -> \\r\\n" pass would turn every existing \\r\\n into \\r\\r\\n and
desynchronise the whole file (that mistake once cost 111 compile errors).
"""
import hashlib, sys

P = "/home/yu/g124tree/engine/cuda/model_gpu2.cu"
SIG_LF = ("static int g6_reduce(orn_gpu2_model *g, int il, "
          "const char *what, int use_part)\n{\n")

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

before = md5(P)
raw = open(P, "rb").read()
uses_crlf = b"\r\n" in raw
eol = "\r\n" if uses_crlf else "\n"

# Decode WITHOUT newline translation so the bytes round-trip exactly.
src = raw.decode("utf-8")
sig = SIG_LF.replace("\n", eol)

n = src.count(sig)
print("  signature hits = %d  (crlf=%s)" % (n, uses_crlf))
if n != 1:
    sys.exit("!! expected exactly one definition, got %d" % n)

inject = ('    if (getenv("ORNITH_SK_REDUCE_CALL") && '
          'atoi(getenv("ORNITH_SK_REDUCE_CALL")) == 1) return 0;  '
          '/* G124: MEASURE ONLY */' + eol)
src2 = src.replace(sig, sig + inject, 1)

out = src2.encode("utf-8")
open(P, "wb").write(out)

after = md5(P)
print("  g6_reduce guarded  md5 %s -> %s  bytes %d -> %d  crlf %d -> %d"
      % (before[:10], after[:10], len(raw), len(out),
         raw.count(b"\r\n"), out.count(b"\r\n")))
assert out.count(b"\r\n") == raw.count(b"\r\n") + (1 if uses_crlf else 0), "line endings changed unexpectedly"
print("OK")
