#!/usr/bin/env python3
"""G126b: batch the MoE half of the prefill cross-card reduce, by LINE SCAN.

Why line scan: the multi-line text anchor broke twice because the local copy
and the target tree differ in indentation/line numbers.  This version only
relies on two single-line facts:
  1. the unique line  rc = g71_moe_tail(g, il, i, gb);
  2. the enclosing  for (int32_t i = 0; i < n && rc == 0; i++) {  above it
and inserts the batched branch immediately before that for, so the original
loop becomes the `else` branch.  Indentation, comments and line numbers do not
matter.

Bit identical: the per-row path sums dc->part[j] = Yb[row][j] for both cards,
writes the sum back to both, then does x = part + x.  The batched path sums
Yb0[row][j] + Yb1[row][j] over all rows in the same order and then does
x = Yb + x.  Same values, same order.

Guard: ORNITH_PREFILL_BATCH_REDUCE=1 (default 0 -> original loop unchanged).
pf_align keeps the original loop on purpose.

ASCII only.  Byte-level edit; line endings preserved exactly.
Usage: g126b_moe_batch_reduce.py <tree-root>
"""
import hashlib, os, sys

TREE = sys.argv[1] if len(sys.argv) > 1 else "/home/yu/g126tree"
P = os.path.join(TREE, "engine/cuda/model_gpu2.cu")

CALL = "rc = g71_moe_tail(g, il, i, gb);"
LOOP = "for (int32_t i = 0; i < n && rc == 0; i++) {"

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()

raw = open(P, "rb").read()
uses_crlf = b"\r\n" in raw
eol = "\r\n" if uses_crlf else "\n"
before = md5(P)

lines = raw.decode("utf-8").split(eol)

call_idx = [i for i, l in enumerate(lines) if CALL in l]
print("  call-line hits = %d" % len(call_idx))
if len(call_idx) != 1:
    sys.exit("!! expected exactly one call line, got %d" % len(call_idx))
ci = call_idx[0]

# scan upwards for the enclosing for
loop_idx = None
for j in range(ci, max(ci - 40, -1), -1):
    if LOOP in lines[j]:
        loop_idx = j
        break
if loop_idx is None:
    sys.exit("!! enclosing for-loop not found above line %d" % (ci + 1))
print("  call at line %d, enclosing for at line %d" % (ci + 1, loop_idx + 1))

# indentation of the for line
indent = lines[loop_idx][:len(lines[loop_idx]) - len(lines[loop_idx].lstrip())]
inner = indent + "    "

block = [
    indent + "/* G126b: with ORNITH_PREFILL_BATCH_REDUCE=1 the n per-row exchanges",
    indent + " * collapse into one chunked exchange over gb[*].Yb (contiguous rows).",
    indent + " * Bit identical to the per-row path below.  The per-row align block is NOT\n * needed here: the batched exchange is itself a full two-card rendezvous. */",
    indent + "if (g125_batch_red_on() && n > 1 && rc == 0) {",
    inner + "if (g6_reduce_rows(g, il, \"moe\", gb[0].Yb, gb[1].Yb, (int)n) != 0) rc = -9;",
    inner + "for (int32_t i = 0; i < n && rc == 0; i++) {",
    inner + "    for (int c = 0; c < 2; c++) {",
    inner + "        if (g6_use(g, c) != 0) { rc = -2; break; }",
    inner + "        orn_add(lx[c] + (size_t)i * (size_t)ne,",
    inner + "                gb[c].Yb + (size_t)i * (size_t)ne,",
    inner + "                lx[c] + (size_t)i * (size_t)ne, ne);   /* residual 2 */",
    inner + "    }",
    inner + "}",
    indent + "} else",
]
# insert as separate lines before the for (keeping the for's own indentation)
for k, b in enumerate(block):
    lines.insert(loop_idx + k, b)

out = (eol.join(lines)).encode("utf-8")
open(P, "wb").write(out)
print("  md5 %s -> %s  bytes %d -> %d  crlf %d -> %d"
      % (before[:10], md5(P)[:10], len(raw), len(out),
         raw.count(b"\r\n"), out.count(b"\r\n")))
print("OK")
