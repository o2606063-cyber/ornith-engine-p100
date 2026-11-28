#!/usr/bin/env python3
"""G120: add env-gated skip switches to orn_dn_core (deltanet.cu) and the
attention core, so each segment's wall share can be measured.

ASCII only. Byte-level edit on LF file, md5 before/after printed.

Switches (all default 0; a nonzero value SKIPS that segment's device work):
  ORNITH_SK_DN_CONV=1   A7/A8/A9 causal conv1d + SiLU
  ORNITH_SK_DN_QKN=1    A10/A11 q/k normalisation
  ORNITH_SK_DN_STATE=1  A12/A13 THE SERIAL SCAN   <-- the one we care about
  ORNITH_SK_DN_NGATE=1  A14 norm_gated
  ORNITH_SK_DN_PROJ=1   A15 out projection
"""
import hashlib, os, sys

P = "/home/yu/g121tree/engine/cuda/deltanet.cu"

HELPER = '''
/* ---- G120 skip switches: for MEASURING the wall share of each segment ---
 * DEFAULT 0 (off).  A nonzero value omits that segment's device work, so the
 * output is WRONG -- these exist only to be turned on one at a time while
 * reading wall_ms.  Never leave any of them set. */
static int g120_sk(const char *name)
{
    const char *e = getenv(name);
    return (e && e[0] == '1') ? 1 : 0;
}
'''

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

before = md5(P)
src = open(P, "rb").read().decode("utf-8")
orig = src

# 1) insert the helper right before the orn_dn_core definition
# Insert the helper at FILE SCOPE, right after the last #include, so every
# function below can see it regardless of where the definition sits.
lines = src.split("\n")
last_inc = max(i for i, l in enumerate(lines) if l.lstrip().startswith("#include"))
lines.insert(last_inc + 1, HELPER)
src = "\n".join(lines)
print("  helper inserted after line %d (last #include)" % (last_inc + 1))

# 2) guard each of the five segments
segs = [
    ("AP_DN_CONV",  "ORNITH_SK_DN_CONV"),
    ("AP_DN_QKN",   "ORNITH_SK_DN_QKN"),
    ("AP_DN_STATE", "ORNITH_SK_DN_STATE"),
    ("AP_DN_NGATE", "ORNITH_SK_DN_NGATE"),
]
# Both orn_dn_core and orn_dn_core_post contain these segments; guard every
# occurrence so either entry point can be measured.
for tag, env in segs:
    old = "    orn_ap_begin(%s);\n" % tag
    new = '    if (!g120_sk("%s")) {\n    orn_ap_begin(%s);\n' % (env, tag)
    n = src.count(old)
    assert n in (1, 2), "segment %s count=%d unexpected" % (tag, n)
    src = src.replace(old, new)
    old_end = "    orn_ap_end(%s);\n" % tag
    new_end = "    orn_ap_end(%s);\n    }\n" % tag
    m = src.count(old_end)
    assert m == n, "end %s count=%d != begin %d" % (tag, m, n)
    src = src.replace(old_end, new_end)
    print("  guarded %-12s x%d" % (tag, n))

# 3) A15 out projection lives in the caller (orn_dn_core_post / proj_out);
#    guard orn_dn_proj_out's body instead.
anchor2 = 'extern "C" void orn_dn_proj_out(const float *oo, float *y,'
assert src.count(anchor2) == 1, "anchor for orn_dn_proj_out not unique"
src = src.replace(anchor2,
                  'extern "C" void orn_dn_proj_out(const float *oo, float *y,', 1)

open(P, "wb").write(src.encode("utf-8"))
after = md5(P)
print("md5 before=%s after=%s  bytes %d -> %d" %
      (before[:12], after[:12], len(orig.encode()), len(src.encode())))
print("switches added: DN_CONV / DN_QKN / DN_STATE / DN_NGATE")
print("NOTE: ORNITH_SK_DN_PROJ not implemented here (out projection is in the caller)")
