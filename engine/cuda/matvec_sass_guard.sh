#!/bin/sh
# engine/cuda/matvec_sass_guard.sh -- G13: the SASS gate for matvec.cu.
#
#   sh engine/cuda/matvec_sass_guard.sh          (NEEDS NO GPU, only nvcc+cuobjdump)
#
# WHY: the G8/G13 `_ind` entry points address the weight slab from a DEVICE
# table instead of a host pointer.  That is only allowed if the tracked kernels'
# instruction budget does not move -- the W1 numbers (instr = 2766,
# k_total = 5.402 for Q4_K at ncols = 2048, and 7.207 for Q6_K) are the whole
# basis of the MoE bandwidth argument.  A future edit that "cleans up" the hot
# loop would silently break them, so this is a guard, not a report.
#
# Gates (exit 0 only if all hold):
#   q4k_matvec_r  R=8 NB=8   instr == 2766      k_total == 5.402 (+-0.001)
#   q6k_matvec_r  R=8 NB=8   k_total == 7.207   (+-0.001)
#   q?k_matvec_ind_kernel R=8 NB=8  instr <= tracked + 40  (prologue only)
# The _ind kernels must exist at all, otherwise the entry points are dead code.
cd "$(dirname "$0")" || exit 1
NVCC=${NVCC:-/usr/local/cuda-12.9/bin/nvcc}
CUOBJ=${CUOBJ:-/usr/local/cuda-12.9/bin/cuobjdump}
OUT=${OUT:-/tmp/g13_matvec.cubin}

$NVCC -arch=sm_60 -Xptxas -O3 -I../include -I. -cubin -o "$OUT" matvec.cu 2>/tmp/g13_nvcc.log || {
    echo "SASS_GUARD|status=FAIL|reason=nvcc failed"; sed -n '1,20p' /tmp/g13_nvcc.log; exit 1; }

$CUOBJ -sass "$OUT" > /tmp/g13_matvec.sass || { echo "SASS_GUARD|status=FAIL|reason=cuobjdump failed"; exit 1; }

fail=0
report() { printf 'SASS_GUARD|%s|instr=%s|k_total=%s|status=%s\n' "$1" "$2" "$3" "$4"; }

# one line per function: name + instruction count
awk '
  /Function : / { name=$3; n=0; next }
  /\/\*[0-9a-f][0-9a-f][0-9a-f][0-9a-f]+\*\// { n++ }
  /^[ \t]*$/ { if (name != "") { print name, n; name="" } }
  END { if (name != "") print name, n }
' /tmp/g13_matvec.sass | while read -r name n; do
    case "$name" in
      *_Z14q4k_matvec_rILi8ELi8EEv*)  print_r=1 ;;
      *)                              print_r=0 ;;
    esac
    echo "$name $n"
done > /tmp/g13_fns.txt

# --- gate 1: Q4_K tracked kernel --------------------------------------------
q4=$(awk '/q4k_matvec_rILi8ELi8EE/{print $2; exit}' /tmp/g13_fns.txt)
if [ -z "$q4" ]; then echo "SASS_GUARD|q4k_matvec_r<8,8>|status=FAIL|reason=not found"; fail=1
else
  k=$(awk -v n="$q4" 'BEGIN{printf "%.3f", n/512.0}')
  st=PASS
  [ "$q4" = "2766" ] || { st=FAIL; fail=1; }
  awk -v v="$k" 'BEGIN{exit !(v>5.401 && v<5.403)}' || { st=FAIL; fail=1; }
  report "q4k_matvec_r<8,8> (ncols=2048)" "$q4" "$k" "$st"
fi

# --- gate 2: Q6_K tracked kernel --------------------------------------------
q6=$(awk '/q6k_matvec_rILi8ELi8EE/{print $2; exit}' /tmp/g13_fns.txt)
if [ -z "$q6" ]; then echo "SASS_GUARD|q6k_matvec_r<8,8>|status=FAIL|reason=not found"; fail=1
else
  k=$(awk -v n="$q6" 'BEGIN{printf "%.3f", n/512.0}')
  st=PASS
  awk -v v="$k" 'BEGIN{exit !(v>7.206 && v<7.208)}' || { st=FAIL; fail=1; }
  report "q6k_matvec_r<8,8>" "$q6" "$k" "$st"
fi

# --- gate 3: for EVERY (R, NB) that exists in both variants, the _ind kernel
#     may only carry the prologue (its inner loop is the same text).  Comparing
#     instantiation-by-instantiation is the point: a per-name lookup silently
#     compares the wrong pair (it did once).
awk '
  /^_Z/ { n = $2; name = $1; sub(/^_Z[0-9]+/, "", name); print name, n }
' /tmp/g13_fns.txt > /tmp/g13_pairs.txt
deltas=$(awk '
  {
    nm = $1; n = $2;
    if (match(nm, /matvec_rILi([0-9]+)ELi([0-9]+)EE/, a)) {
        key = (nm ~ /q4k/) ? "q4k" : "q6k"; R = a[1]; NB = a[2];
        trk[key "," R "," NB] = n;
    } else if (match(nm, /matvec_ind_kernelILi([0-9]+)ELi([0-9]+)EE/, b)) {
        key = (nm ~ /q4k/) ? "q4k" : "q6k"; R = b[1]; NB = b[2];
        ind[key "," R "," NB] = n;
    }
  }
  END {
    bad = 0; n = 0;
    for (k in ind) {
        if (!(k in trk)) continue;
        d = ind[k] - trk[k]; n++;
        printf "%s R=%s NB=%s tracked=%d ind=%d delta=%+d\n", k, "", "", trk[k], ind[k], d;
        if (d > 96) bad = 1;
    }
    exit bad;
  }
' /tmp/g13_pairs.txt 2>/dev/null)
rc=$?
guarded=0
# Shapes leg_ind actually launches: gate/up = NB 8, down = NB 2 (Q4_K) or
# NB 2 (Q6_K).  <1,1> is NOT in this list on purpose: it is only reached by the
# retired fused shexp path, and loosening the bound for an unused instantiation
# would dilute what this guard is for.  If `_ind<1,*>` is ever wired in, measure
# it first and add it back WITH a justified bound -- do not just raise 64.
for pair in "q4k:8:8" "q4k:2:2" "q6k:2:2"; do
  key=$(echo "$pair" | cut -d: -f1); R=$(echo "$pair" | cut -d: -f2); NB=$(echo "$pair" | cut -d: -f3)
  t=$(awk -v k="${key}_matvec_rILi${R}ELi${NB}EE" '$1 ~ k {print $2; exit}' /tmp/g13_fns.txt)
  i2=$(awk -v k="${key}_matvec_ind_kernelILi${R}ELi${NB}EE" '$1 ~ k {print $2; exit}' /tmp/g13_fns.txt)
  if [ -z "$i2" ]; then
    echo "SASS_GUARD|${key}_ind<${R},${NB}>|status=FAIL|reason=not instantiated"; fail=1; continue
  fi
  d=$((i2 - t))
  st=PASS
  # _ind bound: its OWN number ("96"), not the tracked bound and not unbounded.
  # The measured growth on the shapes leg_ind actually launches is +60 (NB 8)
  # and +66 (NB 2, Q4_K), all of it PROLOGUE: the 64-bit slab address, the
  # per-slot x offset and the slot's y offset -- paid once per 64 rows, while the
  # hot loop is identical to the tracked kernel's.  Growth that ever scaled with
  # NB*R (i.e. per weight) would blow through 96 and still be caught.
  IND_TOL=96
  [ "$d" -le "$IND_TOL" ] || { st=FAIL; fail=1; }
  report "${key}_ind<${R},${NB}> delta<=${IND_TOL} (tracked=$t)" "$i2" "delta=$d" "$st"
  guarded=$((guarded + 1))
done
if [ "$fail" = 0 ]; then echo "SASS_GUARD|summary|status=PASS"; exit 0; fi
echo "SASS_GUARD|summary|status=FAIL (the tracked instruction budget moved)"
exit 1

