#!/usr/bin/env python3
"""Tag-by-tag diff of two activation dumps (G0 format, docs/design/07-gpu-plan.md s1).

Typical use is the G5/G6 gate:

    # CPU oracle (W2-verified), ALL token positions
    bin/ornith-run   <gguf> --ids 760,6511,314,9338,369 --n-predict 2 \
                     --dump-dir /tmp/dump-cpu --dump-all-tokens
    # two-card driver, same prompt, same positions
    bin/ornith-gpu2  <gguf> --ids 760,6511,314,9338,369 --n-predict 2 \
                     --gpu-only --dump-cuda /tmp/dump-gpu
    python3 engine/tests/dump_diff.py /tmp/dump-cpu /tmp/dump-gpu --first-only

Rows are token positions, in evaluation order (row 0 = the first prompt token).
A dump may hold ONE row per tag (the newest token -- the G5 default) or one row
per evaluated token (--dump-all-tokens on the CPU, always on for bin/ornith-gpu2).
The two dumps do not need the same row count: the comparison runs over
min(ref_rows, new_rows) and says so.

Criterion (07-gpu-plan.md s1):
    vec_rel = max|diff| / max(1e-3, max|ref|)  must be < 1e-3 for every tag

WHY ROWS MATTER.  A driver can be right at pos 0 and wrong at pos 1: at the very
first token the delta-net output is identically zero (its state starts at zero),
so the recurrent path is entirely unexercised, and a bug in it only shows up from
the second position on.  "first mangled tag, and which ROW" is therefore the
normal bisect: the earliest (tag, row) that diverges names the sub-layer.

Options
    --first-only     stop at the first failing (tag,row) and print only that
    --tag NAME[,..]  restrict to these tags (e.g. --tag L03_attn,L03_moe)
    --all            print every tag, not just the failures and the landmarks
    --tol=X          vec_rel threshold (default 1e-3)
    --rows=A:B       restrict the row range (default: all common rows)

Exit: 0 = all compared tags pass, 1 = a mismatch (or a shape/manifest problem),
2 = usage.  numpy only.
"""
import json
import os
import sys

import numpy as np

TOL_DEFAULT = 1e-3
LANDMARKS = ("embd", "final_norm", "logits")


def load_manifest(d):
    p = os.path.join(d, "manifest.jsonl")
    if not os.path.isfile(p):
        raise SystemExit("FAIL: no manifest.jsonl in %s" % d)
    recs, order = {}, []
    with open(p, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[r["tag"]] = int(r["shape"][1])
            order.append(r["tag"])
    return recs, order


def read_tag(d, tag, cols):
    """Returns (rows, ndarray[rows, cols]); rows comes from the file size."""
    p = os.path.join(d, tag + ".f32")
    if not os.path.isfile(p):
        raise SystemExit("FAIL: %s missing in %s" % (tag, d))
    sz = os.path.getsize(p)
    if cols <= 0 or sz % (cols * 4) != 0:
        raise SystemExit("FAIL: %s size %d is not a multiple of %d*4" % (tag, sz, cols))
    rows = sz // (cols * 4)
    a = np.fromfile(p, dtype="<f4")
    return rows, a.reshape(rows, cols).astype(np.float64)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    ref_dir, new_dir = argv[1], argv[2]
    tol = TOL_DEFAULT
    show_all = False
    first_only = False
    only = None
    row_rng = None
    i = 3
    while i < len(argv):
        a = argv[i]
        if a == "--all":
            show_all = True
        elif a == "--first-only":
            first_only = True
        elif a == "--tag":
            i += 1
            if i >= len(argv):
                print("--tag needs a value")
                return 2
            only = set(argv[i].split(","))
        elif a.startswith("--tag="):
            only = set(a.split("=", 1)[1].split(","))
        elif a.startswith("--tol="):
            tol = float(a.split("=", 1)[1])
        elif a.startswith("--rows="):
            x, y = a.split("=", 1)[1].split(":")
            row_rng = (int(x), int(y))
        else:
            print("unknown option %s" % a)
            return 2
        i += 1

    ref_cols, ref_order = load_manifest(ref_dir)
    new_cols, _ = load_manifest(new_dir)
    missing = sorted(set(ref_cols) - set(new_cols))
    extra = sorted(set(new_cols) - set(ref_cols))
    if missing or extra:
        print("FAIL: tag sets differ; missing in new = %s, extra = %s"
              % (missing[:6], extra[:6]))
        return 1
    problems = [(t, ref_cols[t], new_cols[t]) for t in ref_order
                if ref_cols[t] != new_cols[t]]
    if problems:
        print("FAIL: column count differs for %s" % (problems[:3],))
        return 1

    tags = [t for t in ref_order if only is None or t in only]
    if not tags:
        print("FAIL: --tag selected nothing (tags are e.g. embd, L00_attn, ...)")
        return 1

    print("comparing %d tag(s)  ref=%s  new=%s  tol=%g"
          % (len(tags), ref_dir, new_dir, tol))

    first_bad = None      # (tag, row, absmax_ref, dmax, rel)
    worst = (0.0, "-", -1)
    n_ok = 0
    rows_compared = set()
    for tag in tags:
        cols = ref_cols[tag]
        try:
            r_ref, a = read_tag(ref_dir, tag, cols)
            r_new, b = read_tag(new_dir, tag, cols)
        except SystemExit as e:
            print(e)
            return 1
        n = min(r_ref, r_new)
        if n == 0:
            print("FAIL: %s has 0 rows" % tag)
            return 1
        if row_rng is not None:
            n = min(n, row_rng[1]) - row_rng[0]
            a = a[row_rng[0]:row_rng[0] + n]
            b = b[row_rng[0]:row_rng[0] + n]
        rows_compared.add(n)
        tag_bad = False
        for r in range(n):
            dmax = float(np.max(np.abs(a[r] - b[r]))) if a.shape[1] else 0.0
            scale = max(1e-3, float(np.max(np.abs(a[r]))) if a.shape[1] else 1e-3)
            rel = dmax / scale
            if rel > worst[0]:
                worst = (rel, tag, r)
            if rel >= tol:
                tag_bad = True
                if first_bad is None:
                    first_bad = (tag, r, scale, dmax, rel)
                if first_only:
                    break
        if first_only and first_bad is not None and first_bad[0] == tag:
            print("  %-14s row %d rel=%.3e  FAIL  (stopping, --first-only)"
                  % (tag, first_bad[1], first_bad[4]))
            break
        if not tag_bad:
            n_ok += 1
        if show_all or tag_bad or tag in LANDMARKS:
            rows_txt = ",".join(
                "%.2e" % (float(np.max(np.abs(a[r] - b[r]))) /
                          max(1e-3, float(np.max(np.abs(a[r]))))) for r in range(n))
            print("  %-14s rows=%d rel/row=[%s]  %s"
                  % (tag, n, rows_txt, "FAIL" if tag_bad else "ok"))

    print("tags within tolerance: %d/%d   worst: %s row %d rel=%.3e"
          % (n_ok, len(tags), worst[1], worst[2], worst[0]))
    if rows_compared and len(rows_compared) > 1:
        print("note: the two dumps disagree on row count (%s); compared the common"
              " prefix" % sorted(rows_compared))
    if first_bad is not None:
        tag, row, scale, dmax, rel = first_bad
        print("RESULT: FAIL -- first mismatching tag = %s, row = %d (rel=%.3e, "
              "max_abs_diff=%.3e)" % (tag, row, rel, dmax))
        print("        -> the earliest (tag,row) that diverges names the sub-layer:")
        print("           row 0 = first prompt token; from row 1 on, the delta-net")
        print("           state and the KV cache are live, so a row-0-only pass proves")
        print("           nothing about the recurrent path.")
        return 1
    print("RESULT: PASS (all %d tags, vec_rel < %g)" % (len(tags), tol))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
