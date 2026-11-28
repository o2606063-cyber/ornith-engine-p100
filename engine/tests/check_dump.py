#!/usr/bin/env python3
"""G0 independent read-back check for the CPU activation dump.

docs/design/07-gpu-plan.md s1. Verifies, with numpy only:
  1. file set == manifest set (one-to-one, no extras, nothing missing)
  2. every file size == rows*cols*4
  3. dtype/shape fields sane, fixed tag names only
  4. residual identity  L%02d_h == L%(02d-1)_h + L%02d_attn + L%02d_moe
     (layer 0 uses embd as h_prev)
Prints the max identity error and the directory size.
"""
import json
import os
import sys

import numpy as np

TAGS_FIXED = ["embd", "final_norm", "logits"]


def main(d):
    man_path = os.path.join(d, "manifest.jsonl")
    if not os.path.isfile(man_path):
        print("FAIL: no manifest.jsonl in %s" % d)
        return 1

    recs = []
    with open(man_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    tags = [r["tag"] for r in recs]
    print("manifest entries: %d" % len(recs))

    # ---- 1. tag naming + no duplicates
    bad = []
    want = set(TAGS_FIXED)
    for il in range(40):
        for suf in ("norm", "attn", "postnorm", "moe", "h"):
            want.add("L%02d_%s" % (il, suf))
    if len(set(tags)) != len(tags):
        bad.append("duplicate tags in manifest")
    missing = sorted(want - set(tags))
    extra = sorted(set(tags) - want)
    if missing:
        bad.append("missing tags: %s" % missing[:6])
    if extra:
        bad.append("unexpected tags: %s" % extra[:6])
    exp_files = 3 + 40 * 5          # embd, final_norm, logits + 5 per layer
    if len(recs) != exp_files:
        bad.append("manifest has %d entries, expected %d" % (len(recs), exp_files))

    # ---- 2. one-to-one with the files on disk
    f32 = sorted(x for x in os.listdir(d) if x.endswith(".f32"))
    tagfile = sorted(t + ".f32" for t in tags)
    if f32 != tagfile:
        bad.append("file/manifest mismatch: on disk %d, manifest %d, first diff %s" % (
            len(f32), len(tagfile),
            sorted(set(f32) ^ set(tagfile))[:4]))
    other = [x for x in os.listdir(d) if x not in ("manifest.jsonl",) and not x.endswith(".f32")]
    if other:
        bad.append("stray files: %s" % other[:4])

    # ---- 3. shapes, sizes, load
    arr = {}
    for r in recs:
        tag, shape = r["tag"], r["shape"]
        rows, cols = int(shape[0]), int(shape[1])
        if r.get("dtype") != "f32":
            bad.append("%s dtype=%r" % (tag, r.get("dtype")))
        p = os.path.join(d, tag + ".f32")
        sz = os.path.getsize(p)
        if sz != rows * cols * 4:
            bad.append("%s size %d != %d*%d*4" % (tag, sz, rows, cols))
            continue
        a = np.fromfile(p, dtype="<f4").reshape(rows, cols)
        if not np.all(np.isfinite(a)):
            bad.append("%s has non-finite values" % tag)
        arr[tag] = a.astype(np.float64)

    if "logits" in arr and arr["logits"].shape != (1, 248320):
        bad.append("logits shape %s != (1, 248320)" % (arr["logits"].shape,))
    if "embd" in arr and arr["embd"].shape[1] != 2048:
        bad.append("embd cols %d != 2048" % arr["embd"].shape[1])

    # ---- 4. residual identity
    stats = []
    worst = (0.0, -1)
    if "embd" in arr:
        for il in range(40):
            h = arr.get("L%02d_h" % il)
            attn = arr.get("L%02d_attn" % il)
            moe = arr.get("L%02d_moe" % il)
            prev = arr["embd"] if il == 0 else arr.get("L%02d_h" % (il - 1))
            if h is None or attn is None or moe is None or prev is None:
                bad.append("L%02d: missing dump for identity check" % il)
                continue
            chk = prev + attn + moe
            err = float(np.max(np.abs(chk - h)))
            scale = max(1e-3, float(np.max(np.abs(h))))
            stats.append((il, err, err / scale))
            if err > worst[0]:
                worst = (err, il)
    if stats:
        print("identity h == h_prev + attn + moe, per layer:")
        for il, err, rel in stats:
            print("  L%02d max_abs_diff=%.3e  rel=%.3e" % (il, err, rel))
        print("identity max_abs_diff over all layers: %.3e (L%02d)" % worst)
        if worst[0] >= 1e-5:
            bad.append("identity error %.3e >= 1e-5 at L%02d" % worst)

    total = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    big = max(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    print("files on disk: %d (.f32 %d + manifest)" % (len(os.listdir(d)), len(f32)))
    print("dir size: %d bytes (%.2f MiB), largest file %d bytes (%s)" % (
        total, total / 1048576.0, big,
        max(os.listdir(d), key=lambda x: os.path.getsize(os.path.join(d, x)))))

    if bad:
        print("RESULT: FAIL")
        for b in bad:
            print("  - " + b)
        return 1
    print("RESULT: PASS (file set, sizes, shapes, manifest, identity)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/dump-c1"))
