#!/usr/bin/env python3
"""p5_margin_profile.py -- P5 diagnostic: margin + deviation profile.

Reads the oracle golden and our parity output and prints, per case:
  * oracle top1-top2 margin distribution (min / median / p90 / max, counts under
    0.05 and under a few other bands)
  * per-step max |dlogprob| over the shared top-5 ids, restricted to the steps
    both sides legitimately share (i <= first divergence), reported as median,
    p90 and max, plus the first 8 steps separately so the numbers can be read
    against the contract sec.8.1 noise floor (measured on 8 steps).

Usage: python3 p5_margin_profile.py <oracle.jsonl> <ours.jsonl> [case ...]
Standard library only, ASCII only.
"""
import json
import sys


def load(path):
    out = {}
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["case"]] = r
    return out


def top_map(step):
    return [(int(a), float(b)) for a, b in (step.get("top") or [])]


def q(vals, frac):
    if not vals:
        return None
    s = sorted(vals)
    i = int(round(frac * (len(s) - 1)))
    return s[i]


def profile(case, ora, ours):
    L = len(ora.get("prompt_ids") or [])
    o_gen = ora.get("gen_ids") or []
    u_gen = ours.get("gen_ids") or []
    total = len(o_gen)

    first_div = None
    for i in range(total):
        if i >= len(u_gen) or u_gen[i] != o_gen[i]:
            first_div = i
            break

    o_steps = {int(s["pos"]): s for s in (ora.get("steps") or [])}
    u_steps = {int(s["pos"]): s for s in (ours.get("steps") or [])}

    margins = []
    step_maxdev = []       # (gen_index, max |dlp| on shared ids)
    for i in range(total):
        pos = L + i
        st = o_steps.get(pos)
        if st is None:
            continue
        ot = top_map(st)
        if len(ot) >= 2:
            margins.append(ot[0][1] - ot[1][1])
        if first_div is not None and i > first_div:
            continue
        us = u_steps.get(pos)
        if us is None:
            continue
        umap = dict(top_map(us))
        dev = [abs(umap[t] - v) for t, v in ot if t in umap]
        if dev:
            step_maxdev.append((i, max(dev)))

    print("== %s" % case)
    print("  n_gen oracle=%d ours=%d first_div=%s"
          % (len(o_gen), len(u_gen), "none" if first_div is None else str(first_div)))
    if margins:
        bands = [0.05, 0.1, 0.18, 0.25, 0.5, 1.0]
        print("  margin nats : min=%.4f  p10=%.4f  median=%.4f  p90=%.4f  max=%.4f"
              % (min(margins), q(margins, 0.10), q(margins, 0.5),
                 q(margins, 0.90), max(margins)))
        print("  margin counts: " + "  ".join("<%.2f:%d" % (b, sum(1 for m in margins if m < b))
                                              for b in bands))
    if step_maxdev:
        devs = [d for _, d in step_maxdev]
        head = [d for i, d in step_maxdev if i < 8]
        print("  dev nats (pre-divergence window, %d steps): median=%.4f p90=%.4f max=%.4f"
              % (len(devs), q(devs, 0.5), q(devs, 0.9), max(devs)))
        if head:
            print("  dev nats (first 8 steps only, comparable to sec.8.1 floor): "
                  "max=%.4f  values=%s"
                  % (max(head), " ".join("%.3f" % d for d in head)))
        worst = max(step_maxdev, key=lambda t: t[1])
        print("  worst pre-divergence step: gen index %d (pos %d) max|dlp|=%.4f"
              % (worst[0], L + worst[0], worst[1]))
    return


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    ora = load(argv[1])
    ours = load(argv[2])
    want = argv[3:] or [c for c in ora if c in ours]
    for c in want:
        if c in ora and c in ours:
            profile(c, ora[c], ours[c])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
