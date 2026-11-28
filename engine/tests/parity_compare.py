#!/usr/bin/env python3
"""parity_compare.py -- compare our engine's parity JSONL against a llama.cpp
golden file, per docs/design/06-parity-contract.md.

Levels:
  L1  first prediction position (pos == len(prompt_ids)) top-5 token id SET equal
      -> diagnostic only, reported, does not decide the gate
  L2  same id logprob deviation on the pre-divergence window
      -> DIAGNOSTIC ONLY since contract sec.8.2: llama.cpp disagrees with itself
         across prefill paths by 0.24 .. 2.07 nats, so a <1e-3 tolerance is not
         decidable and must not be used as a gate. The numbers are reported and
         compared against the measured noise floor.
  L3  gen_ids equal token by token over 512 tokens, qualified by the tie margin
      -> THIS IS THE GATE (contract sec.8.3)

Tie margin (contract sec.8.3)
-----------------------------
At a position where the oracle's top1 - top2 log-prob margin is under 0.05 the
distribution is flat enough that a sub-0.05-nat perturbation flips the argmax,
so "token equal / not equal" says nothing about the implementation there.
  tie_positions = number of prediction positions with margin < TIE_MARGIN
  tie_ratio     = tie_positions / total

Verdict rules:
  matched == total and tie_ratio <= 2%          -> PASS
  every divergence sits on a tie position and
  the divergence count is <= 2% of total        -> PASS(tie-flip)  (always labelled,
                                                   never silent)
  anything else                                 -> FAIL

Pre-divergence window (the only window where L2 means anything)
---------------------------------------------------------------
Once token d differs, every later position is fed a different context, so its
logits describe a different sentence and a numeric comparison is a false signal.
At step pos = len(prompt_ids) + i the model predicts gen_ids[i]. Inputs at that
step are gen_ids[0..i-1], which are identical on both sides as long as i <= d.
  -> comparable steps are those with i <= d (d included: it is the step that
     *explains* the divergence and is the most useful number we have).
  -> every step after that is reported as "n/a (after first divergence)".
If there is no divergence, all recorded steps are comparable.

Metrics reported for L2:
  pre_dev_nats  max |ours - oracle| in nats (absolute log-softmax difference)
  pre_dev_rel   max |ours - oracle| / max(|oracle|, 1)   (the retired L2 form)

Usage:
  python3 tests/parity_compare.py <oracle.jsonl> <ours.jsonl> [--limit N]
                                  [--case C] [-v] [--summary]

  --summary  print one machine readable line per case:
             SUMMARY|<case>|matched=<k>/<n>|tie_positions=<t>|tie_ratio=<t/n>
                     |first_div=<n|none>|pre_dev_nats=<x>
             plus VERDICT|<case>|<PASS|PASS(tie-flip)|FAIL> and
             MARGIN|<case>|min=..|median=..|lt0.05=..|n=..

Exit code: 0 if every selected case ends PASS or PASS(tie-flip), else 1.
Standard library only, ASCII only.
"""
import json
import sys

L2_TOL = 1e-3          # retired (contract sec.8.2); kept for the report only
GATE_TOKENS = 512
TIE_MARGIN = 0.05      # contract sec.8.3: margin below this = no discriminating power
TIE_MAX_RATIO = 0.02   # contract sec.8.3: at most 2% of positions


def load_jsonl(path):
    recs = {}
    order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError as e:
                raise SystemExit("%s:%d: not valid JSON: %s" % (path, lineno, e))
            if "case" not in r:
                r["case"] = "line%d" % lineno
            recs[r["case"]] = r
            order.append(r["case"])
    return recs, order


def top_map(step):
    """step['top'] -> [(id, lp), ...] in file order, deduped."""
    out = []
    for item in step.get("top") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((int(item[0]), float(item[1])))
    return out


def first_step(rec):
    """The step whose pos == len(prompt_ids); falls back to steps[0]."""
    steps = rec.get("steps") or []
    if not steps:
        return None
    want = len(rec.get("prompt_ids") or [])
    for s in steps:
        if int(s.get("pos", -1)) == want:
            return s
    return steps[0]


def step_at(rec, pos):
    for s in rec.get("steps") or []:
        if int(s.get("pos", -1)) == pos:
            return s
    return None


def fmt_top(pairs):
    return "  ".join("%d:%.6f" % (i, lp) for i, lp in pairs)


def gen_check(ora, ours, n_cmp):
    """-> (matched, first_div_or_None)"""
    o_gen = [int(x) for x in (ora.get("gen_ids") or [])]
    u_gen = [int(x) for x in (ours.get("gen_ids") or [])]
    matched = 0
    for i in range(n_cmp):
        if i < len(u_gen) and u_gen[i] == o_gen[i]:
            matched += 1
        else:
            return matched, i
    return matched, None


def diverged_indices(ora, ours, n_cmp):
    """All gen indices in [0, n_cmp) where the two sides differ."""
    o_gen = [int(x) for x in (ora.get("gen_ids") or [])]
    u_gen = [int(x) for x in (ours.get("gen_ids") or [])]
    out = []
    for i in range(n_cmp):
        if i >= len(o_gen) or i >= len(u_gen) or u_gen[i] != o_gen[i]:
            out.append(i)
    return out


def step_margin(step):
    """top1 - top2 log-prob margin at one oracle step; None if unavailable."""
    pairs = top_map(step) if step is not None else []
    if len(pairs) < 2:
        return None
    return pairs[0][1] - pairs[1][1]


def oracle_margins(ora, n_cmp):
    """[(gen_index, margin_or_None)] for the first n_cmp prediction positions."""
    L = len(ora.get("prompt_ids") or [])
    out = []
    for i in range(n_cmp):
        out.append((i, step_margin(step_at(ora, L + i))))
    return out


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def compare_case(case, ora, ours, limit, verbose):
    fails = []
    print("== case %s" % case)
    o_prompt = ora.get("prompt_ids") or []
    u_prompt = ours.get("prompt_ids") or []
    print("  prompt_ids oracle=%s ours=%s%s"
          % (o_prompt, u_prompt, "" if o_prompt == u_prompt else "   <-- DIFFERS"))
    if o_prompt != u_prompt:
        fails.append("prompt_ids differ")
    L = len(o_prompt)

    # ---- L1: first prediction position top-5 id set (diagnostic, not the gate)
    os1, us1 = first_step(ora), first_step(ours)
    if os1 is None or us1 is None:
        print("  L1: MISSING steps (oracle=%s ours=%s)" % (os1 is not None, us1 is not None))
        fails.append("L1 missing steps")
        os1 = os1 or {"pos": -1, "top": []}
        us1 = us1 or {"pos": -1, "top": []}
    ot, ut = top_map(os1), top_map(us1)
    o_ids, u_ids = set(i for i, _ in ot), set(i for i, _ in ut)
    l1 = o_ids == u_ids and len(o_ids) > 0
    print("  L1 first-step pos=%s top5 ids: oracle=%s ours=%s -> %s"
          % (os1.get("pos"), sorted(o_ids), sorted(u_ids), "ok" if l1 else "DIFFERS"))
    if l1 and verbose:
        print("      oracle %s" % fmt_top(ot))
        print("      ours   %s" % fmt_top(ut))
    if not l1:
        print("      oracle %s" % fmt_top(ot))
        print("      ours   %s" % fmt_top(ut))
        print("      (L1 is a diagnostic per contract sec.3; the gate is L3 + tie margin)")

    # ---- L3: the gate. 512 tokens, qualified by the oracle's tie margin.
    o_gen = [int(x) for x in (ora.get("gen_ids") or [])]
    u_gen = [int(x) for x in (ours.get("gen_ids") or [])]
    want = GATE_TOKENS if limit is None else max(0, limit)
    n_cmp = min(want, len(o_gen))
    matched, first_div = gen_check(ora, ours, n_cmp)
    truncated = n_cmp < want
    short_ours = len(u_gen) < n_cmp
    div_idx = diverged_indices(ora, ours, n_cmp)

    # tie margin: read from the ORACLE side, per contract sec.8.3
    margins = oracle_margins(ora, n_cmp)
    known_margins = [m for _, m in margins if m is not None]
    tie_idx = set(i for i, m in margins if m is not None and m < TIE_MARGIN)
    tie_positions = len(tie_idx)
    tie_ratio = (float(tie_positions) / float(n_cmp)) if n_cmp else 0.0
    tie_ok = tie_ratio <= TIE_MAX_RATIO

    print("  L3 gen_ids matched %d / %d (oracle total %d, ours total %d)%s"
          % (matched, n_cmp, len(o_gen), len(u_gen),
             "  <-- oracle shorter than requested" if truncated else ""))
    if known_margins:
        print("  TIE oracle margin top1-top2: known at %d/%d positions, "
              "min=%.4f median=%.4f nats"
              % (len(known_margins), n_cmp, min(known_margins),
                 median(known_margins)))
        print("  TIE %d position(s) with margin < %.2f  -> tie_ratio %.2f%% "
              "(budget %.0f%%)%s"
              % (tie_positions, TIE_MARGIN, 100.0 * tie_ratio,
                 100.0 * TIE_MAX_RATIO, "" if tie_ok else "  <-- OVER BUDGET"))
    else:
        print("  TIE no oracle margins available (steps missing) -> tie gate cannot pass")

    if first_div is None:
        print("  FIRST DIVERGENCE: none in the first %d generated tokens" % n_cmp)
    else:
        print("  FIRST DIVERGENCE at gen index %d (pos %d); %d tokens identical before it"
              % (first_div, L + first_div, matched))
        print("      oracle id=%d" % o_gen[first_div])
        print("      ours   id=%d" % (u_gen[first_div] if first_div < len(u_gen) else -1))
        osp = step_at(ora, L + first_div)
        usp = step_at(ours, L + first_div)
        if osp is not None and usp is not None:
            print("      pos %d oracle top5: %s" % (osp.get("pos"), fmt_top(top_map(osp))))
            print("      pos %d ours   top5: %s" % (usp.get("pos"), fmt_top(top_map(usp))))
        else:
            print("      (divergence is past the recorded steps window; "
                  "oracle steps at %s, ours at %s)"
                  % ([s.get("pos") for s in (ora.get("steps") or [])],
                     [s.get("pos") for s in (ours.get("steps") or [])]))
        m_div = step_margin(osp)
        print("      oracle margin at that position: %s"
              % ("n/a" if m_div is None else "%.4f nats%s"
                 % (m_div, "  (tie: no discriminating power)" if m_div < TIE_MARGIN else "")))
        if len(div_idx) > 1:
            print("      %d token(s) differ in total; %d of them sit on tie positions"
                  % (len(div_idx), len(set(div_idx) & tie_idx)))
            print("      note: after a flip the context itself differs, so trailing "
                  "mismatches are a cascade, not independent failures")

    # ---- verdict, contract sec.8.3
    if truncated or short_ours:
        verdict = "FAIL"
        fails.append("length: compared %d of %d requested tokens" % (n_cmp, want))
    elif matched == n_cmp and tie_ok:
        verdict = "PASS"
    elif (not tie_ok) or not div_idx or not known_margins:
        verdict = "FAIL"
        if not tie_ok:
            fails.append("tie_ratio %.2f%% > %.0f%%" % (100.0 * tie_ratio,
                                                        100.0 * TIE_MAX_RATIO))
        if not known_margins:
            fails.append("no oracle margins")
    elif all(i in tie_idx for i in div_idx) and \
            float(len(div_idx)) / float(n_cmp) <= TIE_MAX_RATIO:
        verdict = "PASS(tie-flip)"
    else:
        verdict = "FAIL"
    if verdict == "FAIL":
        if matched != n_cmp and div_idx:
            outside = [i for i in div_idx if i not in tie_idx]
            if outside:
                fails.append("%d divergence(s) outside tie positions (first at gen %d)"
                             % (len(outside), outside[0]))
            n_div_ratio = float(len(div_idx)) / float(n_cmp) if n_cmp else 1.0
            if n_div_ratio > TIE_MAX_RATIO:
                fails.append("%d/%d divergent tokens > %.0f%% budget"
                             % (len(div_idx), n_cmp, 100.0 * TIE_MAX_RATIO))
    print("  VERDICT %s%s" % (verdict,
          "   <-- every divergence is a tie-position flip, labelled not silent"
          if verdict == "PASS(tie-flip)" else ""))

    # ---- L2: deviation on shared ids, pre-divergence window, DIAGNOSTIC ONLY
    max_abs = 0.0
    max_rel = 0.0
    max_at = None
    n_shared = 0
    n_skipped = 0
    o_steps = sorted(ora.get("steps") or [], key=lambda s: int(s.get("pos", 0)))
    n_steps_cmp = len(o_steps) if limit is None else min(limit, len(o_steps))
    for s in o_steps[:n_steps_cmp]:
        pos = int(s.get("pos", -1))
        gidx = pos - L
        if first_div is not None and gidx > first_div:
            n_skipped += 1
            continue
        us = step_at(ours, pos)
        if us is None:
            continue
        umap = dict(top_map(us))
        for tid, olp in top_map(s):
            if tid not in umap:
                continue
            ulp = umap[tid]
            dabs = abs(ulp - olp)
            drel = dabs / max(abs(olp), 1.0)
            n_shared += 1
            if max_at is None or dabs > max_abs:
                max_at = (pos, tid, olp, ulp)
            if dabs > max_abs:
                max_abs = dabs
            if drel > max_rel:
                max_rel = drel
    if n_shared == 0:
        print("  L2 pre-divergence shared ids: none found (diagnostic only)")
    else:
        print("  L2 pre-divergence (D|x3): max |dlp| = %.3e nats, max rel = %.3e over "
              "%d shared ids; rel tol %.0e is RETIRED (contract sec.8.2)"
              % (max_abs, max_rel, n_shared, L2_TOL))
        print("      window: %d step(s) compared, %d step(s) n/a (after first divergence)"
              % (len(o_steps[:n_steps_cmp]) - n_skipped, n_skipped))
        if verbose:
            print("      worst at pos=%d id=%d oracle=%.6f ours=%.6f"
                  % (max_at[0], max_at[1], max_at[2], max_at[3]))
        if max_at[2] > 0.0 or max_at[3] > 0.0:
            print("      WARNING: a log-softmax value is positive (oracle=%.4f ours=%.4f)."
                  " log-softmax is always <= 0, so at least one side is emitting raw"
                  " logits or linear probabilities, not log-probabilities."
                  % (max_at[2], max_at[3]))

    stats = {
        "case": case,
        "verdict": verdict,
        "first_div": "none" if first_div is None else str(first_div),
        "gen_ok": "%d/%d" % (matched, n_cmp),
        "matched": matched,
        "total": n_cmp,
        "tie_positions": tie_positions,
        "tie_ratio": "%.4f" % tie_ratio,
        "pre_dev_nats": "%.4e" % max_abs if n_shared else "n/a",
        "pre_dev_rel": "%.4e" % max_rel if n_shared else "n/a",
        "margin_min": "%.4f" % min(known_margins) if known_margins else "n/a",
        "margin_median": "%.4f" % median(known_margins) if known_margins else "n/a",
        "l1": "ok" if l1 else "differs",
        "l2_win": str(len(o_steps[:n_steps_cmp]) - n_skipped),
    }
    return fails, stats


def main(argv):
    args = argv[1:]
    limit = None
    only = None
    verbose = False
    summary = False
    files = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--limit" and i + 1 < len(args):
            limit = int(args[i + 1]); i += 2
        elif a == "--case" and i + 1 < len(args):
            only = args[i + 1]; i += 2
        elif a in ("-v", "--verbose"):
            verbose = True; i += 1
        elif a == "--summary":
            summary = True; i += 1
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            files.append(a); i += 1
    if len(files) != 2:
        print(__doc__)
        return 2

    oracle, o_order = load_jsonl(files[0])
    ours, _ = load_jsonl(files[1])

    cases = [c for c in o_order if only is None or c == only]
    if not cases:
        print("no matching case in %s" % files[0])
        return 1

    total_fail = 0
    all_stats = []
    for c in cases:
        if c not in ours:
            print("== case %s: MISSING in %s -> FAIL" % (c, files[1]))
            total_fail += 1
            continue
        f, st = compare_case(c, oracle[c], ours[c], limit, verbose)
        all_stats.append(st)
        print("  case %s: %s%s"
              % (c, st["verdict"],
                 "" if st["verdict"].startswith("PASS") else
                 " (" + "; ".join(f or ["see above"]) + ")"))
        if not st["verdict"].startswith("PASS"):
            total_fail += 1

    print("---- summary: %d/%d cases PASS" % (len(cases) - total_fail, len(cases)))
    if summary:
        for st in all_stats:
            print("SUMMARY|%s|matched=%d/%d|tie_positions=%d|tie_ratio=%s"
                  "|first_div=%s|pre_dev_nats=%s"
                  % (st["case"], st["matched"], st["total"], st["tie_positions"],
                     st["tie_ratio"], st["first_div"], st["pre_dev_nats"]))
            print("VERDICT|%s|%s" % (st["case"], st["verdict"]))
            print("MARGIN|%s|min=%s|median=%s|lt_0.05=%d|n=%d|pre_dev_rel=%s|l1=%s"
                  % (st["case"], st["margin_min"], st["margin_median"],
                     st["tie_positions"], st["total"], st["pre_dev_rel"], st["l1"]))
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

