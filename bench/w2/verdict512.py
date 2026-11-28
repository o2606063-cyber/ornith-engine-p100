#!/usr/bin/env python3
"""W2 parity verdict for the 512-token gate, per docs/design/06-parity-contract.md section 8.
ASCII only. Standard library only.

Computes for each (ours, oracle) pair:
  first_div, matched/total, tie_positions (oracle margin < 0.05), tie_ratio, pre_div_nats
Also computes the ORACLE SELF-NOISE FLOOR (oracle chunk path vs oracle AR path) so we
have a reference for what "agrees with llama.cpp" can possibly mean.
"""
import json, sys, os

W2 = "/home/yu/orith-bench/w2"
TIE = 0.05
PAIRS = [("c2", "/tmp/o-c2.jsonl", "golden-ar-512.jsonl", "golden-chunk-c2-512.jsonl"),
         ("c3", "/tmp/o-c3.jsonl", "golden-ar-512.jsonl", None)]


def load(path):
    out = {}
    with open(path) as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                out[r["case"]] = r
    return out


def top_map(rec):
    return {s["pos"]: s["top"] for s in rec.get("steps", [])}


def analyse(ours, ref):
    """Returns dict with first_div, matched, total, ties, tie_ratio, pre_div_nats."""
    og, rg = ours["gen_ids"], ref["gen_ids"]
    n = min(len(og), len(rg), 512)
    matched = sum(1 for i in range(n) if og[i] == rg[i])
    first_div = next((i for i in range(n) if og[i] != rg[i]), None)

    rtop = top_map(ref)
    tie_positions = 0
    for p, t in rtop.items():
        if len(t) >= 2 and (t[0][1] - t[1][1]) < TIE:
            tie_positions += 1
    steps = max(len(rtop), 1)

    # deviation before divergence only (divergence step itself still shares the same prefix)
    otop = top_map(ours)
    limit = (len(ours["prompt_ids"]) + first_div) if first_div is not None else 10**9
    worst = 0.0
    for p, t in rtop.items():
        if p > limit or p not in otop:
            continue
        rd = dict(t)
        od = dict(otop[p])
        for tid, lp in rd.items():
            if tid in od:
                worst = max(worst, abs(od[tid] - lp))
    return {"first_div": first_div, "matched": matched, "total": n,
            "ties": tie_positions, "steps": steps,
            "tie_ratio": tie_positions / steps, "pre_div_nats": worst}


def verdict(a):
    if a["matched"] == a["total"] and a["tie_ratio"] <= 0.02:
        return "PASS"
    if a["first_div"] is not None and a["tie_ratio"] <= 0.02 and a["ties"] == 0:
        return "FAIL"
    if a["tie_ratio"] <= 0.02 and a["ties"] > 0 and a["first_div"] is not None:
        return "PASS(tie-flip)?"
    if a["matched"] == a["total"]:
        return "PASS(tie-heavy)"
    return "FAIL"


gold_ar = load(os.path.join(W2, "golden-ar-512.jsonl"))

for case, ours_path, ar_name, chunk_name in PAIRS:
    if not os.path.exists(ours_path):
        print(f"[{case}] MISSING ours: {ours_path}")
        continue
    ours = load(ours_path).get(case)
    ref = gold_ar.get(case)
    if ours is None or ref is None:
        print(f"[{case}] missing case in one of the files"); continue

    a = analyse(ours, ref)
    print(f"=== {case}: ours vs llama.cpp(AR) ===")
    print(f"  matched       : {a['matched']}/{a['total']}")
    print(f"  first_div     : {a['first_div']}")
    print(f"  tie_positions : {a['ties']} / {a['steps']}  ({a['tie_ratio']*100:.2f}%)  [oracle margin < {TIE}]")
    print(f"  pre_div_nats  : {a['pre_div_nats']:.3e}")
    print(f"  VERDICT       : {verdict(a)}")
    print()

    if chunk_name:
        cp = os.path.join(W2, chunk_name)
        if os.path.exists(cp):
            chunk = load(cp).get(case)
            if chunk:
                # our engine vs the chunked oracle
                b = analyse(ours, chunk)
                print(f"=== {case}: ours vs llama.cpp(CHUNKED) ===")
                print(f"  matched {b['matched']}/{b['total']}  first_div={b['first_div']}  pre_div_nats={b['pre_div_nats']:.3e}")
                # the noise floor: oracle chunk vs oracle AR (same program, two prefill paths)
                c = analyse(chunk, ref)
                print(f"=== {case}: NOISE FLOOR, llama.cpp(CHUNKED) vs llama.cpp(AR) ===")
                print(f"  matched {c['matched']}/{c['total']}  first_div={c['first_div']}  pre_div_nats={c['pre_div_nats']:.3e}")
                print()
