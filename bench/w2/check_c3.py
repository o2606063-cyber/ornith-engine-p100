#!/usr/bin/env python3
"""Independent sanity check of the c3 512/512 claim. ASCII only."""
import json

W2 = "/home/yu/orith-bench/w2"


def load(path, case):
    for ln in open(path):
        if ln.strip():
            r = json.loads(ln)
            if r["case"] == case:
                return r
    return None


ours = load("/tmp/o-c3.jsonl", "c3")
ref = load(W2 + "/golden-ar-512.jsonl", "c3")
og, rg = ours["gen_ids"], ref["gen_ids"]

print("len(ours)=%d len(oracle)=%d" % (len(og), len(rg)))
print("prompt_ids ours   :", ours["prompt_ids"])
print("prompt_ids oracle :", ref["prompt_ids"])
print("prompt identical  :", ours["prompt_ids"] == ref["prompt_ids"])
print()
print("ours   [:24] :", og[:24])
print("oracle [:24] :", rg[:24])
print("ours   [-16:]:", og[-16:])
print("oracle [-16:]:", rg[-16:])
print()
same = sum(1 for i in range(min(len(og), len(rg))) if og[i] == rg[i])
print("identical positions: %d / %d" % (same, min(len(og), len(rg))))
print("all 512 identical  :", og[:512] == rg[:512])
print("distinct token ids : ours=%d oracle=%d" % (len(set(og[:512])), len(set(rg[:512]))))
print("not-a-degenerate-run:", len(set(og[:512])) > 5)
