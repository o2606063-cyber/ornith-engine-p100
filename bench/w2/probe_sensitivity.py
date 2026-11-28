#!/usr/bin/env python3
"""Parameter-sensitivity check for c1: does the oracle's greedy head depend on
our sampling params? If not, the mismatch vs the engine is real."""
import json
import sys
sys.path.insert(0, "/home/yu/orith-bench/w2")
import golden_fetch as G

C1 = [760, 6511, 314, 9338, 369]

def run(label, extra):
    payload = {"prompt": C1, "n_predict": 6, "n_probs": 6}
    payload.update(extra)
    r = G.post_json("/completion", payload, 900)
    cp = r["completion_probabilities"]
    ids = [e["id"] for e in cp]
    print("%-34s -> %s" % (label, ids))
    print("%-34s    pos6 top6: %s" % ("", [(e["id"], round(e["logprob"], 3))
                                           for e in cp[1]["top_logprobs"]]))
    return ids

def main():
    srv = G.Server(0, 2048, 8, "/home/yu/orith-bench/w2/llama-server.log", own=True)
    srv.start()
    try:
        run("temp=0 only", {"temperature": 0.0})
        run("temp=0 top_k=1 ignore_eos", {"temperature": 0.0, "top_k": 1,
                                          "ignore_eos": True, "seed": 42,
                                          "cache_prompt": False})
        run("temp=0 repeat_penalty=1.1", {"temperature": 0.0, "repeat_penalty": 1.1})
        run("temp=0 top_k=1 seed=1234", {"temperature": 0.0, "top_k": 1, "seed": 1234})
    finally:
        srv.stop()

if __name__ == "__main__":
    main()
