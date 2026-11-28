#!/usr/bin/env python3
# probe llama-server /completion capability: integer token-id prompt + top-k logprobs
import json, sys, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8110"

def post(path, payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def main():
    req = {"prompt": [760, 6511, 314, 9338, 369],
           "n_predict": 4, "temperature": 0, "top_k": 1,
           "n_probs": 5, "seed": 42, "cache_prompt": False, "stream": False}
    print("REQUEST:", json.dumps(req))
    try:
        resp = post("/completion", req)
    except urllib.error.HTTPError as e:
        print("HTTP ERROR", e.code)
        print(e.read().decode()[:4000])
        return 1
    txt = json.dumps(resp, indent=1)
    print("RESPONSE_BYTES:", len(txt))
    print(txt[:12000])
    cp = resp.get("completion_probabilities")
    print("---")
    print("keys:", sorted(resp.keys()))
    print("has_completion_probabilities:", cp is not None)
    if cp:
        print("n_entries:", len(cp))
        print("entry0_keys:", sorted(cp[0].keys()))
        t = cp[0].get("top_logprobs")
        print("top_logprobs_present:", bool(t), "len:", len(t) if t else 0)
        if t:
            print("top_logprobs0:", json.dumps(t[0]))
    return 0

if __name__ == "__main__":
    sys.exit(main())
