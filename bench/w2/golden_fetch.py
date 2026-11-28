#!/usr/bin/env python3
"""W2 parity oracle: pull golden file from llama.cpp.

See docs/design/06-parity-contract.md (local mirror: orith-engine/docs).

Contract:
  * input is ALWAYS an integer token-id array (bypass the tokenizer)
  * top logprobs are log-softmax (natural log), top-5, ALL predicted steps
    (the 512-token L3 gate needs the per-step top1-top2 margin, sec.8.3)
  * gen_ids: full greedy (temperature=0) generation

Only python3 stdlib is used. ASCII only.

Usage:
  python3 golden_fetch.py --out golden-llamacpp.jsonl --ngl 99
  python3 golden_fetch.py --out tiny.jsonl --ngl 0 --n-predict 8 --no-server-stop

Gate 1 (W2) requires the oracle to walk the AR prefill path, i.e. one prompt
token per ubatch.  llama-server crashes when loaded with -b 1 (2-token probe at
load time), so the AR pair is -b 2 -ub 1.  Do not drop these flags.
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

BIN = "/home/yu/src/llama.cpp/build-multi/bin/llama-server"
MODEL = "/home/yu/models/ornith35b/ornith-q4.gguf"
PORT = 8110            # never 8080: that port is production (strata)
BASE = "http://127.0.0.1:%d" % PORT

N_PREDICT = 512        # contract section 3 L3 gate needs >= 512 tokens
N_PROBS = 5            # contract section 2: top-5
N_STEPS = 8            # legacy head-only record length (0 = every step)
SEED = 42              # sampling seed; temperature=0 makes it moot, fixed anyway
BATCH = 2              # -b 2 (with -ub 1) is the AR prefill path; -b 1 crashes
UBATCH = 1             # -ub 1 => one prompt token per ubatch => AR
VOCAB_LIMIT = 248000   # random ids must stay below the special-token block
SPECIAL_IDS = set(range(248044, 248064))  # BOS/EOS/control block, never sampled


# ---------------------------------------------------------------- case table
def case_prompt_ids():
    """Contract section 5. Fixed, do not cherry-pick."""
    rng3 = random.Random(42)
    rng4 = random.Random(7)

    def pick(rng, n):
        out = []
        while len(out) < n:
            t = rng.randrange(0, VOCAB_LIMIT)
            if t in SPECIAL_IDS:
                continue
            out.append(t)
        return out

    c1 = [760, 6511, 314, 9338, 369]
    return [
        ("c1", c1, "milestone prompt, greedy loops by design"),
        ("c2", [727, 73111, 7, 77, 1590], "code continuation"),
        ("c3", pick(rng3, 16), "random seed=42, 16 tokens, pure forward test"),
        ("c4", pick(rng4, 128), "random seed=7, 128 tokens, state advance test"),
        ("c5", [248044] + c1, "BOS + c1"),
    ]


# ------------------------------------------------------------------ http bits
def post_json(path, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def health(timeout=2):
    try:
        req = urllib.request.Request(BASE + "/health")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return b'"ok"' in r.read()
    except Exception:
        return False


def build_with_version():
    try:
        out = subprocess.run([BIN, "--version"], capture_output=True, text=True,
                             timeout=30)
        blob = (out.stdout or "") + (out.stderr or "")
        for line in blob.splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


# --------------------------------------------------------------- server ctrl
class Server:
    def __init__(self, ngl, ctx, threads, log_path, own,
                 batch=BATCH, ubatch=UBATCH):
        self.ngl = ngl
        self.ctx = ctx
        self.threads = threads
        self.log_path = log_path
        self.own = own
        self.batch = batch
        self.ubatch = ubatch
        self.proc = None

    def start(self, wait_s=300):
        if health():
            self.own = False
            sys.stderr.write("[server] reusing server already on %s\n" % BASE)
            return
        cmd = [BIN, "-m", MODEL, "-c", str(self.ctx), "-ngl", str(self.ngl),
               "-t", str(self.threads), "-b", str(self.batch),
               "-ub", str(self.ubatch), "--host", "127.0.0.1",
               "--port", str(PORT), "-np", "1", "--no-warmup"]
        sys.stderr.write("[server] start: %s\n" % " ".join(cmd))
        log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=log,
                                     start_new_session=True)
        self.own = True
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if health():
                sys.stderr.write("[server] healthy after %.1fs (pid %d)\n"
                                 % (time.time() - t0, self.proc.pid))
                return
            if self.proc.poll() is not None:
                raise RuntimeError("server exited early, see %s" % self.log_path)
            time.sleep(1.0)
        raise RuntimeError("server not healthy within %ds" % wait_s)

    def stop(self):
        if not (self.own and self.proc and self.proc.poll() is None):
            return
        sys.stderr.write("[server] stopping pid %d\n" % self.proc.pid)
        os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)


# ---------------------------------------------------------------- one oracle call
def fetch_case(name, prompt_ids, n_predict, timeout, n_steps=N_STEPS):
    payload = {
        "prompt": list(prompt_ids),   # integer array -> token ids, no tokenizer
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": SEED,
        "n_probs": N_PROBS,
        "top_k": 1,                   # explicit greedy; logprobs are pre-sampling
        "post_sampling_probs": False, # keep raw log-softmax, not resampled
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "ignore_eos": True,           # force n_predict tokens, comparable length
        "cache_prompt": False,
        "stream": False,
    }
    t0 = time.time()
    resp = post_json("/completion", payload, timeout)
    dt = time.time() - t0

    # hard check: the server must have consumed exactly our ids, as ids
    ev = resp.get("tokens_evaluated")
    if ev != len(prompt_ids):
        raise RuntimeError(
            "case %s: tokens_evaluated=%r != len(prompt_ids)=%d "
            "(prompt was not accepted as a token-id array)"
            % (name, ev, len(prompt_ids)))

    cp = resp.get("completion_probabilities") or []
    if len(cp) != resp.get("tokens_predicted", -1):
        sys.stderr.write("[warn] %s: cp len %d != tokens_predicted %r\n"
                         % (name, len(cp), resp.get("tokens_predicted")))

    gen_ids = [e["id"] for e in cp]
    want_steps = len(cp) if n_steps <= 0 else min(n_steps, len(cp))
    steps = []
    for i in range(want_steps):
        tl = cp[i].get("top_logprobs") or []
        top = [[e["id"], round(float(e["logprob"]), 6)] for e in tl[:N_PROBS]]
        steps.append({"pos": len(prompt_ids) + i, "top": top})

    return gen_ids, steps, dt, resp.get("timings") or {}


# --------------------------------------------------------------------- output
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="golden-llamacpp.jsonl")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    ap.add_argument("--n-steps", type=int, default=0,
                    help="top-5 rows to record per case; 0 = every predicted step")
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="-b; keep 2, -b 1 crashes llama-server at load")
    ap.add_argument("--ubatch", type=int, default=UBATCH,
                    help="-ub; 1 forces the AR prefill path (gate 1 needs it)")
    ap.add_argument("--cases", default="c1,c2,c3,c4,c5")
    ap.add_argument("--timeout", type=float, default=7200.0,
                    help="per-request timeout, seconds")
    ap.add_argument("--log", default=None)
    ap.add_argument("--no-server-start", action="store_true")
    ap.add_argument("--no-server-stop", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--selfcheck-only", action="store_true",
                    help="only re-validate an existing golden file, no server")
    args = ap.parse_args()

    if args.selfcheck_only:
        return self_check(args.out)

    log_path = args.log or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                        "llama-server.log")
    want = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = [c for c in case_prompt_ids() if c[0] in want]
    missing = set(want) - set(c[0] for c in cases)
    if missing:
        raise SystemExit("unknown case(s): %s" % ",".join(sorted(missing)))

    build = build_with_version()
    srv = Server(args.ngl, args.ctx, args.threads, log_path,
                 own=not args.no_server_start,
                 batch=args.batch, ubatch=args.ubatch)
    if args.no_server_start:
        if not health():
            raise SystemExit("no server on %s and --no-server-start given" % BASE)
        srv.own = False
    else:
        srv.start()

    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows = []
    meta = {"vendor": "llama.cpp", "build": build, "ngl": args.ngl,
            "ctx": args.ctx, "threads": args.threads, "ts": ts,
            "port": PORT, "model": MODEL, "batch": args.batch,
            "ubatch": args.ubatch, "prefill_path": "AR" if args.ubatch == 1 else "chunking",
            "n_predict": args.n_predict, "n_probs": N_PROBS,
            "n_steps": args.n_steps, "seed": SEED, "cases": {}}
    try:
        for name, pids, note in cases:
            sys.stderr.write("[case] %s: %d prompt tokens, n_predict=%d (%s)\n"
                             % (name, len(pids), args.n_predict, note))
            gen_ids, steps, dt, timings = fetch_case(name, pids, args.n_predict,
                                                    args.timeout, args.n_steps)
            row = {"case": name, "prompt_ids": pids,
                   "n_predict": args.n_predict, "steps": steps,
                   "gen_ids": gen_ids, "vendor": "llama.cpp",
                   "build": build, "ngl": args.ngl, "ts": ts}
            rows.append(row)
            meta["cases"][name] = {"seconds": round(dt, 2),
                                   "n_gen": len(gen_ids),
                                   "timings": timings,
                                   "note": note,
                                   "first_ids": gen_ids[:8]}
            sys.stderr.write("[case] %s done: %.1fs, %d ids, head=%s\n"
                             % (name, dt, len(gen_ids), gen_ids[:8]))
    finally:
        if not args.no_server_stop:
            srv.stop()

    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, args.out)
    meta_path = os.path.splitext(args.out)[0] + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)

    print("== golden summary ==")
    print("file      : %s" % args.out)
    print("meta      : %s" % meta_path)
    print("vendor    : %s  build=%s  ngl=%d  ts=%s"
          % (meta["vendor"], build, args.ngl, ts))
    for r in rows:
        print("%-3s prompt=%-4d n_predict=%-4d got=%-4d steps=%-2d head=%s"
              % (r["case"], len(r["prompt_ids"]), r["n_predict"],
                 len(r["gen_ids"]), len(r["steps"]), r["gen_ids"][:6]))

    rc = 0
    if args.selfcheck:
        rc = self_check(args.out)
    return rc


# ------------------------------------------------------------------ selfcheck
EXPECT_C1 = [11751, 760, 6511, 314, 9338, 369]


def self_check(path):
    print("== selfcheck ==")
    row = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r["case"] == "c1":
                    row = r
                    break
    if row is None:
        print("FAIL: c1 not found in %s" % path)
        return 2
    head = row["gen_ids"][:6]
    print("c1 gen_ids[:6] = %s" % " ".join(str(t) for t in head))
    print("expected       = %s" % " ".join(str(t) for t in EXPECT_C1))
    if head == EXPECT_C1:
        print("OK: c1 prefix matches our engine")
        return 0
    print("MISMATCH: oracle and engine disagree at the very start; "
          "that is a real parity finding, report it, do not tune.")
    # diagnostic: does the ENGINE baseline look like an echo of the prompt?
    # (would point at an engine-side logits-row / position offset, not precision)
    tail = EXPECT_C1[1:1 + len(row["prompt_ids"])]
    if tail == row["prompt_ids"]:
        print("HINT: the engine baseline gen_ids[1:] == prompt_ids; the engine is "
              "replaying the prompt positions after the first token, i.e. a "
              "logits-row / position offset on the engine side, not float drift.")
    return 3


if __name__ == "__main__":
    sys.exit(main())

