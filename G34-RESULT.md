# G34: tau definition pinned down, and the status of T_verify(k=2)

verdict: **MTP is dropped -- not because the draft is expensive, but because the
verify pass itself does not pay back. Free drafts do not save it.**
Root causes of the two earlier mis-calls: (1) `docs/design/10-mtp-audit.md`
1.2 had the concat order backwards (a: 0.0075 -> 0.6753); (2) the k in the
break-even table was drafts while the T_verify column was query positions
(104 tok/s -> 81.7 / 77.8). Both are corrected here.

## 1. Method (pure CPU, zero GPU time, no window)

Source of truth: the per-position records already written by G32 -
`/home/yu/ornith-dumps/g32/{b1,b2,b3}/records.txt` (correct wiring: first 2048
of `eh_proj` = `hnorm(embd(t_{p+1}))`, second 2048 = `enorm(h_p)`), plus `s1`
(old, backwards wiring) as a control. No GPU was allocated, no kernel was
built, no default was touched; the 8080 service was never stopped.

Column `chain[p]` = number of consecutive accepted drafts starting at position
p (the harness drafted at most 3 steps, so chain is capped at 3).

The expectation, with no geometric approximation:

    E[accepted drafts | cap k] = tau_k = sum_{i=1..k} P(chain >= i)
    P(>=i) = #{p : chain[p] >= i} / #positions

Script: `~/g34_tau.py`  -> log `~/g34_tau.log`, stdout `~/g34_tau.out`.

## 2. RESULTS

Per position, pooled over the 3 correct-wiring segments (n = 465):

| i | count | P(>=i) | Wilson 95% CI |
|---|---:|---:|---|
| 1 | 314/465 | **0.6753** | 0.6314 - 0.7162 |
| 2 | 151/465 | **0.3247** | 0.2838 - 0.3686 |
| 3 | 63/465 | **0.1355** | 0.1073 - 0.1696 |
| 4 | - | **not measured** | harness chain cap = 3 drafts; bounds 0.0 .. 0.1355 |

tau_k per segment and pooled (k = number of DRAFTS, see 3):

| seg | n | hits | P(>=1) | P(>=2) | P(>=3) | tau_k1 | tau_k2 | tau_k3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b1 chat | 146 | 83 | 0.5685 | 0.2055 | 0.0548 | 0.5685 | 0.7740 | 0.8288 |
| b2 python | 163 | 128 | 0.7853 | 0.4785 | 0.2454 | 0.7853 | 1.2638 | 1.5092 |
| b3 narrative | 156 | 103 | 0.6603 | 0.2756 | 0.0962 | 0.6603 | 0.9359 | 1.0321 |
| **pooled** | **465** | **314** | **0.6753** | **0.3247** | **0.1355** | **0.6753** | **1.0000** | **1.1355** |
| s1 (control, old wiring) | 133 | 1 | 0.0075 | 0 | 0 | 0.0075 | 0.0075 | 0.0075 |

95% CI on the pooled tau (bootstrap, 10 000 resamples of the 465 positions):
tau_k1 = 0.6753 [0.6323, 0.7183]; **tau_k2 = 1.0000 [0.9247, 1.0731]**;
tau_k3 = 1.1355 [1.0452, 1.2280]. Block bootstrap over the 3 prompts (chronic:
only 3 blocks): tau_k2 [0.7740, 1.2638], i.e. segment-to-segment spread is
still 1.6x (b1 0.774 / b2 1.264 / b3 0.936).

Both earlier numbers were mis-specified, not noisy:
* `0.675` was `E[min(chain,1)]` = P(>=1) only -- it threw away the second
  accepted draft, so it is a k=1 number mislabelled k=2.
* `1.131` was the geometric `a + a^2`, which assumes step-2 acceptance equals
  `a`; the measured step-2 conditional is P(>=2)/P(>=1) = 0.481 and step-3 is
  0.417, both far below a = 0.675, so geometric over-estimates by ~13%.

## 3. The k vs positions mismatch (this is what killed MTP)

Verifying k drafts requires k+1 query positions in the main forward (the draft
at p+1 is checked against the main logits at p, which are conditioned on it;
the last position yields the bonus token). So:

| query positions | drafts verified | tau | tokens/iter | T_verify (ms) | ms/token | tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (today) | 0 | - | 1.0000 | 12.4 (measured) | 12.40 | 80.6 |
| 2 | 1 | 0.6753 | 1.6753 | 20.5 (audit est) | 12.24 | 81.7 |
| 3 | 2 | 1.0000 | 2.0000 | 25.7 (audit est) | 12.85 | 77.8 |
| 4 | 3 | 1.1355 (lower bound) | 2.1355 | 30.8 (audit est) | 14.42 | 69.3 |

The 104 tok/s in the previous round paired a 2-draft tau (1.131) with a
2-position T_verify. That pair does not exist.

**Monotone decline.** Marginal cost of one more query position is 8.1 ms
(1->2) and ~5.2 ms after that, while a token at 80.4 tok/s is worth 12.4 ms.
So the 2nd draft costs 8.1 ms and returns P(>=2) = 0.3247 token (4.0 ms of
value at the baseline 12.4 ms/token); the 3rd draft costs another 5.2 ms and
returns P(>=3) = 0.1355 token (1.7 ms of value). Both are net losses of
roughly 2-3x. Even with the draft side at exactly zero cost -- which the 3050 placement could deliver -- the
verify pass loses. This is an architectural cost of the verification pass, not
a draft cost.

Secondary, independent kill: k=3 break-even is tau > 1.61 and k=4 is tau >
2.19; measured tau_k3 = 1.1355 (CI 1.045-1.228), and even the most generous
reading of the unmeasured 4th step (P(>=4) <= P(>=3)) gives tau_k4 <= 1.271.
k>=3 is dead by an order of arithmetic, not by noise.

Gate as written: "pooled tau_k2 >= 1.05 passes, < 0.90 fails". Measured
1.0000, CI [0.925, 1.073] -- it straddles 1.05, so on the letter of that gate
k=2 is a coin flip. The position accounting above is what resolves it: even
the pass case (tau_k2 = 1.05) yields 2.05 tokens per 25.7 ms = 79.8 tok/s,
i.e. below today's 80.4. **k=2 does not clear the 100 tok/s bar under any
measured value of tau.**

## 4. T_verify(k=2): NOT MEASURED, and why

* `ornith-gpu2` is a single-token decoder: its CLI is
  `<gguf> [--ids|--prompt] [--n-predict] [--n-ctx] [--parity-out] [--pack]
  [--dry-run] [--moe-fused] [--time-account] ...` and the decode loop advances
  one position per step. There is no batch/multi-position/verify entry point,
  and adding one means a new kernel path (`matvec.cu` / `model_gpu2.cu`),
  which G34 is explicitly forbidden to write.
* Therefore T_verify(k=2) **has no honest measurement**. The only real number
  available today is wall(k=1) = 12.4 ms. Every T_verify(k>=2) figure in
  section 3 is the audit document's estimate (20.5 / 25.7 / 30.8 ms) and is
  labelled as such. It is an optimistic floor: a 2-position forward must run
  the shared lm_head twice (head = 12.1 of the 15.9 ms in the audit's own
  breakdown), the MoE must read the union of two top-8 routings (>= 1.5x
  expert bytes), and only the dense weights amortise across the two rows.
* No maintenance window was opened for this: production stayed up the whole
  time (see 5). Per the Router's instruction the window was not extended.

If this ever needs a real number, the cheapest honest route is: build a
2-position GEMV entry (rows=2 is already the `mmvq-rows-per-block-sm60` code
path in matvec.cu, so it is a launch-geometry change, not new math), then
measure wall with the same `--n-predict` harness.

## 5. Production state

Never stopped: no `svc_stop.sh` run, no kill issued, no GPU allocation by this
ticket. At the end of G34:
`curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models` = 200,
and a 1-token chat completion returned `qwen3.8-flash-next-iq2_xs` with
status `loaded`; VRAM back to 7094 / 15470 / 15366 MiB on GPU0/1/2.
(Note: on first contact at 23:33 the service answered 200 but `/v1/models`
returned an empty `data: []` and the P100s were at 4 MiB -- strata unloads
when idle and reloads on demand; the health probe above re-warmed it. This
predates G34 and is not a side effect of it.)

## 6. One-line conclusion

**MTP is abandoned because the verification pass's architectural cost is not
repaid, independent of draft cost; nobody should spend sm_86 work on it. The
two earlier misjudgements came from (a) the audit doc's reversed concat order
and (b) mixing "k drafts" with "k query positions".**

Artefacts: `~/g34/G34-RESULT.md` (this file), `~/g34_tau.py`, `~/g34_tau.log`,
`~/g34_tau.out`. Inputs: `~/ornith-dumps/g32/{b1,b2,b3,s1}/records.txt`.
