# W2 ablation matrix -- pre-divergence deviation of the CPU fp32 forward

Task P3. Oracle: `llama.cpp`, `ngl=0`, `n_predict=8`
(`bench/w2/golden-llamacpp-cpu-n8-smoke.jsonl`).
Engine: `engine/bin/ornith-run --ids ... --n-predict 8 --n-ctx 512 --parity-out ...`
(16 threads, OpenMP build, 635 ms/token).

## 0. Metric correction (this round)

Once a generated token differs, every later position is fed a different context,
so its logits describe a different sentence. `tests/parity_compare.py` therefore
now reports **`n/a`** for every step past the divergence and only aggregates L2
inside the pre-divergence window:

* comparable steps = `pos <= len(prompt) + first_div`  (the divergence step is
  included: its inputs are still identical on both sides, and it is the step
  that *explains* the flip)
* `pre_dev_nats` = `max |ours - oracle|` in nats (absolute log-softmax delta)
* `pre_dev_rel`  = `max |ours - oracle| / max(|oracle|, 1)`  (contract L2 form)

The two numbers that matter are **`first_div`** (bigger is better, `>= 8` = case
passes) and **`pre_dev_nats`** (smaller is better).

The previous round's "c5 is 6.9 nats off at pos 11" was past the c5 divergence
and is not a signal. `BOS` is not implicated; c5 is just c1 with one extra token
in front, and its divergence is at gen 1 for the same reason c1's is at gen 2 --
a near-tie being flipped by forward noise.

## 1. Shape of the residual error (measured, not assumed)

Baseline, per shared top-5 id, regression of `dlogprob` on `(logprob - logprob_max)`:

| case | n | slope | rms |dlogprob| | max |dlogprob| |
|---|---|---|---|---|
| c1 | 14 | -0.025 | 0.135 | 0.316 |
| c2 | 39 | -0.004 | 0.122 | 0.467 |
| c3 | 36 | +0.001 | 0.121 | 0.247 |

Slope is ~0 => **this is not a scale error**. Any formula mistake that rescales
the residual stream (RMSNorm eps placement, `mean` over the wrong N, a shared
q-scale constant) would show up as a systematic slope. It does not. What is left
is stochastic, ~0.12 nats rms, and it flips near-ties (c1's top-2 at pos 7:
`11751 -1.70` vs `198 -1.87`, a 0.17-nat gap).

## 2. Matrix (n=8; `div` = first divergence gen index, `none` = 8/8 pass)

Cell = `first_div`, `pre_dev_nats`. `div N` = divergence at generated token N;
`none` = all 8 tokens match. `-` = not run for that variant (c4 is only run on
the candidate).

| variant | switch | c1 | c2 | c3 | c4 | c5 | verdict |
|---|---|---|---|---|---|---|---|
| **base (default)** | -- | div 2, 3.16e-1 | none, 4.67e-1 | none, 2.47e-1 | none, 2.58e-1 | div 1, 6.63e-1 | reference |
| emulate ggml Q8_K activation quant | `ORNITH_Q8ACT=1` | none, 7.25e-1 | none, 7.66e-1 | **div 1**, 5.54e-1 | - | div 1, 3.02e-1 | **rejected**: c3 regresses (none -> 1) and dev is worse on 3/4 |
| reverse conv weight order | `ORNITH_CONVREV=1` | **div 0** | **div 0** | **div 0** | - | **div 0** | **rejected**: catastrophic, default orientation right |
| drop delta-net q scale | `ORNITH_NOQSCALE=1` | **div 0** | **div 0** | **div 0** | - | **div 0** (3.03) | **rejected**: catastrophic, the 1/sqrt(128) is required |
| k-head -> v-head interleave | `ORNITH_KINTERLEAVE=1` | **div 0** | **div 0** | **div 0** | - | **div 0** | **rejected**: catastrophic, `j % 16` tiling is right |
| transpose `o` contraction | `ORNITH_OTRANS=1` | - | - | - | - | - | not measured (run killed by a cleanup `pkill`; do not read as evidence) |
| exact MoE renormalise clamp | new default | div 2, **3.16e-1** | - | - | - | - | identical to base, as predicted (3.6) |

Every switch that *should* be catastrophic is catastrophic, and the one switch
that adds a plausible physical perturbation (Q8_K activation quantisation) only
makes things worse. The default configuration is therefore the best of the set:
**no ablation improved the two metrics, so nothing is promoted.**

Note on hygiene: two runs collided on the shared `/tmp/ab/_c<N>.jsonl` scratch
path (one batch was still writing c5 while the next started), which is why the
transpose run is missing. Re-runs must serialise, or the runner must use a
per-variant scratch name.

## 3. Checklist items -- settled by reading llama.cpp, not by ablation

Source: `/home/yu/src/llama.cpp` on the target machine.

### 3.1 RMSNorm formula  -- CONFIRMED CORRECT
`ggml-cpu/ops.cpp:3952-3985` (`ggml_compute_forward_rms_norm_f32`):
`sum` in double, `mean = sum/ne00`, `scale = 1.0f/sqrtf(mean + eps)`,
`y = x*scale*w`.
`engine/src/forward.c:rmsnorm()` is the same expression. Not `1/(sqrt(mean)+eps)`,
not mean over the wrong N. This was the prime suspect and it is clean.

### 3.2 attention q scale -- CONFIRMED CORRECT, two different constants
* full attention: `kq_scale = 1/sqrtf(n_embd_head)` = `1/sqrt(256)` = 1/16
  (`qwen35moe.cpp:340`). `forward.c` uses `1.0f/sqrtf((float)hd)` with `hd=256`.
* delta-net: `scale = 1.0f/sqrtf(S_k)` = `1/sqrt(128)`
  (`delta-net-base.cpp:322`). `forward.c` uses `1.0f/sqrtf((float)hdim)` with
  `hdim=128`.
The two are not conflated. (`1/16` and `1/sqrt(128)` differ by 1.41x; using one
for both would be a ~40% attention-scale error -- totally inconsistent with a
0.12-nat residual.)

### 3.3 delta-net: q scale before vs after per-head norm -- EQUIVALENT, not a bug
`build_gdn_l2_norm` (`src/models/models.h:14-19`) is
`rms_norm(x, eps/n) * 1/sqrt(n)` = `x / sqrt(sum(x^2) + eps)` exactly, and
`q <- q*1/sqrt(128)` is applied afterwards. Because the normalisation is
scale-invariant, applying the 1/sqrt(128) before or after is the *same number*
up to the eps term (relative difference < 1e-6). The item as posed in the task
list cannot move the metric; no ablation needed.

### 3.4 delta-net state update / contraction axis -- CONFIRMED CORRECT
`delta-net-base.cpp:289-371` (AR path):
`sk = sum_rows(s*k)` (contract over dim0), `d = (v - sk^T)*beta`,
`s = s + k @ d^T` (rank-1), `o = sum_rows(s*q)` (contract over dim0, same axis
as `sk`). `forward.c` `omode == 0` (the default) does exactly this. The
k-head -> v-head map is `ggml_repeat_4d` tiling, i.e. v-head `j` uses k-head
`j % 16`; `forward.c` uses `kh = h % nk` by default. Conv is `y[t] =
sum_k x[t-3+k]*w[c*4+k]`, no bias; `ORNITH_CONVREV=1` reverses it and destroys
all four cases (div 0), which confirms the default orientation is right.

### 3.5 post-norm double residual -- CONFIRMED CORRECT
Residual is taken *before* `post_attention_norm` (i.e. `x += attn; h =
norm(x); x += moe(h)`), which is what `forward.c` `eval_one()` does.

### 3.6 MoE renormalisation -- was 1e-14, now exact
`llama-graph.cpp:2134-2147` clamps the renormalisation denominator from below at
`6.103515625e-05` (2^-14). The engine had `1e-14`; changed to the exact constant.
For a top-8 softmax mass of ~0.5-1.0 the clamp never binds, so this is a
correctness-of-code fix, not a metric mover.

### 3.7 softmax -- CONFIRMED (max subtraction + fp32/f64 accumulation)
ggml subtracts the max and accumulates in double; `forward.c` does the same.
Mathematically and numerically equivalent.

### 3.8 final `output_norm` -> `lm_head` -- no extra scaling in either side.

## 4. What the residual actually is (leading hypothesis, next test)

llama.cpp does **not** feed raw f32 activations into a K-quant weight matrix: for
every Q4_K/Q6_K GEMM `ggml_compute_forward_mul_mat` casts the activation row to
the weight's `vec_dot_type` (Q8_K) first --
`quantize_row_q8_K_ref` (`ggml-quants.c:2768-2805`): per 256-value block,
`iscale = -127/max`, `q = min(127, round(iscale*x))`, `d = 1/iscale`.

Two mutually exclusive outcomes were possible, and the ablation settled it:
if that were the dominant term, `ORNITH_Q8ACT=1` would have moved us *onto* the
oracle. It moved us *away* (c1 3.2e-1 -> 7.2e-1, c3 none -> div 1). So the
residual is **not** activation quantisation; adding it just adds a second,
uncorrelated perturbation. Both sides are within ~1e-3 relative of the exact
f32 product.

That leaves, in order of expected value:

1. **prefill path mismatch.** We run the prompt token-by-token (AR). llama.cpp
   runs the prompt as one graph with `n_tokens = 5..128`, which takes the
   *chunked* delta-net (`build_delta_net_chunking`, WY/UT transform, with a
   `g_cum` clamp of 50 at `delta-net-base.cpp:192-193`) instead of the AR
   recurrence. Mathematically equal, numerically not: contract 搂6-4 flags this
   explicitly and it is the one structural difference that has never been
   measured. Decisive test (cheap, no code change): fetch a golden with
   `--batch-size 1 --ubatch-size 1` so the oracle also runs the AR path, and
   compare against that. If the residual collapses, prefill is the whole story
   and the fix is to implement the chunked form (or to accept it and gate on
   AR-only goldens).
2. **Q6_K/Q4_K dequant bit-exactness.** A one-ulp-level difference in a sub-block
   scale would produce exactly this "small, everywhere, noise-like" signature.
   `engine/tests/xrow.c` compares a dequantised row against ggml; re-run it over
   randomly chosen rows of `output.weight` (Q6_K) rather than the few already
   spot-checked.
3. Quantised-GEMM accumulation order (the remaining half of the Q8_K/Q4_K dot:
   `bsums`/16-element integer products). Worth doing only if (1) and (2) are
   clean.

## 5. Decision

No switch improved the two metrics without hurting another case, so **the
defaults stay as they are**; every switch is kept so the matrix is reproducible:

| switch | default | meaning |
|---|---|---|
| `ORNITH_Q8ACT` | off | emulate ggml Q8_K activation quantisation (makes it worse) |
| `ORNITH_CONVREV` | off | reverse the ssm_conv kernel order (makes it worse) |
| `ORNITH_NOQSCALE` | off | drop the delta-net `1/sqrt(128)` q scale (worse) |
| `ORNITH_KINTERLEAVE` | off | `k/v` head map interleave instead of tiling (worse) |
| `ORNITH_OTRANS` | off | contract `o` along the wrong axis (worse) |
| `ORNITH_TRACE` | off | per-layer `max|x|` trace to stderr |

Only source-verified change kept on by default this round: MoE renormalisation
denominator clamp `6.103515625e-05` (was 1e-14) -- section 3.6.

Status of the five cases at n=8 (base, after the clamp fix): c1 div 2 / 3.16e-1,
c2 8/8 / 4.67e-1, c3 8/8 / 2.47e-1, c4 8/8 / 2.58e-1, c5 div 1 / 6.63e-1.
**Not all five pass.** The blocker is not a contract-level formula error -- all
seven checklist items are verified against llama.cpp source and are clean -- it
is the prefill-path / tensor-level noise described in section 4.

Build note: the Makefile's `CFLAGS` had no `-fopenmp`, so the engine was running
single-threaded at 2.67 s/token. Built with
`make CFLAGS='-O2 -g -std=c11 -fopenmp -Iinclude' LDFLAGS='-fopenmp'` it runs at
**635 ms/token and the output is bit-identical** (all parallel loops partition
outputs only, no reductions), which is what made this matrix affordable.

