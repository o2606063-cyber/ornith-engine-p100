# P4 verdict -- is the residual 0.12 nats a prefill-path artifact?

Worker: ornith-engine P4. Date: 2026-11-26. Ports: 8110 only; 8080/strata untouched.

## 1. Did -b 1 -ub 1 take effect?

`-b 1` is IMPOSSIBLE for llama-server, not merely clamped. With `-b 1` the server
aborts during load_model:

    205: llama_context: n_batch  = 1
    206: llama_context: n_ubatch = 1
    src/llama-context.cpp:1734: GGML_ASSERT(n_tokens_all <= cparams.n_batch) failed
    backtrace: common_context_can_seq_rm -> load_model

`common_context_can_seq_rm()` (common/common.cpp:1583) unconditionally decodes a
**2-token** probe batch, so any n_batch < 2 kills the server at startup.

Workaround used: `-b 2 -ub 1` (log lines 205/206: `n_batch = 2`, `n_ubatch = 1`,
`n_ctx = 4096`). n_ubatch is the knob that decides whether the delta-net sees one
token (AR) or a batch (chunked).

Behavioural proof that per-token evaluation is real (c4, 128-token prompt):

    batched golden : 8.65 tok/s prompt eval (115.7 ms/token)
    -ub 1 golden   : 2.77 tok/s prompt eval (361 ms/token)   ~3.1x slower

New golden: `bench/w2/golden-ar-n8.jsonl` (+ .meta.json). Old smoke golden untouched.
Logs: llama-server-ar-b1ub1.log (crash), llama-server-ar-ub1.log (real run).

## 2. Parity tables (limit 8, parity_compare.py --summary)

BEFORE = ours vs llama.cpp batched golden. AFTER = ours vs llama.cpp AR golden.
REF    = llama.cpp-batched golden vs llama.cpp-AR golden (oracle self-control),
         i.e. how far llama.cpp is from ITSELF across the two prefill paths.

| case | BEFORE first_div / nats / rel | AFTER first_div / nats / rel | REF first_div / nats / rel |
|------|-------------------------------|------------------------------|----------------------------|
| c1   | 2 / 3.15e-1 / 9.93e-2         | 3 / 2.24e-1 / 1.57e-1        | 2 / 2.81e-1 / 1.32e-1      |
| c2   | none (8/8) / 4.66e-1 / 6.68e-2| none (8/8) / 2.96e-1 / 8.79e-2| none (8/8) / 3.86e-1 / 7.55e-2 |
| c3   | none (8/8) / 2.47e-1 / 1.48e-1| none (8/8) / 5.60e-1 / 2.95e-1| none (8/8) / 6.52e-1 / 2.89e-1 |
| c4   | none (8/8) / 2.58e-1 / 6.23e-2| 0 (0/8) / 1.48e-1 / 2.18e-2   | 0 (0/8) / 2.44e-1 / 3.72e-2|
| c5   | 1 (1/8) / 6.63e-1 / 3.73e-1   | 1 (1/8) / 2.20e0 / 4.87e-1   | none (8/8) / 2.07e0 / 1.03e0|

## 3. Verdict

Not collapsed. The AR oracle changes nothing structurally: c1 improves only
3.15e-1 -> 2.24e-1 (not <1e-2), c3 and c5 get WORSE, c4 goes 8/8 -> 0/8.
Prefill path is NOT the cause of the residual.

REF is the load bearing number: llama.cpp disagrees with itself by 0.24-2.07 nats
with first_div 2 and 0. Our residual against either golden is the same size or
smaller. The residual is a property of the reference implementation's summation
order, not of our prefill.

## 4. Q6_K / Q4_K dequant bit-exactness (tests/q6x.c, bin/q6x)

Compares `ornith_dequant_row` with llama.cpp's own `ggml_get_type_traits(t)->to_float`
on identical raw gguf bytes. 10 rows / 5 tensors: 0 mismatched values, max_ulp = 0,
max_abs = 0.000e+00.

    output.weight (Q6_K)          rows 0, 11751, 100000, 248319 : 0/2048 bad
    blk.0.attn_qkv.weight (Q6_K)  rows 0, 5000                   : 0/2048 bad
    blk.0.ffn_down_exps (Q6_K)    rows 0, 143360                 : 0/512  bad
    blk.3.attn_q.weight (Q4_K)    row 0                          : 0/2048 bad
    blk.20.ffn_up_exps (Q4_K)     row 1234                       : 0/2048 bad

Dequant is eliminated as a source; not a 1-ulp scale issue.

## 5. Consequences for the gates

The L2 gate at rel 1e-3 vs a llama.cpp golden is not attainable: llama.cpp does not
pass it against itself (7.5e-2 ... 1.03e0). Greedy token equality is a fair
discriminator only where the distribution is peaked; on flat cases (c4 top-1
logprob -6.55) a 0.1 nat shift flips the argmax.
