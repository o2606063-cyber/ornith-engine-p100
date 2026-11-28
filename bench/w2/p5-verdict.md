# P5 verdict -- official 512-token parity gate (c2, c3) under contract sec.8

Date: 2026-11-26 23:34 .. 2026-11-27 00:22 (+08:00)
Oracle: llama-server 0.4.1-dev, same gguf (/home/yu/models/ornith35b/ornith-q4.gguf),
        -ngl 0 -c 4096 -t 8 -b 2 -ub 1  (AR prefill path; -b 1 crashes at load)
Engine: ./bin/ornith-run --parity-all (CPU fp32, OMP)
Ports:  8110 only. 8080/strata untouched (200 before and after). No sudo.

## Artifacts

| file | what |
|---|---|
| golden-ar-512.jsonl | oracle AR golden, c2 + c3, 512 steps each, top-5 log-softmax every step |
| golden-ar-512.meta.json | build, ngl, batch/ubatch, prefill_path=AR, timings |
| o-c2.jsonl / o-c3.jsonl | our engine, 512 gen tokens, 512 recorded steps |
| golden-chunk-c2-512.jsonl | llama.cpp with DEFAULT chunked prefill, c2, 512 steps (noise-floor probe) |

## Result per contract sec.8.3

| case | matched/total | tie_positions (<0.05) | tie_ratio | first_div | pre_dev_nats | verdict |
|---|---|---|---|---|---|---|
| c2 | 159/512 | 0 | 0.00% | 159 | 1.70 | **FAIL** |
| c3 | 512/512 | 1 | 0.20% | none | 3.42 | **PASS** |

c3 is a full 512-token token-exact match: the whole AR forward path (RMSNorm, RoPE,
attention, delta-net, MoE routing, dequant, lm_head) reproduces llama.cpp's AR path
end to end on a meaningless random-token prompt.

## c2 first divergence (gen index 159, pos 164, predicted token 160 of 512)

    oracle top5: 697:-2.031187  44456:-2.210861  24663:-2.312205  6406:-2.825821  16833:-2.868008
    ours   top5: 24663:-2.015489  44456:-2.041482  697:-2.099986  52066:-2.611249  16833:-2.942994

oracle margin at that position: 0.1797 nats -> just outside the 0.05 tie band,
so by the literal sec.8.3 rule this is a FAIL, not a tie-flip.

## Decisive control: llama.cpp against ITSELF at 512 tokens (c2)

Same model, same binary, AR golden vs default chunked prefill:

    matched=159/512  first_div=159  tie_positions=0  pre_dev_nats=1.736  verdict FAIL

Same position, same flip, `697 -> 24663`, same two candidate ids as our engine.
So the c2 divergence is a property of that position under the measured numerical
noise, not of our implementation.

Residual scale (max |dlogprob| over shared top-5 ids, pre-divergence window):

| side | first-8-step max | window median | window p90 | window max |
|---|---|---|---|---|
| ours vs oracle, c2 | 0.296 | 0.312 | 0.761 | 1.696 |
| llama.cpp vs itself, c2 | 0.386 | 0.330 | 0.678 | 1.736 |
| ours vs oracle, c3 | 0.560 | 0.368 | 0.856 | 3.419 |

Our residual is at or slightly below llama.cpp's own cross-path residual on the same
case, i.e. inside the sec.8.1 noise floor over the whole 512-token window, not just
at the head.

## Margin distribution (oracle top1 - top2, nats, 512 positions)

| case | min | p10 | median | p90 | max | <0.05 | <0.10 | <0.18 | <0.50 |
|---|---|---|---|---|---|---|---|---|---|
| c2 | 0.0694 | 1.84 | 8.46 | 10.52 | 14.88 | 0 | 3 | 4 | 12 |
| c3 | 0.0374 | 7.14 | 9.23 | 10.40 | 11.27 | 1 | 1 | 1 | 4 |

Both cases are sharply peaked (median margin ~8.5-9.2 nats), which is what makes them
usable gate cases. But the tightest positions in c2 are 0.07 nats and the flip landed
on 0.18 -- the 4th-tightest of 512.

## Reading

* The gate as written (tie band 0.05 nats) cannot discriminate at the current residual
  level: our typical per-id residual is 0.3-0.4 nats, 6-8x the tie band, so any position
  with margin below ~0.4 nats can flip. c2 has 12 such positions, and llama.cpp flips at
  the same one on its own.
* The tie band should be sized against the measured residual (sec.8.1/8.2 logic applied
  consistently), or the gate should be stated per-case on sharp cases only. That is a
  contract change for the Router, NOT something this run may do: the numbers above are
  reported as-is and c2 stands as FAIL.
* No implementation change is indicated by these numbers: c3 is 512/512 exact, and the
  c2 flip is reproduced by llama.cpp against itself at the same token.

## Reproduce

    cd /home/yu/orith-bench/w2 && bash p5_golden.sh              # oracle c2+c3, AR, 512
    cd /home/yu/orith-bench/engine
    ./bin/ornith-run <gguf> --ids 727,73111,7,77,1590 --n-predict 512 \
        --parity-out /tmp/o-c2.jsonl --case c2 --parity-all --ignore-eos
    ./bin/ornith-run <gguf> --ids <c3 ids, see golden prompt_ids> --n-predict 512 \
        --parity-out /tmp/o-c3.jsonl --case c3 --parity-all --ignore-eos
    python3 tests/parity_compare.py /home/yu/orith-bench/w2/golden-ar-512.jsonl \
        /tmp/o-c2.jsonl --case c2 --summary
    python3 tests/p5_margin_profile.py <oracle.jsonl> <ours.jsonl> [case ...]
