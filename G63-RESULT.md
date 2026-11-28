# G63 -- the emb_gather 1.36 ms is PAGE-FAULT cost with ZERO wall value (verdict: illusion)

Worker G63, 2026-11-28 09:21-09:31 (+08:00). Private tree `/home/yu/g63tree`
(clone of the shared tree), logs `/home/yu/g63/`, GPU free for the whole window
(24/4/4 MiB, no compute apps). **Nothing was installed in the shared tree.**
The 286 MB replica was NOT built -- the judgement rule said not to.

## 1. The experiment (G61 s.6, done exactly as specified)

One gated probe, default OFF, `model_gpu2.cu` only (+36 lines, `feba7fd1` ->
`c6ecab06`): before `ta_begin(g, c, TA_EMB)`, a `volatile` byte-per-64B read of
the row (`g6_emb_touch_row()`). No CUDA call added, moved or changed, no buffer,
no arithmetic, no barrier touched; the read's value is discarded.

Two states were measured, because the segment turns out to be a *knob*, not a
constant (G61 already saw 0.247 / 0.533 / 0.560 / 0.885 / 1.395 for the same
statement):

* **warm** = as found (page cache 26.5 GiB, gguf resident).
* **cold** = `posix_fadvise(DONTNEED)` on the token_embd range only
  (`off=428176640 +286064640`), re-applied before every run; verified with
  `pread` on random rows: **p50 145-407 us, 12/12 rows > 50 us**.

### 1.1 Numbers

| state | probe | TA_EMB dev0 / dev1 (ms) | clean BARE-32 last-step wall |
|---|---|---|---|
| warm | OFF | **0.553** / 0.044 | 11.1, 11.1, 11.1  (3 runs) |
| warm | ON  | **0.534** / 0.045 | 11.1, 11.1, 11.1  (3 runs) |
| cold | OFF | **2.624** / 0.046 | 11.1, 11.1, 11.1  (3 runs) |
| cold | ON  | **0.553** / 0.046 | 11.1, 11.1       (2 runs) |

`ms_per_token` from the same runs: warm OFF 12.04/11.52/11.52, warm ON
11.85/11.49/11.81, cold OFF/ON aggregate `gpu_s` **identical** (0.20 s / 0.23 s
in both modes, same rep-to-rep pattern).

### 1.2 Judgement (the rule in the ticket, applied literally)

**Cold, fault present: 2.624 ms. Cold, fault removed by prefetch: 0.553 ms.
Delta of the segment = -2.07 ms/token. Delta of the clean wall = 0.0 ms.**

* The page-fault mechanism is CONFIRMED: the probe provably takes a real major
  fault out of the measured window (2.624 -> 0.553) and out of the process.
* The wall is UNMOVED: 11.1 ms in 7 clean runs spanning a 2.07 ms/token
  difference in the segment, plus the same aggregate `gpu_s`.
* **=> ILLUSION. The 1.36 ms (and today's 2.62 ms) is not on the critical path.
  No replica, no `cudaHostAlloc`, no code change.**
* Independent corroboration inside the instrumented regime: warm TA wall 16.315
  (OFF) vs 16.330 (ON); cold TA wall 18.897 (OFF, fault) vs 18.479 (ON, no
  fault) -- removing 2.07 ms of segment bought **0.42 ms** of wall, i.e. ~80 %
  of even the instrumented cost is not serial. (`--time-account` inflates the
  token by ~5 ms, which is precisely why G11 says never to read throughput from
  it.)

### 1.3 Why the clean cold runs really did fault (the check that makes it solid)

After a clean cold run, random token_embd rows were still cold -- `pread` p50
**145 us**, 12/12 > 50 us -- so the run does not pre-warm the table: the 17 rows
it used were faulted *inside* it. The 2.6 ms/token was paid and did not reach the
wall. (The loader's 31,620 window reads never touch token_embd, as G61 said.)

## 2. Consequence for the ticket that started this

The 286 MB "resident replica" (G61 s.5) is **dead**: its entire expected gain was
the -1.36 ms that this run shows buys 0.0 ms of wall. G29's zero gain and this
result now have the same explanation, one level deeper than G61's reading: the
page fault is real, but the window it lands in is not the critical path.

## 3. Gates (private tree, probe default OFF)

```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|summary|status=PASS
SECTION|g1|pass=23|fail=0     SECTION|g2|pass=9|fail=2 (L07 1.268e-03, L11 1.065e-03)
SECTION|g3|pass=7|fail=0      SECTION|g4|pass=46|fail=0
BARE 32 (clean): gen_ids_equal=YES, 6/6 runs, ids identical
```
`ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0` was exported only for the g1-g4
selftest (read-only dump dir, nothing written).

## 4. Tree state / environment notes for the next worker

* Shared tree untouched by me: `model_gpu2.cu` = `feba7fd10254c2b2e489595321ee232b`
  (private = `c6ecab068124654cd8ef87d2130bfcd7`, the +36-line probe).
  `attn.cu` = `3c8a06f2...`, `deltanet.cu` = `9098c603...` in BOTH (G59's
  install; I never touched them).
* G59 was still finishing when this ticket started: it installed the
  attn/deltanet split into the shared tree at 09:21:08-09:21:44 and re-verified
  there (KV EQUAL `2f527fe7`, GEN32 EQUAL). My clone was taken at **09:21:56**,
  i.e. after that install, so the baseline above is the post-G59 shared tree.
* At **09:29:57** a sibling process (`60_sh_gate3.sh`, shared tree, BARE 32)
  started its own GPU run. All G63 measurements finished at 09:29:31 -- the
  window was clean.
* Page cache left as found: the evicted 286,064,640 B range was read back
  sequentially (0.17 s) and re-verified hot (`pread` p50 **1.0 us**, 0/12 slow).
* Memory: MemFree 4.3 GiB, Cached 26.5 GiB, SwapCached 277 MiB. GPU free at
  hand-off time except the sibling run above.

ASCII only, LF only.
