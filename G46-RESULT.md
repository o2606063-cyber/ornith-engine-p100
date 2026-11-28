# G46 -- a trusting-attribution table from GROUPED sampling, and the 960-launch verdict: (a)

Worker G46. Host debian/192.168.50.127, project /home/yu/orith-bench.
One maintenance window: 03:59:17 -> restore (`WINDOW=OPEN`, md5s unchanged, no
source line touched). Logs in `~/g46/`. Production 8080 back to **200**.

## 1. TL;DR

| # | result |
|---|---|
| task 2 | **960 launches of an EMPTY kernel on an idle P100 = 1.79 ms** (1.86 us/launch), host enqueue 0.68 ms. So `960 x 14.7 us = 14.1 ms` was never launch cost: it is `busy/launches`. **Verdict (a): launches are not the binding constraint.** |
| task 1 | four groups, one run each, `dev` per token per card: attn 3.99/3.82, moe ~6.07/5.80, reduce+resid+norm 2.98/3.25, head+emb+sample 2.41/1.04. Each run closes on its own wall to **0.05 %**. |
| the ruler | the overhead is a **fixed 3.3-3.6 ms/token regardless of the event count** (45 markers -> 3.575, 65 -> 3.592, 50 -> 3.609, 4 -> 3.271; G45b's 800-marker run -> 4.296). It is NOT the event records: ~1 us/marker. It is the loss of host-ahead pipelining, and it lands in `unmeasured`, not in `dev`. |

## 2. Task 2 -- the empty-kernel verdict: (a)

`~/g46/bin/g46_launch` (`g46_launch.cu`, sm_60): 960 launches of an empty
`<<<grid,1>>>` kernel back to back on one card, 21 reps, median:

| card | grid | device span (event e0..e1) | per launch | host enqueue | per launch |
|---|---|---|---|---|---|
| 1 | 1 | **1.789 ms** | 1.86 us | 0.68 ms | 0.71 us |
| 1 | 8 | 1.785 ms | 1.86 us | 0.68 ms | 0.71 us |
| 2 | 1 | 1.790 ms | 1.86 us | 0.68 ms | 0.71 us |
| 2 | 8 | 1.788 ms | 1.86 us | 0.68 ms | 0.71 us |

(min over reps 1.784 ms / 1.86 us; grid shape and card make no difference.)

- 960 launches therefore cost **1.8 ms of an 11.5 ms token**, not 14.1 ms. The
  quoted 14.7 us/launch is `busy 14.1 / 960`, i.e. real kernel time per launch,
  exactly as suspected.
- The host can submit at **0.71 us/launch** (960 in 0.68 ms), so host submit was
  never the limit either. `token_align`'s 9.7 ms host span is the two-card
  rendezvous, not issuing.
- **Ceiling for the "cut launches" road: <= 1.8 ms (15 % of wall)**, and even that
  is partly overlapped. It cannot be the 100 tok/s road on its own.
- Task 3 (`grid.y` half-idle) is therefore NOT triggered: it is a launch-count /
  tail-imbalance question, not a wall-binding one.

## 3. Task 1 -- the four groups (grouped sampling, one group per run)

Method: the G31-H filter was already in the tree and needed **no code change**:
`ORNITH_TA_GROUP=<substr>[,..]` selects which segments record events, and
`ORNITH_TA_EVERY=<n>` strides layer-scoped segments. Runs are `--time-account=2`
on the standard 5+32 BARE prompt, `--gpu-only` off, `ORNITH_TA_CLEANWALL=11.5`
so the printed `overhead_ms` is measured against the number the ticket quotes.

| run | mask | stride | markers/card/tok | instrumented wall | **overhead_ms** |
|---|---|---|---|---|---|
| ta_attn | `attn` | 1 | 45 | 15.075 | **3.575** |
| ta_moe | `moe` | 8 | 65 | 15.092 | **3.592** |
| ta_red | `reduce,resid,norm_pre,norm_post` | 4 | 50 | 15.109 | **3.609** |
| ta_head | `lm_head,sample,emb,final_norm` | 1 | 4 | 14.771 | **3.271** |

(The five token-scoped anchors emb/final_norm/lm_head/sample/token_align are
always recorded by `ta_want()`, so every run carries them; they are excluded
from the group sums below and listed separately.)

| group | card0 ms/tok | card1 ms/tok | share of the four |
|---|---|---|---|
| **1 attn** (incl. delta-net) | 3.991 | 3.824 | 26 % |
| **2 moe** (route+zero+dispatch+x_*+shared) | **6.07** | **5.80** | 41 % |
| **3 reduce+resid+norm_pre+norm_post** | 2.980 | 3.248 | 21 % |
| **4 lm_head+emb+sample+final_norm** | 2.413 | 1.037 | 12 % |
| sum | 15.45 | 13.91 | |
| anchors only (emb/lm_head/sample/fnorm/talign) | 2.453 | 1.061 | |

Closure, per run (what the code checks): `pre + measured + unmeasured + post =
wall`, diff **-0.006 .. -0.008 ms (< 0.05 %)**, `check=OK(<5%)` on both cards in
all four runs. Sum of the four groups against the clean wall (11.4 ms this
window): **134 % / 121 %** of the wall -- i.e. the four groups account for
*everything and then some*: the ~2.4-4.0 ms excess is the pipelining that the
ruler removes, because each group is timed with an empty queue in front of it.
There is no unattributed residue; the four groups are the whole token.

### Is `dev` trustworthy? Yes, to ~1 us/event.

Every segment reproduces G45b's FULL-instrumentation value (4.296 ms overhead,
~800 markers/card) to within 1-3 %:

| segment | G45b (full) c0/c1 | **G46 (grouped)** | |
|---|---|---|---|
| attn | 3.908 / 3.812 | 3.991 / 3.824 | +2 % |
| reduce | 2.105 / 2.381 | 2.152 / 2.432 | +2 % |
| resid | 0.396 | 0.400 / 0.408 | +1 % |
| norm_post | 0.421 | 0.428 / 0.408 | +1 % |
| lm_head | 0.845 / 0.840 | 0.848 / 0.841 | +0 % |
| sample | 0.158 | 0.159 / 0.158 | +0 % |
| moe_x_down | 0.960 / 0.898 | 0.944 / 0.856 | -3 % |

So the fear that "every `dev` is an upper bound" is now **bounded**: the
per-marker cost is ~1 us, and with a 45-65 marker mask the bias is <= 0.07 ms.
The 3.5 ms of ruler does not enter `dev` at all; it enters `unmeasured`
(idle_pct rises 12 % -> 57-87 %). **The dev table is usable; the instrumented
wall is not.**

### The one number that is NOT usable

`ta_moe` card0 x_gate: `dev0 = 1.744` over 5 sampled layers, i.e. **13.95**
extrapolated by the x8 stride, against `med = 0.025` per call and card1's
`0.127 -> 1.016`. One stall sample multiplied by 8 is garbage; the card0 MoE
total above uses the median-based 1.00 ms for that one segment instead
(6.07 = 5.07 + 1.00). Card1 needs no correction. Lesson: **stride sampling is
only safe on segments with a tight spread**, which is exactly why the G31-H
spread column exists.

## 4. Two findings the table produced

1. **`emb_gather` blocks card0's stream for 1.39 ms every token** (dev0 =
   1.390 / 1.386 / 1.395 in three independent runs, host0 == dev0, `G29_EMB|
   pinned=0|src=pageable`), and card1's whole timeline starts 1.39 ms late
   (`pre1 = 1.39`) because of it. That is **12 % of the wall in a serialized
   prologue**. G45b measured 0.247 for the same segment, which is why this is a
   lead and not a conclusion -- worth one window of its own.
2. **MoE is 41 % of the four groups (~5.8-6.1 ms/card/token)**, and it is *not*
   bandwidth bound (137-202 GB/s of a 243 GB/s line, G45b). `moe_route_topk`
   alone is 1.24/1.13 ms and `moe_shexp` 0.81/0.78 -- both are per-layer fixups
   with tiny kernels, i.e. launch/latency shaped, not byte shaped.

## 5. Gates and hygiene

- `SASS_GUARD|summary|status=PASS`, q4k **2766 / 5.402**, q6k **3690 / 7.207**,
  q4k_ind 2826 (delta 60), q6k_ind 396 (delta 0) -- checked before the window
  and unchanged, because **no source file was modified**: md5 of `model_gpu2.cu`,
  `attn.cu`, `matvec.cu`, `moe_fused.cu`, `deltanet.cu`, `kvcache.cu`,
  `g21_rsel.cuh` recorded in `~/g46/md5_pre.txt`.
- BARE 32 token: **EQUAL in all five runs** (ta_attn, ta_moe, ta_red, ta_head,
  bare_clean) against the reference id string.
- `bare_clean`: steady **wall = 11.4 ms**, G6 **tok_s = 67.2** (whole round:
  first token + cold start included, so it is NOT the steady-state number).

| gate | result |
|---|---|
| g1 | **23/23** |
| g2 | **9/11** -- `attn_L07` kv16 1.268e-03, `attn_L11` kv16 1.065e-03 (the two known fp16-KV items, values unchanged vs G44) |
| g4 | **46/46** |

`VERIFY|RESULT=PASS|204 files, md5 204/204` on the 0555 g0 dump (read only).

Window hygiene: `WINDOW=OPEN` at 03:59:17, `WINDOW=CLOSED  all three signals
hold` at 04:33:54, `prod=200` + `loaded` + listener on :8080 + GPU1 15406 MiB.
Every process was killed BY PID (`pgrep -f 'ornith-gpu2 /home/yu/models'`), never
with `pkill -f ornith-gpu2`. No `ORNITH_DUMP_DIR` was exported for a run that
writes a dump (`env -u ORNITH_DUMP_DIR` everywhere; only the guarded selftest
wrapper saw it). Scripts ASCII + LF. No weights downloaded.

## 6. What this changes for the 80 -> 100 tok/s road

1. **Stop counting launches.** 960 empties = 1.8 ms; the ceiling for any
   launch-count work is 15 % of wall and most of it is overlapped. Tasks 2 and 3
   of this ticket are closed as (a) / not-triggered.
2. **MoE is the biggest real block (41 %, ~6 ms/card)** -- and its two biggest
   pieces (`route_topk` 1.24, `shexp` 0.81) are per-layer fixup kernels, not the
   expert GEMVs. The expert GEMVs together are x_gate 1.02 + x_down 0.90.
3. **`emb_gather` 1.39 ms on card0 + a 1.39 ms late start on card1** is a
   serialized prologue worth 12 % of wall if it is real -- one window decides.
4. Nothing else in the token is unattributed: attn + moe + reduce/norm + head
   is the whole 11.4 ms (and 20-30 % more, in isolated time).
