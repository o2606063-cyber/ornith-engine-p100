# G61 — `emb_gather` 1.39 ms vs 0.247 ms: the 6x is the page cache, not the copy

Worker G61. Pure CPU, read-only. No GPU run was started (G59 held both P100s
until 09:20; it has now exited -- GPU free). Nothing in the tree was modified.
Probes + logs in `/home/yu/g61/` (`g61_pages.py`, `g61_pages2.py`, `pages1.log`,
`pages2.log`). Source read at `engine/cuda/model_gpu2.cu` (Windows mirror md5 not
touched).

## 1. The 6x difference, and the conditions behind each number

Same code, same 1152 B, three eras: `0.885` (G11 account), `0.560 pinned /
0.533 pageable` (G30 dev), `0.247` (G45b avg), `1.395` (G46 grouped, = G53's
1.390/1.386/1.395). The tell is **the two cards inside one token**, same bytes,
same statement:

| log | emb_gather card0 | emb_gather card1 |
|---|---|---|
| `~/g45b/ta2.log:1698` (full ruler, ~800 markers) | **dev0 0.247 / host0 0.252** | **dev1 0.028 / host1 0.024** |
| `~/g46/ta_head.log:250` (4 markers) | **dev0 1.395 / host0 1.398** | **dev1 0.028 / host1 0.024** |
| first token only (`ta2.log:112`, `ta_head.log:35`) | **8.326** / **49.626** | 0.473 / 0.483 |

card1 is **identical to three decimals** in both logs. Only card0 moved, and its
first-token value moved by the same factor (8.33 -> 49.6 = 6.0x; 0.247 -> 1.395
= 5.6x). A queued-work / drain explanation cannot do that: G46 had 200x fewer
markers (host far more ahead) and got the *bigger* number. What scales both the
cold and the warm case by one constant is a **rate on the host side of the
card-0 copy**.

`g6_embed` runs card 0 first, then card 1, from the *same* `mmap` source
(`t->data + tok*rb`, `gguf.c:195`, `mmap PROT_READ MAP_PRIVATE`, no `MADV_*`, no
`mlock`). Card 0 is the process's **first touch of that token's row**; card 1
re-reads a page card 0 has just made resident. So card 0 pays a page fault,
card 1 does not -- and 0.028 ms is what the copy actually costs.

### Reproduced on the CPU, no GPU (`~/g61/pages1.log`, `pages2.log`)

token_embd.weight: `ne = [2048, 248320]`, Q4_K, row 1152 B, 286,064,640 B,
file offset 428,176,640. Random-row reads from the mmap:

| state | p50 | p99 | max | major faults | disk read (400 rows) |
|---|---|---|---|---|---|
| page not cached (first probe run) | **126.5 us** | 533 us | 561 us | **210** | **25.3 MB** |
| same rows, 2nd touch | 0.3 us | 0.5 us | 1.1 us | 0 | 0 |
| *fresh* rows, minutes later (pages now cached) | **1.7 us** | 3.1 us | 5.8 us | **0** | **0** |
| private replica of the whole table | 0.4 us | 0.8 us | 3.4 us | 0 | 0 |

Same file, same code, same page: **126 us or 1.7 us, 75x apart, minutes apart**,
and the only variable is page-cache residency. That is the 6x. (Box: 31.2 GiB
RAM, 25.0 GiB cache, 21.7 GB gguf, /home on nvme0n1p2.) The fault triggers
read-ahead, so 400 *random 1.1 KiB* reads pulled 25 MB off the SSD.

**Verdict on the conditions:** 0.247 ms = the row's page was in cache / the box
was quiet; 1.39 ms = it was not (or the I/O + fault path was contended); 0.028 ms
= the copy itself, when the source page is already resident. 0.885/0.560/0.533
are intermediate points on the same knob.

## 2. What the 1152 B is

One **token_embd row for one token, quantized**, not 5 prompt tokens x 2048 x 4 B:

* 2048 dims / QK_K(256) = 8 super-blocks; Q4_K block = 144 B (2 fp16 `d`/`dmin`
  + 12 B packed 6-bit scales + 128 B `qs`) -> **8 x 144 = 1152 B**, i.e.
  **288 float32-equivalents = 8 x 36**. 0.5625 B per value, not 4.
* Arithmetic checks against the file: 248320 x 1152 = **286,064,640 B**, exactly
  the token_embd tensor size in the gguf.
* Decode needs only the *new* token's row. Prompt tokens are embedded on the
  prefill path, one call each; that is a different loop and not this 12 %.
* It is an *index/row* copy (one row for both cards, `model_gpu2.cu:2969-2976`,
  calls at `:3000` Q4_K/Q6_K and `:3005` F32), followed by an on-device
  dequantize (`:3002-3003`) so both cards get a bit-identical residual stream
  with zero cross-card traffic.

## 3. What the 1.39 ms actually is

**A major page fault on the source row, inside the blocking copy** -- not copy
latency, not `cudaSetDevice`, not barrier drain.

* Not copy latency: card 1 does the identical `cudaMemcpy` of the identical
  1152 B in **0.028 ms**, in both runs.
* Not a drain: `host span == dev span` is *expected* here and proves nothing
  about overlap. `ta_begin`/`ta_end` (`:3761-3787`) bracket a call in which the
  host blocks; the stream is empty on both sides (G31-A's `token_align` drains
  both cards at the end of every token), so `ta_e` is enqueued only after the
  host returns -- the device gap is *forced* to equal the host stall. `starv0 =
  0.003` says the same thing from the other side. `host0 == dev0` is evidence
  that the cost is **inside the call on the host**, which is where a fault is.
* Not the device switch: the switch is `cudaSetDevice` + one event record;
  `g6_token_align` does the same two switches every token for ~0 cost, and the
  hypothesis cannot produce card0/card1 = 9x on the same statement.
* Not cold start: the cold-start effect is the *same mechanism* (first touch of
  a much larger footprint) -- 8.3/49.6 ms is its cold instance, and its ratio to
  steady state is the same 6x.
* **The G29 result is the prediction of this theory**: staging the row in a
  pinned buffer still executes `memcpy(dc->h_emb_pin, src, nb)` (`:2972`) from
  the same cold mmap page, so it must show zero gain -- and G30 measured
  0.560 vs 0.533 (+5.1 %, noise).

## 4. Is the blocking copy load-bearing? Yes -- and it stays

The G28 finding stands and this result does not weaken it: the blocking copy is
the only per-token point that pins the two timelines together, and removing it
deadlocked G7's `rseq` rendezvous (`:2900-2933`). **Nothing below removes,
moves, reorders or makes-async that copy.** Only its *source* changes, so the
barrier semantics and the imposed timeline are identical by construction and the
G28 failure mode cannot recur.

## 5. The fix, the expected gain, the risk

**Fix (source residency, one place, ~15 lines):** in `orn_gpu2_open`, copy the
whole token_embd table once into a process-private, pre-faulted buffer
(`malloc(te->nbytes)` + one `memcpy`; measured **114 ms** for 272.8 MiB, or
17 ms warm), free it in `orn_gpu2_close`, and in `g6_embed` use
`h_emb_all + (size_t)tok * rb` as `src`. The blocking `cudaMemcpy` at `:3000`/
`:3005` is otherwise untouched. `ORNITH_EMB_PINNED` (G29) can then stack on top
(0.3 us host copy into one pinned row) or be dropped.

* Expected: card0's emb_gather 1.39 -> ~0.03 ms (**-1.36 ms/token**; 0.247 ->
  0.03 in the G45b state). At today's 10.9-11.1 ms wall that is 9.6-9.8 ms =
  **102-104 tok/s**, i.e. more than target 1's missing 0.9-1.1 ms.
* Risk: +286 MB resident (page cache is at 25.0/31.2 GiB, swap 24 GB in use 1).
  Watch `si/so`; if it thrashes, use `cudaHostAlloc` (pinned, non-swappable)
  instead of `malloc` -- both are one-time costs. A 286 MB pinned allocation is
  the only real risk and needs one A/B on VSZ/`free`.
* Second-order: the same 114 ms one-time touch also removes the cold-start
  component of these numbers, which the model table is otherwise paying lazily.

## 6. The experiment that separates the two readings (15 min, GPU now free)

Do this before committing the 286 MB:

**Probe (no CUDA change):** in `g6_embed`, before `ta_begin(g, c, TA_EMB)`, do a
`volatile` read of the row (`for (i=0;i<rb;i+=64) sink += row[i];`), i.e. fault
the page *outside* the measured window. Gated by `ORNITH_G61_EMB_TOUCH`, default
off, no other edit.

| outcome | reading |
|---|---|
| emb_gather drops to ~0.03 ms **and wall unchanged (10.9-11.1)** | the 1.39 ms was never on the critical path -- *attribution illusion*, do not build the replica |
| emb_gather drops **and wall drops ~1.3 ms** | real cost, additive; build the replica (s.5) |
| emb_gather unchanged | fault is not the mechanism; re-open the `cudaSetDevice`/context-switch line |

Run BARE 32 x3 (steady wall is the number; first run of a fresh process is 4x
slow -- G57), `--time-account=2` in one of them to read the segment. This single
probe also **kills the device-switch hypothesis** (the switches stay in place)
and is the discipline's "turn it off -- does the wall move?" asked of this
segment, which is exactly what `head_ms`/`starv`/`align_ms` failed to ask today.

## 7. Discipline

Pure CPU, read-only: no build, no source line touched, no model weights
downloaded, `ORNITH_DUMP_DIR` never exported, nothing killed. Probes only
`pread`/`mmap(PROT_READ)` the gguf and read `/proc`; the 286 MB they pulled into
page cache was already in cache on the second run (`majflt=0`, `disk=0`).
G59 finished on its own at ~09:20 (GPU 24/4/4 MiB, no compute apps); no run was
started afterwards.
