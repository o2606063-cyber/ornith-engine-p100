# G59 RESULT -- attn.cu and deltanet.cu are split; behaviour is byte-identical

Date 2026-11-28 08:57-09:33 +08:00. Work tree `/home/yu/g59tree` (clone of
`/home/yu/orith-bench`, i.e. it carries G55 prefill + G52 load patch), logs
`/home/yu/g59/`. strata stayed stopped, `svc_restore.sh` NOT run, no P2P,
`-arch=sm_60` unchanged, `ORNITH_DUMP_DIR` exported ONLY for g1-g4 and pointed
at the read-only `/home/yu/ornith-dumps/g0` (mode 0555). Nothing outside the
four files below was touched: `matvec.cu`, `moe_fused.cu` arithmetic,
`kvcache.cu`, `g21_rsel.cuh`, `gemm_q4k.*`, `moe_batch.*`, packer are unmodified.

Stage A only. NO batched GEMM is wired in (that is Stage C), so "byte-identical"
is the right bar here and it is met.

## 1. What the split is

`attn.cu` -- one entry point became three, plus the original body kept intact
behind a switch:

| entry | steps | batchable? |
|---|---|---|
| `orn_attn_proj_qkv()` | B1 rmsnorm + B2/B3 wq/wk/wv GEMV + split_qgate + q norm + k norm | **yes** |
| `orn_attn_core()` | B8 iMRoPE + `orn_kv_append` + B9 scores/softmax/PV + B10 sigmoid gate | no (per token) |
| `orn_attn_proj_wo()` | B11 wo GEMV | **yes** |

The gate sits at the END of `core`, deliberately: that makes `proj_wo` a pure
GEMV of one M-row matrix, `[M][nhd] -> [M][n_embd]`.

`deltanet.cu` -- the same treatment:

| entry | steps | batchable? |
|---|---|---|
| `orn_dn_proj_qkv()` | A1 norm + A2 w_qkv + A3 w_gate + A5/A6 beta/alpha/gate | **yes** |
| `orn_dn_core()` | A7 conv1d+SiLU + A10 q/k norm + A12 state scan + A14 norm_gated | no (**the scan stays serial**) |
| `orn_dn_proj_out()` | A15 w_out | **yes** |

Switch: **`ORNITH_ATTN_SPLIT`, default 0** = the original monolithic body, byte
for byte. `=1` composes the three calls. One switch governs both TUs so a single
A/B covers attn and delta-net together. It is read once per process.

**The diff is additions only** (this is what "the maths is not one character
different" means mechanically):

```
attn.cu       +322 / -0
attn.cuh      + 15 / -0   (3 prototypes)
deltanet.cu   +142 / -0
deltanet.cuh  + 10 / -0   (3 prototypes)
```

No existing line was edited or deleted in any of the four files. Two lines did
get touched during the edit and were restored byte-exactly from the originals
before anything was installed: a `·` (U+00B7) in a `deltanet.cu` comment that an
ASCII-encoding round-trip had turned into `?`, and the single stray CR at
`attn.cuh:134`. Both are comment/whitespace bytes; the `-0` above is the proof
they are back.

**The switch is proven live, not assumed.** A one-shot stderr marker prints on
first use:

```
S0.log (split=0):  G59_SPLIT|tu=deltanet|mode=0   G59_SPLIT|tu=attn|mode=0
S1.log (split=1):  G59_SPLIT|tu=deltanet|mode=1   G59_SPLIT|tu=attn|mode=1
```

Without it, an "identical" A/B cannot be told apart from a switch that never
fired -- which is exactly the trap this ticket exists to avoid.

## 2. Gate 1 -- split=0 vs split=1

### KV, full 86,835,200 B, not sampled

```
g59tree  (final binary)  KV_MEMCMP|status=EQUAL|bytes=86835200|md5=2f527fe798a92119eadc70dd6b0fd123
shared   (orith-bench)   SHARED_KV_MEMCMP|status=EQUAL|bytes=86835200|md5=2f527fe798a92119eadc70dd6b0fd123
shared vs the pre-G59 G58 dump   VS_G58|status=EQUAL|md5=2f527fe798a92119eadc70dd6b0fd123
```

The same md5 as G55 and G58 reported, so `=1` is byte-identical both to `=0`
*and* to the whole pre-G59 history.

### GEN32

```
GEN32|status=EQUAL|n=32|first_diff=-1|A0_8=[17,20,21,15,15,15,15,15]|B0_8=[17,20,21,15,15,15,15,15]
SHARED_GEN32|status=EQUAL|first_diff=-1|A0_8=[17,20,21,15,15,15,15,15]
```

### prefill tok/s

n=4096, 4 reps per mode, first rep dropped per the cold-start rule, median of
the last 3. `tok_s` is the whole run (includes the ~11.4 s weight load);
`wall_ms` is the prefill call.

| mode | reps 1-4 tok/s | median tok/s | median wall_ms |
|---|---|---|---|
| split=0 | 84.864 / 84.842 / 84.859 / 84.853 | **84.853** | 48268.4 |
| split=1 | 84.855 / 84.851 / 84.792 / 84.834 | **84.834** | 48282.3 |

Delta = **-0.022%**, i.e. 1/100th of the ±2.8% noise band. G58's baseline was
84.83, so nothing moved.

Per-token launch counts are IDENTICAL in both modes, which is the mechanical
reason the split is free:

```
split=0  n=4096: launch=3932160  reduce=327680  wire=10485760.0 KiB
split=1  n=4096: launch=3932160  reduce=327680  wire=10485760.0 KiB
(= 960 launches/token, 80 reductions/token, 2560 KiB/token)
split=0  n=512 : launch=491520   split=1 n=512: launch=491520
```

The 4.2x cold-start artefact did NOT reproduce (worst first-rep deviation
0.03% at n=4096), matching G58's finding. The one place a first-run effect did
show was gate 3a on the shared tree (see section 5).

n=512 for completeness: g59tree 95.675 (0) / 95.693 (1); shared 95.322 (0) /
95.431 (1) -- i.e. both inside the same +-0.2% scatter.

## 3. Gate 2 -- SASS_GUARD, unchanged

```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|q4k_ind<8,8> delta<=96 (tracked=2766)|instr=2826|delta=60|status=PASS
SASS_GUARD|q4k_ind<2,2> delta<=96 (tracked=348)|instr=414|delta=66|status=PASS
SASS_GUARD|q6k_ind<2,2> delta<=96 (tracked=396)|instr=396|delta=0|status=PASS
SASS_GUARD|summary|status=PASS
```

2766/5.402 and 3690/7.207 are the tracked pair and are untouched. Same on both
trees.

## 4. Gate 3 -- decode untouched

g59tree (split=0, i.e. the default path, exactly as decode runs today):

```
BARE 32 x3: gen_ids_equal=YES first_diff=-1, all three PASS
            tok_s 86.76 / 86.77 / 86.89  (whole-run, includes CPU reference)
wall x3:    11.1 / 11.1 / 11.2 ms  -> median 11.1 ms   (band 10.9-11.1)
            launch=960 gemv=242 reductions=80 wire=2560.0 KiB  (unchanged)
gen_ids (12): identical across all 3 runs
```

Shared tree, re-run after the GPU freed:

```
BARE 32 x3: gen_ids_equal=YES first_diff=-1, all three PASS
            tok_s 78.73 / 86.86 / 86.78  (rep 1 is the cold first-ever run:
            cpu_s=19.03 s vs 12.57 s, dropped per the rule)
wall x3:    11.1 / 11.2 / 11.1 ms  -> median 11.1 ms
            launch=960 gemv=242 reductions=80 wire=2560.0 KiB
gen_ids (12): identical across all 3 runs
```

Plus an independent check that the split path itself decodes correctly: BARE 32
with `ORNITH_ATTN_SPLIT=1`, twice, is `gen_ids_equal=YES first_diff=-1` against
the CPU reference, and its 32 ids are token-for-token identical to the split=0
run (`DEC_SPLIT_CMP|status=EQUAL`).

## 5. Gate 4 -- selftest sections

Each section its own process, `ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0` (0555):

```
SECTION|g1|pass=23|fail=0
SECTION|g2|pass=9|fail=2     (L07 1.268e-03, L11 1.065e-03 -- the two known
                              attn replay cases, i.e. the expected 9/11)
SECTION|g3|pass=7|fail=0     (single run, as the ticket requires)
SECTION|g4|pass=46|fail=0
```

Identical on g59tree and on the shared tree.

## 6. Landed in the shared tree

Process: src md5 assert -> shared-tree pre-md5 assert -> backup -> install ->
post-install md5 assert -> `make -f Makefile.g6 -j8` -> `--dry-run` -> real
end-to-end run on the shared tree.

```
PRE_MD5 (what /home/yu/orith-bench held, G58 state)      -> all OK
  attn.cu f1feea7c  attn.cuh 405ee1d1  deltanet.cu e49ff088  deltanet.cuh e71b540e

POST (installed = src, asserted byte for byte)           -> all OK
  attn.cu       3c8a06f2434c973d4af700e39b0b519d
  attn.cuh      9aae48a41f70eb548adb1d4a6bf47059
  deltanet.cu   9098c603436cc97030a39d234e9c4679
  deltanet.cuh  288a319c2a59c9391bc4364cd27927c2

backups: *.pre-G59 next to each file in engine/cuda/ (md5s above)
make rc=0
G6 DRY_RUN|status=PASS|card_bytes=10268711680|card_gib=9.563|pack_windows=15920|tensors_ok=1|gpu_touched=0
--prefill accepted, SH0.kv vs SH1.kv byte-identical, and equal to the G58 dump
```

## 7. Discipline notes

* **Segment costs are not serial costs.** `dense_ms`, `moe_ms`, `sync_ms`,
  `head_ms`, `align_ms` are printed above only because they come free with the
  line. At n=4096 `align_ms`=41,082.8 (split=0) / 41,059.2 (split=1) out of
  wall 48,268 / 48,282 ms -- that is HOST TIME WAITING ON THE DEVICE, the same
  non-causal quantity G55/G57 already burned themselves on. Nothing in this
  ticket is derived from it. The only causal numbers used are `wall_ms` (the
  prefill call) and the launch/byte counters, and the two modes agree on those.
* `tok_s` (whole run) and `wall_ms` (the call) are both reported and labelled.
* **A peer worker shared the two P100s during this ticket.** Ticket G63
  (`/home/yu/g63/exp.sh`, PID tree from sshd at 09:23:24) grabbed ~10 GB per
  card while my shared-tree gate-3 re-run was in flight, so that attempt failed
  with `cudaMalloc(9793.0 MiB) failed, free=5721.5 MiB` and produced three
  `GPU_FAIL` lines. It is NOT a code result and the process belongs to another
  ticket, so it was left alone, not killed. Every measurement this result relies
  on finished before 09:23:24 (timings 09:05:57-09:12:58, A/B 09:15:32-09:15:50,
  install end-to-end 09:21:26-09:21:44), and the re-run at 09:31-09:33 came
  after G63 released.
* No half-modified tree left behind: `g59tree` is built and complete, the shared
  tree is installed, rebuilt and re-verified.

## 8. What Stage C inherits

The seam is where the ticket wanted it, and it is row-addressable: `proj_qkv`
takes explicit `hn/qg/q/z/kb/vb` pointers and `proj_wo` takes `att/attn_out`, so
an M-row driver passes row offsets into an `[M][K]` matrix instead of the single
`ws->*` row used today. `core` stays one row at a time (G57: 17.2% of the time).

Still true and still the real work: `model_gpu2.cu` must lift the layer body out
of `g6_eval_token_int()` (40 layers INSIDE a per-token call) into the inverse
nesting -- `for L in 40: batched GEMM over all M rows; then the serial core over
M rows`. That driver, not the split, is Stage C. And the gate conflict of G58
section 6 must be settled first: a genuine M-row GEMM cannot keep the KV bytes
identical, so batch 1 gates on `GEN32 EQUAL` + `rel_l2(KV) < 1e-5`, not on the
byte compare that this ticket just met.

ASCII only, LF only.
