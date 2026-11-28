# G48-RESULT — fold `route_topk` into `route_mv` (one launch instead of two)

Date 2026-11-28 06:14-07:05 +08:00.  Cards: 2 x Tesla P100-PCIE-16GB (sm_60), CUDA_VISIBLE_DEVICES=1,2.
Binary: `engine/cuda/bin/ornith-gpu2` rebuilt from the tree below.  All logs in `/home/yu/g48/`.

## What was built

`moe.cu` gained two fused kernels that produce the 256 router logits **and** the top-k
inside ONE launch, and `model_gpu2.cu` gained the if/else that selects them.  Both are
gated by `ORNITH_ROUTE_FUSE`; **unset/0 is the default and is the pre-G48 two-launch path,
byte for byte** (same two statements, same order, same TA windows).

| mode | kernel | GEMV shape | top-k runs |
|---|---|---|---|
| `ORNITH_ROUTE_FUSE=0` (default) | `orn_matvec_f32` + `route_topk_kernel_par` | 256 blocks x 8 warps | own launch |
| `ORNITH_ROUTE_FUSE=1` | `route_mv_topk_fused1_kernel` | **1 block** x 1024 thr (4 rows in flight, 8 warps/row) | same block, after `__syncthreads()` |
| `ORNITH_ROUTE_FUSE=2` | `route_mv_topk_fused2_kernel` | **256 blocks** x 288 thr, unchanged per-row split | the block that takes the last arrival ticket |

Why the GEMV is bit-identical in both: the per-row reduction is restated verbatim from
`f32_matvec_sk_kernel<WPB=8>` (warp `cw` owns float4 chunk `cw*per`, lane `l` adds
`i0+l, i0+l+32`, 32-lane `shfl_down` tree, then the same 8-way tree over the warp partials).
`route_topk_kernel_par`'s body was lifted into `topk_par_body()` so the fused kernels run
**the same statements** (the par kernel is now a thin wrapper over it, same launch config,
same shared-memory layout, same bits).  `s`/`sinv` are still computed by one warp in the
original order; the tie-break is still `p > bv || (p == bv && lower id)`.

## Gate results

| # | gate | result |
|---|---|---|
| 1 | `SASS_GUARD` | **PASS** — `q4k_matvec_r<8,8>` 2766 / k 5.402, `q6k_matvec_r<8,8>` 3690 / k 7.207 (unchanged); ind deltas 60/66/0 PASS. `matvec.cu` md5 unchanged. |
| 2a | `idx`/`wsel` 逐字节 | **EQUAL** — `ORNITH_G47_ROUTEDUMP` under `ORNITH_ROUTE_FUSE=2`: 2880 lines / 309308 B / md5 `a9af81fd2a1afa4a9f22bfbf54cb7d96` — `cmp` EQUAL against the G47 golden `/home/yu/g47/idx_new.txt` (same md5). Both cards, every layer, every token. |
| 2b | 12 例构造用例 | **PASS** — `bin/g48-topk-selftest` (new 3-line driver, calls the shipped `orn_topk_selftest()` in `obj-g6/moe.o`, so it tests the refactored `topk_par_body` without loading a model): `cases=12|bad=0|status=PASS`, rc=0. Case 0/1/2 (all equal 0 / 3.25 / 100.0) -> `0,1,2,3,4,5,6,7`; case 3 (tie spanning k) and 4 (tie across the 32-expert chunk) -> `0..7`; case 5 ramp -> `255,254,...`; case 7 (1-ulp ties) -> `1,3,5,7,9,11,13,15`; case 8 -> `0..7`; case 10 (single spike) -> `77,0,1,2,3,4,5,6`. Log `topk_selftest.log`. |
| 3 | `BARE 32 token` gen_ids | **EQUAL** in 4 x 32-token runs (dump run `bare_f2` + `bare1..3`): `11751 13 198 ... 2519`. 第 5 次（同窗口 A/B）被外部重启的服务杀掉，见下文。 |
| 4 | `route_mv+topk` ≤ 0.5 ms/token | **FAIL** — fused 29 us/layer = **1.16 ms/token** (see below) |
| 5 | steady `wall` ≤ 10.6 ms (median of 3) | **FAIL** — 11.2 / 11.2 / 11.2 -> median **11.20 ms** (G47 baseline 11.1) |
| 6 | g1 / g2 / g4 | g1 **23/23**, g2 **9/11**, g4 **46/46**, `SELFTEST.summary 78/80` — identical to the G47 baseline run (same two `attn_L07/L11` gate vec_rel cases, 1.268e-3 / 1.065e-3). `VERIFY|RESULT=PASS` 204/204 files md5 ok, dump dir untouched (0555). |
| 7 | long context (synthetic) | `KVSCAN type=f32 pos=32768 layer_call_ms=0.7598 scan_gbs=88.3 PASS` vs G47 0.7607 / 88.2 — unchanged. (kvscan synthetic口径; no 32K full-context tok/s run in this ticket.) |

## The numbers

Per-call device time, `--time-account=2 ORNITH_TA_GROUP=moe`, card 0, same binary, same window:

| run | segment | min | med | max | per token (40 layers) |
|---|---|---|---|---|---|
| `ta0` fuse=0 | `moe_route_mv` | 0.012 | **0.012** | 0.013 | 0.49 ms |
| `ta0` fuse=0 | `moe_route_topk` | 0.015 | **0.025** | 0.026 | 1.00 ms |
| `ta0` fuse=0 | **sum** | | 0.037 | | **1.48 ms** |
| `ta2` fuse=2 | `moe_route_mv` (= GEMV+topk, `moe_route_topk` empty) | 0.023 | **0.029** | 0.037 | **1.16 ms** |
| `ta1` fuse=1 | `moe_route_mv` (= 1-block GEMV+topk) | 0.203 | **0.207** | 0.211 | **8.3 ms** |

* Fusing with the 256-block GEMV removes ~8 us/layer (37 -> 29 us), i.e. 0.32 ms/token of
  the account.  It does **not** reach 0.5 ms/token: the top-k's own 5 us of maths plus the
  in-kernel hand-off still cost ~17 us on top of a 12 us GEMV.
* **One block is 17x worse**: 0.207 ms/call vs 0.012 ms/call for the GEMV.  One SM has to
  stream the whole 2 MB router matrix; the 256-block shape spreads it over ~4.6 blocks/SM of
  the machine.  That is +178 us/layer = **+7 ms/token**, and TA-mode wall goes 11.56 -> 24.7 ms.
  The literal reading of the ticket (single block, `__syncthreads()`, no cross-launch) is
  therefore **not worth it by a factor of ~20** — the floor it removes (14-19 us) is smaller
  than the bandwidth it loses.

Steady `wall` (BARE, 32 tokens, last-step steady state, 3 runs): **11.2 / 11.2 / 11.2 ms**,
median **11.20 ms**, whole-round `tok_s` 68.3 / 67.5 / 68.1 (incl. first token).
G47 with the two-launch path: 11.1 / 11.1 ms, 67.6 / 68.4 tok/s.  差异在 0.1 ms 量化格与
run-to-run 噪声以内 —— **no measurable wall gain**.

**同窗口 A/B 没拿到（如实说）**: `wrap2.sh` 只跑了 3 分钟就被打断 —— 06:57:40 有一个
PPID=1、argv 与 unit `ExecStart` 相同的 strata 实例自己起来了（不是我的 trap，不是 systemd
unit，`unit_state=inactive`；本机没有 crontab，没有相关 timer），它占了 GPU 并让两个 BARE
进程 `rc=137`(SIGKILL)。所以"fuse=0 与 fuse=2 在同一窗口背靠背比"这一条缺失，11.2 对 11.1
是跨二进制/跨会话比较。发现这一点值得记下来：**这个窗口随时可能被外部 watch 拉起的 prod
抢回去，超过 ~3 分钟的多余运行不可靠。**

TA-mode walls (not quotable per 口径铁律, listed for direction only): fuse=0 12.07 ms,
fuse=2 11.56 ms, fuse=1 19.2-24.7 ms.  注意 TA 模式下 fuse=2 比 fuse=0 快 0.51 ms，而
BARE 下没有差别 —— 这正是结论：给每次 launch 夹一对 event 会把 stream 串行化，从而**放大**
落单 launch 的代价；真实稳态里 host 跑在前面，第二次 launch 的开销已经被 host 侧工作盖住了。

## Verdict

* Bit-exactness is intact: idx/wsel are byte-identical over 2880 real router calls, and the
  12 constructed cases still pass.  The refactor that makes this possible (`topk_par_body`)
  changes no arithmetic.
* The **single-block** fusion the ticket asked for is a clear loss (17x on the GEMV).  Said
  plainly: 不划算.
* The **last-block** variant (multi-block GEMV kept, top-k stolen by the last arriving
  block, no waiting, no residency requirement) is the only shape that could pay, and it pays
  ~8 us/layer in the account but **nothing measurable on steady wall**: in the real steady
  state the host runs ahead, so the second launch's latency is already overlapped with host
  work.  The 14-19 us "floor" G47 measured is partly an artifact of bracketing each launch
  with TA events (which serialises the stream); it is mostly *not* on the critical path.
  Consequence for the next ticket: the serial chain route_mv -> topk -> dispatch is not worth
  attacking with this lever; the wall is elsewhere (head 9.5 ms of 11.2).
* Default stays `ORNITH_ROUTE_FUSE=0`, i.e. production behaviour is unchanged and reversible
  without a rebuild.  `=2` is kept as a verified, faster-in-account option (and as the
  evidence that the fusion is bit-exact); `=1` is kept only as the measurement.

## Files

* `engine/cuda/moe.cu` — `topk_par_body()` + `route_mv_topk_fused{1,2}_kernel` + `orn_moe_route_fused()` / `orn_route_fuse_mode()`.
* `engine/cuda/model_gpu2.cu` — one if/else at the route call site (2 hunks, nothing else).
* `engine/cuda/g48_topk_selftest.cu` — new 30-line driver, `bin/g48-topk-selftest`; not in any Makefile target, not linked into `ornith-gpu2`.
* Untouched (md5 verified pre/post): `matvec.cu` 5c2bd79..., `moe_fused.cu` 0629ba6..., `attn.cu` f1feea7...,
  `deltanet.cu` e49ff08..., `kvcache.cu` 0415154..., `g21_rsel.cuh` 9659968..., `SASS_GUARD` thresholds, packer.
* Scripts: `/home/yu/g48/{win.sh,wrap.sh,wrap2.sh,wrap3.sh,an2.sh}`; originals `moe.cu.orig`, `model_gpu2.cu.orig`;
  md5 pre/post in `md5_pre.txt` / `md5_run.txt`; logs `ta0 ta2 ta1 bare_f2 bare1..3 gates_g124 kvscan32k sass_guard topk_selftest wrap wrap2 wrap3`.

## Reversibility

`ORNITH_ROUTE_FUSE` unset/0 -> the tree behaves exactly like pre-G48 (the two statements are
still there, in the same order; only an `if (orn_moe_route_fused(...))` guard precedes them,
and it returns 0 immediately when the flag is off).  Reverting G48 is `cp moe.cu.orig
model_gpu2.cu.orig` + rebuild if the Router would rather not carry the dead branch.

