# G54-RESULT — three API-hygiene fixes on the decode path

Date 2026-11-28 07:37-08:30 +08:00. Cards 2 x Tesla P100-PCIE-16GB (sm_60),
`-arch=sm_60`, no P2P, fp32 accumulate, no half2.  Work tree
`/home/yu/g54tree` (private copy; `/home/yu/orith-bench` untouched).  strata
stays stopped, `prod=000` is the expected state, `svc_restore.sh` was NOT run.
Logs `/home/yu/g54/`.

## 0. What was changed (three independent steps, each built+measured alone)

base = the tree as G53 left it (binary md5 `704cf603...`, identical to the
shared tree's build of 06:18).  `p1`, `p2`, `p3` are cumulative binaries.

| step | file | change |
|---|---|---|
| p1 | `model_gpu2.cu` | one `thread_local` current-device cache; all 41 `cudaSetDevice(` call sites of this file now go through `g6_setdev()` (the helper itself is the only caller of the real API) |
| p2 | `model_gpu2.cu` | `g7_zc_reduce4_kernel`: dropped the *second* `__threadfence_system()` (the one just before the flag store) |
| p3 | `model_gpu2.cu`, `main_gpu2.cu` | the per-token 993 KB h2h copy is gone for the engine's own caller: the CLI's logits buffer is allocated pinned (`cudaMallocHost`) and the two half-D2H land in it directly; a pageable caller keeps the pad + copy (one-shot `cudaPointerGetAttributes` probe) |

## 1. Why deleting the second fence is safe (semantic argument, not "it ran")

`g7_zc_reduce4_kernel` is launched as `<<<1, 512>>>` — ONE block.  Its sequence
was:

    store dself[i] = self[i]        (all 512 threads)
    __threadfence_system();         (A)  <- publish fence
    __syncthreads();                (B)
    if (tid == 0) {
        __threadfence_system();     (C)  <- DELETED
        dflag[card] = seq;          (D)
        while (dflag[peer] < seq) { __threadfence_system(); ... }   (E)
        __threadfence_system();     (F)  <- acquire fence, kept
    }

The reader (peer card) spins on `dflag`, then reads `dpeer[i]`.  The one
ordering obligation on the writer is: *every* slice store must be system-scope
visible before the flag store.

* (A) is a release at system scope performed by **every thread of the block**,
  and CUDA defines `__threadfence_system()` as *blocking*: the calling thread
  does not continue until its prior writes are visible device- and host-wide.
  So when a thread passes (A) its own slice words are already in host memory.
* (B) is the block barrier: tid 0 cannot reach (D) until all 511 other threads
  have passed their own (A).
* Therefore at (D) the data is *already* published, for the whole block, not
  just for tid 0.  A store cannot become visible before a store that has
  already reached system scope, so (C) re-issued a release for writes that were
  already released: it changed no observable order, it only cost a `membar.sys`
  (~3 us flush, 80x per token).

(C) is the *only* fence that can go.  (A) is the release itself; (E) is what
makes the volatile flag load actually re-read mapped host memory (SM caches are
not coherent with it); (F) is the *acquire* that orders the subsequent
`dpeer[i]` loads after the flag observation.  Deleting (E) or (F) is exactly how
a stale read would appear.  Caveat for the future: the argument uses
`__syncthreads()`, which synchronises a *block*; if this kernel is ever launched
with `gridDim.x > 1`, a pre-flag fence must come back.

The scalar twin `g7_zc_reduce_kernel` keeps its fence: it is dead code for this
model (`n_embd = 2048` divides by 4 and both buffers are 16 B aligned, so the
`float4` path always wins) and there was no reason to touch a path that cannot
be measured.

## 2. The 993 KB copy: what the static check actually found

The G53 premise ("an identity copy, the halves are already ordered in
`h_logits_pin`") is **half right and half wrong**, so the copy was *not* deleted
as-is:

* right: when `sample_async = 1` (default) both half-D2H land in the pinned pad,
  card 0 into `[0, nv/2)`, card 1 into `[nv/2, nv)`, i.e. the pad already holds
  the finished `n_vocab = 248320` vector in order (993,280 B);
* wrong: `memcpy(logits, g->h_logits_pin, 993280)` is **not** an identity copy —
  source and destination are different buffers (the pad is `cudaMallocHost`,
  `logits` was the CLI's `malloc`), and deleting it would leave the buffer the
  argmax reads uninitialised.

So the copy was made *unnecessary* instead of deleted: the CLI's logits buffer
is now pinned, the D2H lands in it directly (same halves, same order), and the
`memcpy` is skipped when `land == logits`.  A caller that passes a pageable
buffer still gets the pad-and-copy path, and `cudaPointerGetAttributes` is asked
exactly once per model.

## 3. Numbers

(table: filled from the measurement logs)

## 4. Gates

(filled)

## 5. `ORNITH_HOST_TAIL=1` (read-only emb-gather probe, no change made)

(filled)

## 6. Not done / next

* `emb_gather` untouched, as ordered.
* 32K long-context point not measured (budget); none of the three changes is in
  a path a 32K context exercises differently (device-cache probe, one fence in
  the 8 KiB two-card reduce, one host memcpy of the logits vector).
