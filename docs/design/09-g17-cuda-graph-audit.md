# G17 feasibility audit: CUDA-graph the whole token (no GPU, code-only)

Target: 2400 +/- launches/token on the legacy DEFAULT stream of two devices.
Verdict: capture is POSSIBLE but not zero-edit. Three hard stops, listed in the
order they must be fixed. Nothing was pushed (see "tree state" at the end).

## 1. Every host<->device transfer inside one orn_gpu2_eval_token()

Default config of the measured build: fused=0 devroute=0 legacy_ind=1 ab=0
=> devsel = 1 (model_gpu2.cu:4061), so the per-layer route readback is DEAD.

| # | site | file:line | kind | capture? | fix |
|---|------|-----------|------|----------|-----|
| a | embed row upload x2 | model_gpu2.cu:2553,2558 | **blocking** cudaMemcpy H2D, 1152 B / 8 KiB | ILLEGAL | split g6_embed into upload (cudaMemcpyAsync H2D on the card stream, issued OUTSIDE the capture window) + dequant kernel (inside). Source is mmap/pageable; the row lands in a fixed device buffer, so the per-token `token` value never enters the graph. |
| b | logits D2H x2 | model_gpu2.cu:4234 | **blocking** cudaMemcpy D2H | ILLEGAL | move after cudaGraphLaunch. Must become cudaMemcpyAsync on the card stream + cudaStreamSynchronize(st): a blocking copy on the legacy stream does NOT order against a graph launched on `st`. |
| c | route ids D2H + wsel H2D | model_gpu2.cu:4123-4142 | blocking-ish (async + stream sync) | would be fatal | not executed when devsel=1. Graph mode must REQUIRE devsel==1. |
| d | reduce host bounce | model_gpu2.cu:2484-2516 | 2x D2H + H2D + 3x device sync | illegal | not executed when rmode==2 (G7_MODE=2 default). Graph mode must REQUIRE rmode==2. |
| e | MoE partial zero | model_gpu2.cu:3487 | cudaMemsetAsync on stream 0 | OK once routed to the card stream (becomes a memset node) | pass st |
| f | --dump-dev readbacks | model_gpu2.cu:1092, 3972.. | blocking D2H per stage | illegal | graph mode must refuse --dump / ORNITH_DUMP_DIR |
| g | instrumentation | ta_begin/ta_end (cudaEventRecord ..,0), ta_flush (cudaEventSynchronize 3191), g8_prof_begin/end (2684,2693), lin_record (2839), lin_resolve (cudaDeviceSynchronize 2851) | event record on the legacy stream + syncs | illegal | graph mode must force ta_on=0, prof_on=0, lin_on=0 |

Also: cudaMalloc/cudaMemset/cudaFree only happen in orn_gpu2_open/close (1766-1862,
2174-2218) -> outside the token, fine. cudaSetDevice inside g6_reduce (2435,2449)
is legal during capture, but capture is per-stream and cross-device capture is not
supported -> one graph per card, each on its own stream (as the ticket says).

## 2. Streams: the real structural blocker

The engine has NO explicit streams. 71 syntactic launch sites, all on the legacy
default stream (`cudaStreamBeginCapture` REFUSES the legacy and per-thread default
streams):

  matvec.cu 25, moe.cu 12, deltanet.cu 9, model_gpu2.cu 9 (4 are the G7 kernels),
  attn.cu 7, gating.cu 6, rope.cu 2, norm.cu 1  (kvcache.cu 1 -> see 3b)

Cheapest correct fix (no signature changes anywhere): a single current-stream
global, default 0 == today's behaviour, so every existing binary is bit-identical.

  common.cuh:  #include <cuda_runtime.h>
               inline cudaStream_t g_orn_st = 0;   /* C++17 inline var, one instance */
  every site:  <<<g,b>>>  ->  <<<g,b,0,g_orn_st>>>
  model_gpu2.cu g6_use(g,card): also set g_orn_st = graph ? g->d[card].st : 0;
  plus the two cudaMemsetAsync/cudaMemcpyAsync that live on stream 0 today.

Launch-config edits do not change kernel SASS, so SASS_GUARD (q4k 2766/5.402,
q6k 3690/7.207) cannot move.

## 3. Dynamic parameters

### 3a. G7 spin `seq` -- HOST COUNTER, must become device-side (fix is easy)
model_gpu2.cu:2415 `const int seq = ++g->rseq;` is passed BY VALUE into
g7_zc_reduce{4,}_kernel (2437/2441/2451/2455) and ALSO used on the host for the
double-buffer slot `slot = (seq&1)*2` (2428). Captured once => every replay
publishes the same seq, and because the peer's flag already equals it the spin
loop exits IMMEDIATELY: the barrier silently disappears and the peer slice is read
torn. This is a wrong-answer bug, not a perf bug.

Fix: cudaMalloc an `int *dseq` per card (memset 0 at open; never reset per token),
kernel signature gains `int *dseq`, body:
    const int seq  = atomicAdd(dseq, 1) + 1;
    const int slot = (seq & 1) * 2;
    float *d0 = (float *)dmap + (size_t)slot * ne;      /* this card's 2 slots */
    float *d1 = d0 + ne;
    dself = card ? d1 : d0;  dpeer = card ? d0 : d1;
Both cards advance in lockstep because every reduction issues exactly one kernel
per card, so the rendezvous protocol is unchanged. Monotonic int32 wraps at 2^31
reductions (~26M tokens) -- document, do not reset.

### 3b. `pos` -- KERNEL-ARGUMENT VALUE IN 5 KERNELS x 10 LAYERS. NOT FIXABLE CHEAPLY
Consumers (attn.cu / kvcache.cu):
  - attn.cu:685  attn_pos4_set_kernel<<<1,32>>>(ws->pos4, (int32_t)pos)
  - attn.cu:701  orn_kv_append(kvp, layer, pos, ...)      (kvcache.cu: store index)
  - attn.cu:621  const int nt = pos + 1;  -> passed to
  - attn.cu:720  attn_scores_kernel(..., nt)  / 724 attn_softmax_kernel(..., nt)
  - attn.cu:727  attn_pv_kernel(..., nt)
That is ~50 kernel nodes per token whose parameters are pos-derived, plus host
bounds checks (600/604) that can stay on the host. Two routes, both non-trivial:

 (i) device-side pos: `int *d_pos` in the engine + kernels read it (`nt = *d_pos+1`
     in-kernel) + kv store index from it. Touches ATTENTION KERNEL BODIES and the
     orn_attn_ws struct that selftest.cu also uses. Highest numerical risk.
 (ii) cudaGraphExecKernelNodeSetParams on those ~50 nodes every token. Node handles
     are obtainable mid-capture: after each pos-carrying launch call
     cudaStreamGetCaptureInfo(st, &status, &id, &nodes, &n) and keep `nodes[0]`;
     then rebuild each kernel's param array per token. ~50 SetParams/token
     (~100-200 us host) but needs one patcher per distinct kernel signature.

Recommended: (ii) first (no kernel-body change => SASS_GUARD and attention
numerics untouched), and only if the host cost shows up, move to (i).

## 4. Capture layout that works with the current interleaved body

Cross-device capture is impossible and the host body interleaves the two cards,
but a stream that is not capturing simply runs for real, so:

  pass A (token T-1): body with card0's stream CAPTURING, card1 running for real
  pass B (token T):   body with card1's stream CAPTURING, card0 running for real
  then: launch graph0 on st0, then graph1 on st1; each graph is one card's whole
  token. The device-side spin barriers rendezvous across the two graphs exactly as
  the two streams do today (seq is device-side, so the capture passes do not
  disturb it).

## 5. Criterion 5 is self-contradictory as written

`--launch-inventory` measures per-SITE host spans. With a graph there are no per
-site launches per token: the honest figure becomes LAUNCH_INV|graph=1|total=1.
The A/B has to be "inventory with graph off vs graph on", not the same rows with
smaller numbers. Also note G16b's own caveat: the 5.79 ms attributed to
orn_gpu2_eval_token is a mis-attribution (the deltanet/attn block has no mark of
its own, so its host span lands on the next mark) -- the launch cost being removed
is the host blocking on a full launch queue, which is exactly what a graph removes.

## 6. Tree state when this audit was produced (10:55)

The shared model_gpu2.cu is currently RED, and it is not this ticket's doing:
  md5sum (local == remote) 575c658bec56f7af323a887ef4aecb06  model_gpu2.cu
  remote mtime 10:53 (obj-g6/model_gpu2.o from 10:40 is still good)
  nvcc: model_gpu2.cu(2972): error: expected a declaration  -> stray '}' after
  g8_lin_report(); 8 errors, cascade (ta_name / g8_prof_report "undefined" at
  3348/3362/4252 are downstream of that stray brace, not real missing symbols).
Nobody should "fix" this blind while another worker is editing the same file.
md5 of the other shared files match the local copies except selftest.cu
(local e81f60bf..., remote 3024e228...), i.e. that file is being edited too.
