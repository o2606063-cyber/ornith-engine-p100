# G112 - non-blocking cross-card reduce: CPU lane verdict

No GPU was touched. No source file was modified (analysis only, rc vacuous).
Tree read: engine/cuda/model_gpu2.cu (= tmp/g89 copy, 382646 B), norm.cu,
attn.cuh, matvec_sass_guard.sh, tmp/G90-ANALYSIS.md, STATE.md sections 85-87.

## 1. The window from publish to the first use of the complete value: ZERO

Call sites of g6_reduce and what the stream does immediately after each:

| site | reduce | immediately next kernel issued (same stream) |
|---|---|---|
| :5172 | dense `att` | `orn_add(x, att, x)` :5188, then `orn_rmsnorm` :5193 |
| :5328 | moe `part` | `orn_add(x, part, x)` :5347 |
| :6806 | dense `att` (prefill) | `orn_add` :6811 |
| :6239 | moe `part` (prefill batch) | `orn_add` :6244 |

(Sites are FOUR, not the five quoted in the ticket: grep for `g6_reduce` gives
the definition at :2946, calls at 5172/5328/6239/6806, and comments at
562/5731/6394/7322. There is no :7198 call.)

So between "publish the partial" and "somebody needs a+b" there is
**0 kernels, 0 FLOPs, 0 us of card-local work**. The consumer is the very next
launch, and it is the *residual add*, which by definition needs the complete
sum: the reference association is x += (a+b), and `g7_zc_reduce*_kernel` writes
`mine[i] = mine[i] + dpeer[i]` so that the add is exact and commutative
(model_gpu2.cu:2839-2842). Any scheme that starts with x += a and adds b later
changes the fp32 association and breaks GEN32 / the M0B0 KV md5 (2f527fe7).

Downstream of that add the chain is strictly serial, every step consuming the
previous one:
  x += att -> rmsnorm(x) [norm.cu:26-95, needs sum of x over all 2048]
  -> route GEMV on pn -> topk -> 8 expert GEMVs -> part -> reduce -> x += part
  -> next layer's orn_attn_layer_decode (internal rmsnorm on dc->x, attn.cu:1004)

For scale: the nearest *independent* work is the MoE sub-layer (3.80 ms/40 =
95 us/layer) or the attention sub-layer (4.10/40 = 102 us/layer). It is all
*behind* the barrier, so the available window is not "small", it is exactly 0.
Double-buffering the residual stream creates no independent work: decode is
batch=1, one residual row in flight, no second stream to overlap with.

## 2. Path 1 (double-buffered residual, delayed consumption): DEAD
Window = 0 (section 1). Publishing early is already the case (a card that
arrives early publishes early and spins). Publishing later, or not spinning,
cannot help because there is nothing else to run.

## 3. Path 2 (delayable rmsnorm): DEAD (mathematically, as suspected)
norm.cu:54-62 computes ss = warp-reduced sum of x^2 over the complete row, then
sc = 1/sqrt(ss/n + eps), then out = x*sc*w element-wise. rms(a+b) needs |a+b|^2:
not decomposable. Using the previous token's sc is a different number in every
downstream GEMV (attention q/k/v and the router both consume the normed row) =
wrong answers. Folding sc into the weights (W.(x*w*sc) = sc*(W.(x*w))) is
algebraically equal but fp32-different, so it also breaks =0.

## 4. Path 3 (shave the protocol): only ~0.30 ms is reachable
Decomposition of the 2.80 ms (80 reduces x 35.0 us, G89; isolated probe 23.19 us
zero-copy / 18.85 bounce, G7; G90-ANALYSIS section 1):

| component | per reduce | x80 | recoverable? |
|---|---|---|---|
| payload, 4 x 8 KiB PCIe | 9.8 us | 0.78 ms | no: write must precede the peer's read |
| kernel launch (1 block, 1 per card) | 3.7 us | 0.30 ms | only by deleting the launch = move wait+merge into orn_add = barrier-topology change (G90 refused, G28-shaped staleness risk) |
| flag round trip (2 PCIe round trips) | ~10 us | 0.80 ms | partly; G88 already banked the redundant fence (-0.24 ms) |
| per-layer skew | ~11.5 us | 0.92 ms | no: this is EP2 imbalance |
| | | | |

The skew is not protocol. EP2 splits on `e & 1` (model_gpu2.cu:4613) and the
top-8 ids are not parity balanced ("production has seen 8/0 and 7/1 on L00/L01",
model_gpu2.cu:4629-4633), so the layer time is max(n0,n1) slabs, not 8/2.
With n0 ~ Bin(8, 1/2): E[nmax-4] = E|X-4|/2 = (2*(4*1+3*8+2*28+1*56)/256)/2
= 0.547 slabs; at 95 us / 4.55 slabs = 21 us/slab that is 11.5 us/layer, which
is exactly the 35.0 - 23.19 = 11.8 us unexplained by the in-situ measurement.
That skew cannot be overlapped (strict serial dependence) and cannot be
balanced away (the partition {even} / {odd} is what makes a+b bit-identical).

## 5. Judgement
REDUCE's 2.80 ms is NOT obtainable. The floor of the current protocol is
payload + one handshake ~ 1.0 ms (12.6 -> 11.6 ms = 86 tok/s) and that floor
requires only that the exchange stays; the reachable part today is the 0.30 ms
launch (and G88's 0.24 already landed), i.e. 12.6 -> 12.3 ms = 81-82 tok/s.
100 tok/s needs the ATTN+MOE 7.9 ms, not the reduce.
