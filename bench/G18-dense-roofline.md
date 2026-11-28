# G18 part 1 -- dense (attn + delta-net) sub-segment roofline

Inputs, both measured, nothing estimated:

* **bytes** -- `tmp/g18/g18_tensors.txt`: the GGUF index dumped ON THE TARGET
  (`/home/yu/models/ornith35b/ornith-q4.gguf`, 753 tensors, name|type|elems|bytes),
  so every layer's *real* quant type is used (attn_qkv is Q6_K on 14 of the 30
  delta-net layers and Q4_K on the other 16; attn_v is Q6_K on 4 of the 10
  full-attn layers).  Per-card bytes are the TP2 half of each projection
  (`g->n_head_c = 8`, `n_kv_c = 1`, `nk_c = 8`, `nv_c = 16`, `ne = 2048`,
  `ssm_hd = 128` -> `conv_dim_c = 4096`, `val_dim_c = 2048`).
* **time** -- `ATTN_PROF_AVG|card=0` of the last `--attn-prof` run
  (`/home/yu/p3.log`, 8 tokens averaged, ms per token over all 30 delta-net and
  10 full-attn layers), with `dn_state` replaced by the current `mode=3` number
  (1.490; the log's 2.683 is pre-optimisation).
* reference = **165.8 GB/s** (community P100 GEMV practice; peak 406).
* `gain_ms` = dev_ms - (bytes / 165.8 GB/s): the device time this segment would
  stop costing if it ran at the reference rate.

    seg          kind                        MB/tok   dev_ms  host_ms     GB/s   ratio  gain_ms  starv
    dn_state     reduction/scan (state r+w)     63.41    1.490    0.564     42.6    0.26    1.108   0.00
    dn_gate_z    GEMV x3 + scalar               72.39    1.189    0.439     60.9    0.37    0.752   0.00
    dn_ngate     elementwise(rmsnorm*gate)      0.75    0.433    0.614      1.7    0.01    0.428   0.18
    dn_norm      elementwise(rmsnorm)           0.74    0.344    0.082      2.1    0.01    0.340   0.00
    dn_conv      depthwise conv + SiLU          5.90    0.339    0.318     17.4    0.10    0.303   0.00
    dn_qkv       GEMV                         172.57    1.334    0.779    129.4    0.78    0.293   0.00
    dn_qknrm     elementwise(l2norm)            0.49    0.227    0.696      2.2    0.01    0.224   0.47
    fn_qkv       GEMV x3                       54.02    0.542    0.599     99.7    0.60    0.216   0.06
    fn_rope      elementwise(rope)              0.74    0.160    0.263      4.6    0.03    0.156   0.10
    fn_norm      elementwise(rmsnorm)           0.25    0.112    0.020      2.2    0.01    0.111   0.00
    fn_pv        GEMV-gather (P.V)              0.16    0.087    0.091      1.9    0.01    0.086   0.00
    fn_scores    GEMV-gather (Q.K)              2.70    0.098    0.171     27.6    0.17    0.082   0.07
    fn_gate      elementwise(sigmoid*gate)      0.25    0.063    0.126      3.9    0.02    0.062   0.06
    fn_kvwrite   scatter                        0.01    0.055    0.303      0.1    0.00    0.055   0.25
    fn_softmax   reduction                     5.24    0.073    0.084     71.8    0.43    0.041   0.00
    dn_ssmout    GEMV                          71.27    0.469    0.280    152.0    0.92    0.039   0.00
    fn_wo        GEMV                          23.76    0.157    0.064    151.3    0.91    0.014   0.00
    TOTAL                                     474.64    7.172    5.493     66.2    0.40    4.31

## How to read it (two axes, as the ticket demands)

* **GB/s alone is a trap for the small segments.** `dn_norm`, `dn_ngate`,
  `dn_qknrm`, `fn_norm`, `fn_gate`, `fn_rope`, `fn_kvwrite`, `fn_pv` move
  0.01-0.75 MB per token.  Their GB/s is small *by construction*: a 4-11 us
  kernel cannot reach 165 GB/s on 24 KB.  They are named, not ranked, by bytes.
  What their `dev_ms` does mean is *"this many microseconds per token are spent
  in kernels whose payload is nil"* -- a launch/latency question, not a
  bandwidth one (0.43 + 0.34 + 0.23 + 0.16 + 0.06 + 0.11 + 0.09 + 0.06 =
  1.48 ms/token in that class, and `starve` says how much of it was the host).
* **Ratio alone is also a trap.** `dn_qkv` has the *worst* ratio among the big
  movers that are already healthy (0.78) and the largest byte count (172.6 MB,
  the whole delta-net projection): 0.29 ms of theoretical gain and the highest
  regression risk in the tree.  Leave it.

## Verdict: which kernel the next round should touch

1. **`dn_state` -- 1.49 ms, 42.6 GB/s, ratio 0.26, gain 1.11 ms.**  The state is
   `[16 v_heads][128][128]` fp32 per card, read once and written back once =
   2.11 MB per layer, and it takes 49.7 us per layer.  `dn_ssmout` moves the
   *same* 2.38 MB per layer through this *same* card in 15.6 us (152 GB/s).  So
   the gap is not the hardware and not the byte volume -- it is the kernel.
   Target 15-17 us/layer => -1.0 ms.
2. **`dn_gate_z` -- 1.19 ms, 60.9 GB/s, ratio 0.37, gain 0.75 ms.**  Largest
   bytes-with-bad-ratio in the table, and the structure says why: it is
   **four launches per layer** -- the z GEMV (`[2048 x 2048]`, 2.36 MB), a
   16-row beta GEMV, a 16-row alpha GEMV, and the gate scalar kernel.  The
   z GEMV alone at `dn_ssmout`'s 152 GB/s would be 15.5 us; the segment
   measures 39.6 us/layer, i.e. ~24 us is the other three.  Merge beta+alpha
   into one 32-row launch (independent rows, bit-identical), fold the gate
   scalar into that epilogue, and this segment is ~16-20 us/layer => -0.5 ms.
3. Together (1)+(2) = **-1.5 to -1.8 ms of device time per token**, against
   16.2 ms today: 61.6 -> ~68-70 tok/s.  That is the acceptance gate, and it is
   device time, not launch count.
4. **`dn_conv` / `dn_ngate` / `dn_norm` / `dn_qknrm`** (0.34/0.43/0.34/0.23 ms)
   are the next tier, but they are per-layer *kernel duration floors*
   (`dn_conv` 11.3 us/layer for 197 KB; `starv` 0.47 on `dn_qknrm` says half of
   that one is the host).  Only worth it after 1+2.

Reproduce: `python3 tmp/g18/g18_roofline.py` (needs `tmp/g18/g18_tensors.txt`,
dumped by `tmp/g18/gguf_dense_dump.py <gguf>` -- index read only, no weight data).
