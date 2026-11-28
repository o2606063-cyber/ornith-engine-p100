# G19 -- dn_gate_z (4 launches -> 2) and dn_state (one latency pass)

Worker deliverable. No GPU was used: everything below is code + static evidence +
a target-machine build. The GPU numbers are the Router's to take in a window.

## 1. dn_gate_z: 4 launches -> 2, bit-exact

New kernel `dn_ba_gate_kernel` (deltanet.cu, ~line 90) + entry
`orn_dn_beta_alpha_gate()`:

    block 0: 16 ssm_beta rows  -> beta_raw[j] -> beta[j]  = sigmoid(beta_raw[j])
    block 1: 16 ssm_alpha rows -> alpha[j]    -> g[j]     = softplus(alpha+dt_bias)*ssm_a

One launch replaces `orn_matvec_q4k(beta) + orn_matvec_q4k(alpha) + orn_dn_gate`,
so the segment `dn_gate_z` drops from four launches (z GEMV + beta + alpha + gate)
to two (z GEMV + this).

Bit-exactness argument (the reason the 16-row GEMV was refused last round):
the row body is a VERBATIM copy of `q4k_matvec_r<1,NB>` as tracked in matvec.cu
-- same `(lane&3)*2` group-pair decode with the same four `__byte_perm`
selectors, same `himask/hish/msh`, same `(xa.x+xa.y)+(xa.z+xa.w)` group sums,
same 4-FMA order into `acc`, same ascending block loop, same `__shfl_down` tree
offsets. The R dimension is dropped only because R = 1 here, which matvec.cu's
own header states does not touch the row arithmetic. The cached scale stash keeps
the tracked `[warp][block][slot]` shape minus R. The two scalar formulas are the
same `dn_softplus` / `dn_sigmoid` applied to the exact float the GEMV produced
(stashed in shared, so no round trip through global can round differently).

Proof, not assertion:
* `g15-selftest` section 3 (`G19_BA1|BITEXACT|...`): synthetic-but-valid Q4_K
  blocks (d/dmin as exact binary half values, pseudorandom 6-bit scales/nibbles),
  full width nv=16 x ne=2048 = the real per-card shape, 3 seeds, memcmp of all
  four buffers against the ORIGINAL three launches, which are linked into the
  same binary.
* `ORNITH_DN_BA1_SELFCHECK=1` on the real model: every delta-net call re-runs the
  original path into scratch and memcmps all four buffers, printing
  `DN_BA1_MEMCMP|call=N|bad=0|status=PASS` for the first 32 calls (= L00..L31 of
  the first token, so L00/L05/L22 are covered with real weights and the real
  upstream x). On a mismatch the ORIGINAL values are copied back over the fused
  ones, so a failed check cannot leak into the model.

Default OFF: `ORNITH_DN_BA1=1` turns it on. Shape guard (Q4_K, nv<=16, ne<=2048,
16-byte x) falls back to the original three launches, unchanged.

## 2. dn_state: where the 49.7 us goes, and the bit-exact fix (modes 5/6/7)

Static accounting (cuobjdump -sass, sm_60, `tmp/g19_sass.sh`), mode 3
`dn_state_kernel_sm`, per thread and per layer:

    stage in   128 LDG + 128 STS      SASS emits LDG x8 then STS x8 -> 16 latency rounds
    pass 1     128 LDS + 128 FMUL + 128 STS + 128 FFMA
    pass 2     128 LDS + 128 FFMA + 128 STS + 128 FFMA
    stage out  128 LDS + 128 STG
    ------------------------------------------------------------------
               1408 warp-instructions, 2 x 128-deep dependent FMA chain (~1.5 kcyc)

The arithmetic offers only 2048 independent columns per card = 64 full warps, i.e.
about one warp per SM of a 56-SM P100: there is nothing to switch to when a warp
waits on DRAM. Little's law on the staging read: in-flight bytes = 64 warps x 32
lanes x 4 B x L, so 64 KB at L=8 gives ~107 GB/s, 32 KB at L=4 gives ~53 GB/s.
The measured 42.6 GB/s corresponds to L ~ 3, which is what an unroll-4 loop whose
STS depends on its own LDG actually achieves. **Conclusion: 42.6 GB/s is not an
arithmetic ceiling, it is a memory-parallelism ceiling of one staging warp.**

Modes added (all bit-identical by construction, none is the default):

* 5 `slab1pass_s16`: the slab keeps the ORIGINAL values, so pass 1 no longer
  stores the decayed value (pass 2 recomputes the same `FMUL` on the same input
  and gets the same bits), and pass 2 writes its result straight to global
  instead of doing a separate write-back pass. 16 staged loads in flight.
* 6 `slab1pass_s4`: same, 4 in flight (the conservative cut).
* 7 `slab1pass_w4`: same as 5, but FOUR warps share the staged copy (rows split
  32/32/32/32) while warp 0 keeps the accumulation. A copy has no summation
  order, so widening it cannot move a bit -- and it puts 4 warps/SM on the copy
  (256 warps, ~256 KB in flight) instead of 1.

The i axis is still never split: that would reassociate `sk` and `o`.

`orn_dn_state()` still defaults to mode 3. Select with `ORNITH_DN_STATE2=5|6|7`.
`g15-selftest` now runs 8 modes through the same carried-state memcmp and prints
`ms_per_call` + GB/s for each, so the window ranks them in one run.

## 3. Evidence (target machine, `debian-ip`, /home/yu/orith-bench/engine/cuda)

    md5 (pre-push == post-push == local)
      8a487bebcc9da8319aff052e03b01ee8  deltanet.cu
      e71b540edaecb855a4e38b7dd8adb96c  deltanet.cuh
      82776f83abd4322399a9a66a5459f3be  g15_selftest.cu
      08d4e513230ea7ef7a28369f19e8a0d6  model_gpu2.cu     (untouched, CRLF preserved)
      cf2abccf64f191566dafdcb6e9b69d53  model_gpu2.cuh    (untouched)
      923a60fff9385de9b6e900b6b070086b  matvec.cu         (untouched)

    make -f Makefile.g6 all -j4 -B   -> MAKE_B_RC=0, 0 error lines
    ls -la bin/  ornith-gpu2 17567256, g15-selftest 6450424, g14-selftest 6390776

    SASS_GUARD|q4k_matvec_r<8,8> instr=2766 k_total=5.402 status=PASS
    SASS_GUARD|q6k_matvec_r<8,8> instr=3690 k_total=7.207 status=PASS
    SASS_GUARD|summary|status=PASS

Untouched by this ticket: matvec.cu, moe_fused.cu, packer, SASS_GUARD thresholds,
the `_ind` variants, selftest.cu (another worker has it; remote md5 differs from
the local copy and was left alone).

## 4. What the window still has to prove

1. `bin/g15-selftest 16 4` -> 7 modes BITEXACT + the timing table (pick the mode).
2. `G19_BA1|BITEXACT` x12 (3 seeds x 4 fields) from the same binary.
3. Then, with the chosen env: 32-token EQUAL, `--attn-prof` (dn_gate_z < 0.60,
   dn_state < 0.70), BARE tok/s > 68.
