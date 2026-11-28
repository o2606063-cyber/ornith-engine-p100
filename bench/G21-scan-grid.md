# G21 — the scan grid completed DOWNWARD (R=1/2/4 x WPB=1/2/4/8), plus the R knobs

Deliverable of the G21 worker. **No GPU window was taken**: at 13:03 the target had
`strata` (pid 1434763) holding 6972 / 15346 / 15248 MiB on cards 0/1/2 — the two
P100s were resident, so nothing was run.  Everything below is code + static
evidence + a real target build (`make -f Makefile.g6 all` → RC 0, see s4).

## 1. What G20's blind spot actually was

G20 swept `R {1,2,4,8,16} x WPB {4,8,16} x MINB {1,2,3,4}`, i.e. **only one side of
the footprint**.  H2 is about `blocks = ceil(nrows / (R*WPB))`, and the footprint of
a block is `R * WPB` rows — it can be shrunk from *both* sides.  G20 varied R and
fixed WPB at >= 4, so for the 512-row shape the widest thing it could build was
`R*WPB = 4*4 = 16` rows/block => 32 blocks (0.57 wave): **the scan could not even
express a full machine for S1**.  That is the gap this ticket closes.

`bin/g20-scan` now sweeps

    R   in {1,2,4,8,16}
    WPB in {1,2,4,8}          <- 1 and 2 are new; 16 dropped (G20 measured it,
                                 it only ever grows the footprint)
    MINB = 2 (pinned)

MINB is *pinned*, and the reason it is safe to pin is not a shortcut: the static
shared bytes a block needs are `WPB * R * NB * 64` and do not contain MINB.
`__launch_bounds__(threads, MINB)`'s second argument only sets a *register* budget
so that MINB blocks may be resident.  Pinning it at matvec.cu's production value (2)
therefore keeps the smem footprint at the leanest tier **and** makes every row of
the table differ from the production kernel in exactly `(R, WPB)` — which is the
comparison the ticket wants.  Instantiation count drops from ~112 per type to 82
(`nm bin/g20-scan`: `q4k_g20` 82, `q6k_g20` 82, `f32_g20` 8 symbols).

New output, per variant (`G20|` and `G20J|`):

    blocks  wave_cover(=blocks/SMs)  ms  gbs  bitexact  lsu_pct  little_gbs
            (+ regs/smem/occ_w kept from G20)

and three one-line analyses that answer the ticket without a spreadsheet:

    G20_FIRST56|S1|wpb=..|r=..|blocks=..|wave_cover=..|gbs=..|best_gbs=..|cover_frac=..
        the LARGEST R (cheapest in blocks) whose grid still fills all 56 SMs,
        i.e. literally "which r first makes blocks >= 56", per WPB.
    G20_FLAT|S1|wpb=8|gbs_min=..|r_min=..|gbs_max=..|r_max=..|ratio=..
        flatness over R at WPB=8 -- the control-group self-check: S2/S4 (4096
        rows, already >= 1 wave at every R) must be flat; S1/S3 must not be.
    G20_BEST|S1|r=..|wpb=..|gbs=..|wave_cover=..

`f32` (S5) now has a real WPB sweep instead of being pinned to 8; S5 is 256 rows =
32 blocks at WPB=8 = 0.57 wave, so it is a third small-row data point (though
L2-resident, a different regime).

## 2. Predicted read-out (falsifiable, and the bench prints the numbers itself)

| shape | rows | blocks at R=1,WPB=8 | wave_cover | H2 says |
|---|---:|---:|---:|---|
| S1 q4k gate/up | 512 | 64 | 1.14 | rises until covered, then plateaus |
| S2 q4k attn_qkv (control) | 4096 | 512 | 9.1 | **flat in R** (already covered at R=16: 32 blocks = 0.57 -- the only exception) |
| S3 q6k down | 1024 | 128 | 2.29 | rises until covered |
| S4 q6k attn_qkv (control) | 4096 | 512 | 9.1 | **flat in R** |
| S5 f32 router | 256 | 256 (WPB=1) | 4.6 | small, but L2-resident |

H2 is **dead** if S1/S3's `G20_FLAT ratio` is ~1; H2 is **alive** if `cover_frac`
(first-56 GB/s / best GB/s) is ~1 while the R=16 or WPB=4 rows are much slower.
Falsified on the small shapes is what matters; the 4096-row pair is the control.

**Careful with one thing that G20's table cannot show.** The MoE legs already have
an R knob and their *engine* value is **not 8**:
`model_gpu2.cu:2074-2075` -> `mfl_gu_r = 2` (`ORNITH_MOE_R_GU`), `mfl_down_r = 1`
(`ORNITH_MOE_R_DOWN`), fed to `orn_moe_fused_{swiglu,down}_ind`
(`model_gpu2.cu:3769/3784`) and to the `_ind` fallback (`:3821..3840`).  So:

* S1 (512 rows) in-engine runs at **R=2 => 32 blocks (0.57 wave)**, not the 8 shown
  in the G20 production row;
* S3 (1024 rows) in-engine runs at **R=1 => 128 blocks (2.3 waves)** — *already
  past one wave*, and `_ind` multiplies the grid by `nslab` on top of that
  (`grd(..., nslab)`, matvec.cu:1270).

Therefore the G20 number "S3 64.67 GB/s at 16 blocks" is **not** the engine's
configuration, and "S1/S3 have 4x to gain from coverage" must be re-derived from
the R=1/R=2 rows of the new table, not from the R=8 production row.

## 3. The wiring (item 2 of the ticket) — mechanism in, defaults untouched

| shape | GEMV | knob | default |
|---|---|---|---|
| S1 q4k gate/up (MoE) | `orn_moe_fused_swiglu_ind` / `_ind` | `ORNITH_MOE_R_GU` | **2** (existed) |
| S3 q6k down (MoE) | `orn_moe_fused_down_ind` / `_ind` | `ORNITH_MOE_R_DOWN` | **1** (existed) |
| S2 dn_qkv | `dn_matvec` -> `orn_matvec_q4k` | `ORNITH_DN_QKV_R` | **8** (pre-G21) |
| S2 dn_gate_z (z) | `dn_matvec` -> GEMV | `ORNITH_DN_GATE_R` | **8** |
| S2 dn_ssmout (w_out, nb=16) | `dn_matvec` -> GEMV | `ORNITH_DN_OUT_R` | **8** |
| S4 attn (all projections) | `attn.cu:matvec_any` | `ORNITH_ATTN_R` | **caller's rpw** |

`ORNITH_DN_R` is a fallback for all three delta-net knobs.  New header
`engine/cuda/g21_rsel.cuh` (host-only, cached, prints one
`G21_RSEL|<site>|r=N|from=<env|default>` line per site on first use, and **clamps
loudly** above R=8 rather than silently rounding down).

Functions changed, exactly:

    deltanet.cu : dn_matvec()          -- gained an `rpw` parameter (payload for
                                          orn_matvec_q4k/q6k, no other change)
                  dn_qkv / dn_gate_z / dn_ssmout call sites -- pass g21_*_r()
                  beta / alpha call sites -- pass the literal 8 (unchanged)
                  + #include "g21_rsel.cuh"
    attn.cu     : matvec_any()         -- `const int rpw = g21_attn_r(rows_per_warp);`
                                          used by the two orn_matvec_* calls
                  + #include "g21_rsel.cuh"
    Makefile.g6 : g21_rsel.cuh added to the object dependency list
    g20_geom_scan.cu : grid/columns above
    matvec.cu / moe_fused.cu / packer / model_gpu2.cu / model_gpu2.cuh / selftest.cu: UNTOUCHED

**No default was moved.**  G21 had no window, and the rule is that a compiled-in
default only changes after `bin/g20-scan` produced a memcmp-clean row for that
exact shape.  Unset environment == byte-identical behaviour to pre-G21.

## 4. Missing kernel instances (item 3 of the ticket) — the honest list

| what | served | missing |
|---|---|---|
| `orn_matvec_q4k` / `q6k` (`unroll_for<>`) | R in {1,2,4,8} | **R=16**; NB=16 caps R at 4 (64 KB static smem at NB=16xR=8 is over the 48 KB limit) |
| `orn_matvec_q4k_ind` | R in {1,2,4,8}, NB in {1,2,4,8} | R=16 |
| `orn_matvec_q6k_ind` | R in {1,2,4,8}, **NB in {1,2,4}** | **NB=8 is not instantiated at all** — a 4096-wide Q6_K tensor cannot use the `_ind` path; R=16 also missing |
| WARPS_PER_BLOCK | **8, compile-time constant in matvec.cu** | if the winning config turns out to be **WPB=1/2/4**, that is a *kernel* change (new instantiations at another WPB), not a knob: the ticket must be re-opened for it. WPB is only scannable today, not selectable. |

So: R is freely selectable in {1,2,4,8} at every shape the engine calls; **WPB is
not selectable at all**, and R=16 is selectable nowhere.  Nothing here degrades
silently: `unroll_for<>` rounds down, and `g21_rsel.cuh` clamps with a warning line.

## 5. Target evidence (debian-ip, /home/yu/orith-bench/engine/cuda)

    md5sum (local == remote, byte-identical scp)
      0e00042e53bf008781edfea255686ec4  g20_geom_scan.cu   (G21 grid, new)
      9c0798abc6e7897a513942743526f531  g21_rsel.cuh       (new)
      94ac3dad995826cebcb2148596ddc502  deltanet.cu        (0148bf14.. -> wired, LF kept)
      4b7dd654c2d40859733b1d45da4d6d8e  attn.cu            (c439288a.. -> wired)
      e9f4620a311374648175b24077c8a32e  Makefile.g6        (61d8a9dc.. + g21_rsel.cuh dep)
      923a60fff9385de9b6e900b6b070086b  matvec.cu          (untouched)
      08d4e513230ea7ef7a28369f19e8a0d6  model_gpu2.cu      (untouched, CRLF kept)
      cf2abccf64f191566dafdcb6e9b69d53  model_gpu2.cuh     (untouched)
      3024e22866c11d2847add2abbb725ed2  selftest.cu        (another worker's; untouched)

    make -f Makefile.g6 all -j4        -> ALL_RC=0, error_lines=0
    make -f Makefile.g6 g20test -j4    -> G20TEST_RC=0
    sh matvec_sass_guard.sh            -> SASS_GUARD|summary|status=PASS
                                          q4k_matvec_r<8,8> instr=2766 k_total=5.402
                                          q6k_matvec_r<8,8> instr=3690 k_total=7.207
    bin/: g14-selftest 6390776, g15-selftest 6458512, g20-scan 16253280,
          g8-selftest 16301888, ornith-gpu2 17576296, (gpu-selftest/g7 stale)

The edit itself was applied by `tmp/g21/wire.py`, which **asserts each pattern
occurs exactly once and writes nothing if any does not** (STATE 27.3: a non-unique
global replace silently did the wrong thing and the build still said rc=0).  It is
idempotent in the safe direction: re-running it now fails loudly, it cannot apply
the patch twice.  `.g21bak` copies of both patched files are on the target.

## 6. The window (2 minutes, one command)

    cd /home/yu/orith-bench/engine/cuda
    CUDA_VISIBLE_DEVICES=1,2 ./bin/g20-scan --lat=800 --clk=1.328 > /tmp/g21_scan.txt 2>&1
    python3 g21_analyze.py /tmp/g21_scan.txt        # table + verdicts

    # per-shape A/B of the engine's own knobs, no rebuild, BARE 32 tokens each:
    ORNITH_MOE_R_GU=1 ./bin/ornith-gpu2 ...         # S1: 32 -> 64 blocks
    ORNITH_MOE_R_DOWN=2 ./bin/ornith-gpu2 ...       # S3: 128 -> 64 blocks
    ORNITH_DN_QKV_R=4 ORNITH_ATTN_R=4 ./bin/ornith-gpu2 ...

Order matters: run the bench first (it is memcmp-gated), then A/B, then decide the
default.  Do **not** expect micro-bench gains to appear 1:1 end-to-end: S2 measures
219 GB/s standalone and 129 GB/s as `dn_qkv` in-engine, i.e. ~40% is lost *between*
segments (STATE 29.4).  Two numbers, reported separately, always.

## 7. Not done (deliberately)

* No GPU number of any kind.  The table in s2 is a *prediction with a measurement
  harness attached*, not a result.
* No default moved; no BARE tok/s claim; the 66.2 -> 75 target is untouched.
* g1/g4/g14/g15/BARE gates not run (they need the cards).  The build gate and
  SASS_GUARD, which need no GPU, are green.
