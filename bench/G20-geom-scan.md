# G20 -- geometry / occupancy scan bench + the gap protocol (no GPU used)

Deliverable of the G20 worker. **No GPU window was taken**: at 12:34 the target
had a live `ornith-gpu2` (pid 1415968, 10.3 GB on both P100s), so nothing was
run.  Everything below is code + static evidence + a target-machine build.

## 1. The scan bench: `bin/g20-scan` (`engine/cuda/g20_geom_scan.cu`)

`make -f Makefile.g6 g20test` -> `bin/g20-scan`, 16 899 136 B.  Built on the
target in 24 s, `rc=0`.

What it does, per shape:

1. runs the **production** kernel (`orn_matvec_q4k/q6k/f32`, rpw=8) as the
   reference and times it with the same protocol;
2. sweeps **R x WPB x MINB** (rows-per-warp, warps-per-block,
   `__launch_bounds__(threads, MINB)`), times each variant;
3. **memcmp's** every variant's `y` against the production `y` (bit gate, not
   epsilon);
4. prints `blocks, regs, smem, occ_w, ms, gbs, bitexact, lsu_pct, little_gbs`.

Grid actually instantiated (from `cuobjdump -sass` on the target):

    G20_SASS|variant_kernels=q4k_g20|n=112
    G20_SASS|variant_kernels=q6k_g20|n=112
    G20_SASS|variant_kernels=f32_g20|n=12

Shapes (`--only=S1,...`):

| id | shape | why |
|---|---|---|
| S1 | q4k 512 x 2048 | gate/up (512 rows) |
| S2 | q4k 4096 x 2048 | attn_qkv after TP2 (4096 rows) |
| S3 | q6k 1024 x 512 | ffn_down after TP2 (NB=2) |
| S4 | q6k 4096 x 2048 | attn_qkv on the 14 Q6_K layers |
| S5 | f32 256 x 2048 | router |

Variant bodies are `matvec.cu`'s text with three token substitutions
(`WARPS_PER_BLOCK`->`WPB`, `(…,2)`->`(…,MINB)`, kernel name).  `matvec.cu` is
**not modified** (md5 923a60f…), and `SASS_GUARD|summary|status=PASS` was re-run
on the current binary after the build:

    SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
    SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS

Because `matvec.cu` is linked into the same binary as the reference, a variant
that differs in ANY bit fails the run (`G20_SUM|status=FAIL`, exit 1).

## 2. The prediction (falsifiable, three competing hypotheses)

For a K-quant GEMV one warp loads x once per block and R rows of weights, so per
token the weight LDGs are invariant in R while the **x LDGs scale as 2/R** of
them.  For S2 (4096 x 2048, NB=8) at WPB=8 the grid is

    R=8  -> 64 blocks over 56 SM  = 1.14 waves
    R=4  -> 128 blocks            = 2.3 waves
    R=2  -> 256 blocks            = 4.6 waves
    R=1  -> 512 blocks            = 9.1 waves

and for S1 (512 rows) / S3 (1024 rows) R=8 gives **8 blocks / 16 blocks**, i.e.
14% / 29% of the machine.

* **H1 "16 LD/ST units/SM saturated"** (the ticket's hypothesis): opt R is where
  the LSU is busy.  Its own arithmetic refutes it before the window: 16 LD/ST
  per SM retires 64 B/cycle of warp loads, so the ceiling is
  56 x 64 B x 1.328 GHz = **4.76 TB/s**.  At 66.2 GB/s the LD/ST path is
  **1.4% busy**; at 165.8 GB/s, 3.5%.  A resource that is 1.4% busy is not the
  constraint.  `lsu_pct` is printed per variant so this is checkable, not
  asserted.
* **H2 "wave coverage"** (my prediction): throughput should track
  `min(1, R*WPB*56/nrows)` for small row counts -- S3 at R=8 (16 blocks) should
  be **<= 29%** of S3's best R, S1 at R=8 (8 blocks) **<= 14%** of S1's best,
  while S2 only loses the 1.14-wave tail.  Falsified if the small shapes are
  flat in R.
* **H3 "in-flight bytes / Little"**: `gbs ≈ 56 * occ_w * R * 128 B / latency`.
  Falsified if measured gbs is flat while `little_gbs` doubles from R=4 to R=8.

If H2/H3 hold and H1 dies, the upstream `mmvq-rows-per-block-sm60` +23% is a
**grid/wave** effect for them too, and the R table must be **per shape**: any
single global R (including today's 8, which G14 already force-lowers to 1 for
nrows<=256) leaves 3.4x on the 512-row shapes.

## 3. Gap measurement (`tmp/g20/gap.py`)

The instrumentation already exists: `TIME_ACCT_AVG_GAP|from=|to=`, `card=|span=|
busy=|idle=|starv=`, `TIME_ACCT_SUM|issue_us_per_launch=`.  `gap.py` turns it
into one of three verdicts, from three independent numbers, because one
indicator has misled this project four times:

    A holes between segments   idle/span > 5%   + the gap table names both ends,
                                                 and the `to` segment's starv
                                                 says HOST_ISSUE vs DEPENDENCY
    B busy but serialised      busy/span > 95% and wall ~ span
    C two-card imbalance       span or busy delta > 5% (G10 saw 23.4%)

It also prints `dev_share_of_wall`.  On a synthetic log built from the G18
segment numbers, the dense segments are **3.08 ms of a 15.1 ms token = 20%** --
so "the whole token runs at 66.2 GB/s" is an aggregation artefact: the token is
mostly NOT in the dense GEMVs, and the 4.3 ms roofline is not 4.3 ms of the
token's critical path until B is proven.

Protocol for the window (`engine/cuda/g20_gap.sh`, two runs, no
`--launch-inventory` in the timed one):

    (1) --attn-prof --time-account=2 --n-predict 8   -> gap.py  (verdict + holes)
    (2) --launch-inventory (separate run)            -> only for launch counts
    (3) bin/g20-scan --lat=800 --clk=1.328           -> R/WPB/MINB table + memcmp

## 4. Target evidence (debian-ip, /home/yu/orith-bench/engine/cuda)

    md5 (local == remote, byte-identical via scp, LF on target)
      561fb8749a3f2e07fa45175873510adb  g20_geom_scan.cu   (new)
      61d8a9dceace273ab8bc9781abd9973f  Makefile.g6        (+26 lines, G20 target only)
      923a60fff9385de9b6e900b6b070086b  matvec.cu          (untouched)
      08d4e513230ea7ef7a28369f19e8a0d6  model_gpu2.cu      (untouched, CRLF kept)
      cf2abccf64f191566dafdcb6e9b69d53  model_gpu2.cuh     (untouched)
      0148bf143db07c3b3bf0d563000f636e  deltanet.cu        (untouched by me)
      82776f83abd4322399a9a66a5459f3be  g15_selftest.cu    (untouched by me)
      3024e22866c11d2847add2abbb725ed2  selftest.cu        (another worker's; untouched)

    make -f Makefile.g6 g20test -j4   -> BUILD_RC=0, 0 error lines, 24 s
    bin/g20-scan 16899136 B  (ls -la above)
    SASS_GUARD|summary|status=PASS  (re-run on the current binary)

`Makefile.g6` diff against the pre-push remote copy is the 26-line G20 block at
the end plus pre-existing trailing blank lines; `g20-scan` is **not** in `all`,
so this ticket cannot break the window's `make -f Makefile.g6 all`.

## 5. What is NOT done (deliberately)

* No default changed.  No R table wired in.  `matvec.cu`, `moe_fused.cu`, the
  packer, the `_ind` variants and `SASS_GUARD` are untouched.
* No GPU numbers: the window was busy.  The bench prints the table; the R choice
  per shape needs one run of `bin/g20-scan` (~1-2 min for all 5 shapes).
