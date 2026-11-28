# G65 -- mscale: multiply or cancel? Net 1.0 wins. Landed in the shared tree.

Worker G65, 2026-11-28 09:43-10:15 (+08:00). Private tree `/home/yu/g64tree`
(unchanged), shared tree `/home/yu/orith-bench` (INSTALLED), logs `/home/yu/g65/`.
GPU free throughout (24/4/4 MiB idle). No ORNITH_DUMP_DIR was ever exported.
ASCII+LF only, no downloads.

## 1. The ticket's 4K meter is degenerate -- read this first

`/home/yu/g58/ids4096.txt` is NOT text: it is a synthetic **id ladder**
(1000, 1037, 1074, ... step +37), same as ids512.txt. On it every leg emits a
2-token limit cycle, native included:

```
A (YARN=0) = [198,197,197,1,197,197,328,197,197,1, ...]
B (mscale 1.069315) = [198,11,197,11,197,11, ...]
C (mscale 1.0)      = [198,197,197,1,197,197,220,188,220,188, ...]
GEN agree vs A:  B 11/32 (34.4%)   C 6/32 (18.8%)   B vs C 3/32
A1 vs A2 (determinism) = 32/32
```

Leg A is deterministic but degenerate, so this prompt cannot rank legs: it
measures numeric divergence that any tiny table change amplifies into a
different cycle. G64's "11/32" is that artifact, not a quality verdict.

## 2. Real-text rerun (the decisive number)

12000 chars of ASCII docs /home/yu/g{11,31,22,23}*.txt + bench-q2_0.md ->
**n_prompt = 6597 tokens** (still << 262144 trained context), 32 greedy tokens,
one process per leg:

```
A (YARN=0, native)                    RA
B (YARN=1, mscale 1.069315)           RB  = loops [220,16,21,42]
C (YARN=1, ATTN_FACTOR=0.93518 -> 1)  RC
CMP|A_vs_B|6/32=18.8%|prefix=4
CMP|A_vs_C|31/32=96.9%|prefix=31      <- only the last token differs
CMP|B_vs_C|6/32=18.8%
```

**mscale is the culprit.** strata/HF's 1.069315 collapses generation; the
llama.cpp net-1.0 leg reproduces native almost bit-exactly. The metric is
switch-sensitive (B moves it), so this is not a silent-meter illusion.

Not measured: logits top-1 agreement. `--parity-out` emits gen_ids only; the
`--dump-cuda` all-logits route is 3.8 GB/leg at this length (G64's reason).
Not measured: 8K retest -- 4K/6.6K separated cleanly, budget was gone.

## 3. Judgment

Rule 1 of the ticket applies: **C >> B (31/32 vs 6/32) => use net 1.0, set
ATTN_FACTOR default to 0.93518.** freq_scale and the mix window are NOT
implicated (leg C keeps exactly those and still matches native).

## 4. Landed in the shared tree /home/yu/orith-bench/engine/cuda

```
pre : rope.cu f496be8f  model_gpu2.cu feba7fd1  attn.cu 3c8a06f2   PRE_ASSERT|PASS
bak : rope.cu.g65bak (=f496be8f)  model_gpu2.cu.g65bak (=feba7fd1)
post: rope.cu 68977773  model_gpu2.cu bc3ae84f  attn.cu 3c8a06f2 (untouched)
      ORNITH_ROPE_ATTN_FACTOR default 1.0 -> 0.93518 (exactly 1 site)
      CR bytes 1 -> 0, non-ASCII 0  (G64's rope.cu carried one stray CR)
build: make -f Makefile.g6 -j8 all -> rc=0
```

Verification on the shipped build:

```
ROPE_SCALE|type=none|mscale=1.000000        (default path unchanged)
ROPE_SCALE|type=yarn|mscale=1.000002        (net 1.0 now the default)
shared native      vs g64tree RA  = 32/32   (cross-tree determinism)
shared YARN=1 def  vs g64tree RC  = 32/32   (shipped default == good leg)
shared YARN=1 def  vs native RA   = 31/32 = 96.9%   (>= 28/32 -> land rule met)
SASS_GUARD|q4k_matvec_r<8,8>|instr=2766|k_total=5.402|PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|PASS
SASS_GUARD|summary|status=PASS
BARE 32 x3: gen_ids_equal=YES first_diff=-1, 3/3 PASS (11.51-11.84 ms/token)
```

## 5. Next ticket

1. 8K+ retest of the now-default leg on real text, and 512K needle with
   net 1.0 -- the 465 s/leg window.
2. A real long-context quality meter (text prompt + ppl on a token subset) is
   still missing; the synthetic id-ladder prompt should be retired as a quality
   gate and kept only as a bit-equivalence check.
