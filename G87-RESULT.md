# G87 -- paired (R, WPB) retune of the 2048-row dense GEMVs + kv_append census

CPU lane only. No GPU touched, no PID touched, `ORNITH_DUMP_DIR` not exported, no
weight downloaded, `-arch=sm_60` everywhere, fp32 accumulate, no half2, no P2P.
Private tree `/home/yu/g87tree` (copy of the shared `engine/`), logs `/home/yu/g87/`.
Shared tree source files: **unmodified** (matvec.cu `e078e4b397b13f0c20e753d154dd31d0`,
g21_rsel.cuh `a027294bc6c7b27b7237df59efce8b3e`). G87 bytes live in
`tmp/g87/` and were installed only into the private tree
(matvec.cu `084a9aae852c7c4afed70a2783842361`, g21_rsel.cuh `0c8febf6eccfd89f509804da9b98b9fa`).

## 1. Why 32 blocks -- the formula

`matvec.cu` geometry (q4k_matvec_r / q4k_matvec_rw, and the G22 `_w` entry points):

```
blocks   = ceil(nrows / (R * WPB))
threads  = WPB * 32                (warp = 32 lanes, one warp owns R rows)
smem     = WPB * R * NB * 64 B     (static scale stash `stab`)
nrows = 2048, R = 8 (g21 default), WPB = WARPS_PER_BLOCK = 8, NB = ncols/256 = 8
      -> rows/block = 64 -> blocks = ceil(2048/64) = 32
__launch_bounds__(WPB*32, 2) -> block ceiling = 2 x 56 SM = 112
      -> 32 blocks = 29 % of 112 (0.57 wave of 56)
```

**Exact 56 and exact 112 are unreachable.** `R*WPB` is a product of two powers of
two, so for 2048 rows only rows/block in {8,16,32,64,128} exist -> 256/128/64/32/16
blocks. 56 blocks would need rows/block = 36.57, 112 would need 18.29. The two
reachable wave-fills are **64 blocks (rows/block 32)** and **128 blocks (16)**.

## 2. Paired candidates (measured with ptxas -v, sm_60, q4k NB=8 = 2048x2048)

| cand | R | WPB | thr/blk | rows/blk | blocks@2048 | regs | smem | kernel family | fits? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 4 | 128 | 32 | **64** | 104 | 16 KB | `q4k_matvec_rw` | yes (cap 256) |
| 2 | 4 | 4 | 128 | 16 | **128** | 87 | 8 KB | `q4k_matvec_rw` | yes |
| 3 | 8 | 2 | 64 | 16 | **128** | 104 | 8 KB | `q4k_matvec_rw` | yes (cap 512) |
| 4 | 4 | 8 | 256 | 32 | **64** | 87 | 16 KB | `q4k_matvec_r` (G13-gated) | yes (cap 128) |
| 5 | 2 | 8 | 256 | 16 | **128** | 86 | 8 KB | `q4k_matvec_r` (G13-gated) | yes |

Controls, deliberately **not** wired: R=16/WPB=4 -> 32 blocks (no gain) and 177-182 regs
q4k / 248 regs q6k -- smem (32 KB) and the 256-reg cap still fit, but 177-248 regs is
the occupancy cliff G22 already measured. **WPB=16 is infeasible** under
`__launch_bounds__(...,2)`: 2x512 threads/SM caps at 64 regs and the cheapest q4k NB=8
instance needs 86-92, so it would spill. No WPB=16 instance was added.

q6k NB=8 for the same pairs: (8,4)=194 regs/16 KB, (4,4)=140/8 KB, (8,2)=194/8 KB,
(4,8)=140/16 KB, (2,8)=128/8 KB -- all inside the cap.

## 3. Code changes (private tree)

* `g21_rsel.cuh` -- new **G87 pair section**: `ORNITH_DN_RK`, `ORNITH_ATTN_RK`,
  `ORNITH_GEMV_RK`, syntax `"R,WPB"` or a candidate index `1..5`. Precedence
  `<site>_RK > ORNITH_GEMV_RK > <site>_R / <site>_WPB > default`. The existing
  single-knob accessors (`g21_dn_qkv_r/gate_r/out_r`, `g21_attn_r`, `g22_dn_wpb`,
  `g22_attn_wpb`) consult the pair first, so one variable moves **both** halves of
  rows/block atomically -- no reachable state with R moved and WPB not.
  An unserved pair is refused loudly and both halves stay on the old path.
* `matvec.cu` -- **new instances only**: the Q4_K rw family now also serves
  **nb = 1** (`q4k_matvec_rw<WPB,R,1>`, 5x3 = 15 new kernels, 27-79 regs, 64 B-2 KB
  smem) plus one additive dispatch arm. This is the one real gap: `ffn_down_shexp`
  (2048 x 256, 40 calls/token, 32 blocks) had **no** WPB lever at all. The
  nb = 4 / nb = 8 arms and every tracked kernel are textually untouched.

## 4. Verification (CPU)

```
ENC|matvec.cu|CR=0|nonascii=0|PASS           ENC|g21_rsel.cuh|CR=0|nonascii=0|PASS
cubin nvcc -arch=sm_60 rc=0
SASS_DIFF|identical=135|changed=0|removed=0|added=15|status=PASS
   (the 15 added are exactly the q4k_matvec_rw nb=1 instances; the 135 pre-existing
    functions, incl. q4k_matvec_r<8,8> and q6k_matvec_r<8,8>, are byte-identical SASS)
SASS_GUARD|q4k_matvec_r<8,8>|instr=2766|k_total=5.402|PASS   (thresholds untouched)
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|PASS
SASS_GUARD|summary|status=PASS
DEFAULT_PATH|status=IDENTICAL|bytes=392   (host selftest, no env, pre-G87 header vs G87)
all 12 TUs of engine/cuda compile rc=0
```

`M0B0 KV md5 2f527fe798a92119eadc70dd6b0fd123 / 86,835,200 B / GEN32 EQUAL` is a
**GPU-produced** artifact and cannot be re-derived on the CPU lane. What is proven
here is everything the md5 would be sensitive to at code level: the tracked kernels'
SASS is byte-identical, the default dispatch resolves to the same kernels and the
same r/wpb values, and the only new symbols are never reached with no env set.
The md5/GEN32 re-check belongs to the serial GPU lane.

The pre-existing `make` link step fails identically in the **pristine** tree and the
G87 tree (`undefined reference to main`: `main_gpu2.cu` is not in `CUFILES`) -- not a
G87 regression; every object compiles.

## 5. kv_append: why exactly 2 blocks

`kvcache.cu:216`: `kv_append_kernel<<<ceil(n/threads), threads>>>` with
`threads = 128` and `n = kv->row_elems = n_head_kv * head_dim`. Per card the
attention core sees `n_head_kv = 1`, `head_dim = 256` -> **n = 256 -> 2 blocks**.
It is **not** one block per card: it is one (layer, position) append of a 256-element
row on one card. The kernel body is one element per thread
(`i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return;`), so the whole job is
256 elements = 1 KB fp32 (512 B f16) for K plus the same for V.

**Conclusion: this is work-limited, not wave-limited -- more blocks cannot help.**
A 56- or 112-block grid would launch 54-110 blocks that exit at the first line.
G83's "2 -> 8 blocks" (64 thr x 4 blocks) only re-partitions the same 256 threads and
adds grid overhead. The only real options are (a) fewer, larger blocks
(`threads = 256` -> 1 block, half the launch/scheduling slots), or (b) folding the KV
write into a kernel that already runs at that point (the scores prologue / the
delta-net or RoPE pass), removing 10 serialized 2-block launches per token. (b) is a
fusion change, and kvcache.cu semantics are out of scope for this lane.

## 6. Next (GPU lane, serial)

Run the pairs through `ORNITH_DN_RK` / `ORNITH_ATTN_RK` = 1..5 and the explicit
`"R,WPB"` forms, 32-token greedy, compare gen_ids against
`11751 13 198 32 ... 2519` (EQU) and record tok/s per pair. Expect the 64-block pair
(1) to be the safe first move (same R=8 arithmetic as today, only the block shape),
(2)/(3) to trade warp count for waves, and (4)/(5) to be the cheapest validation
because they run the already G13-gated kernel.
