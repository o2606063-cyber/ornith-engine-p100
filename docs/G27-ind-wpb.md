# G27 — `_ind` 的 WPB 维度：做了什么、量到了什么

日期：2026-11-27 17:2x｜Worker｜私有构建树 `~/g27/engine`，交付进 `~/orith-bench/engine/cuda`

## 1. 追加的实例（只 append，原 kernel 一字符未改）

`engine/cuda/matvec.cu`（+26 348 B，gen 脚本 `tmp/g27/gen.py`，断言替换计数）：

| 新 kernel | 模板 | 实例数 |
|---|---|---|
| `q4k_matvec_ind_rw<WPB,R,NB>` | WPB{1,2,4} × R{1,2,4,8} × NB{2,4,8} | 36 |
| `q6k_matvec_ind_rw<WPB,R,NB>` | 同上 | 36 |

入口 `orn_matvec_q4k_ind_w` / `orn_matvec_q6k_ind_w`（参数尾部 `int warps_per_block`）。
`wpb <= 0` 或 `wpb == 8` → 直接 `return orn_matvec_q{4,6}k_ind(...)`，字节不变。
超出集合（如 nb=1）→ 一行 `MATVEC_W|...` 后回落原路径，从不静默取整。

`engine/cuda/moe_fused.cu`（+13 230 B）：`mfl_q4k_swiglu_ind_w_kernel`、
`mfl_q4k_down_ind_w_kernel`、`mfl_q6k_down_ind_w_kernel`，同一 (WPB,R,NB) 集合（108 个），
入口 `orn_moe_fused_swiglu_ind_w` / `orn_moe_fused_down_ind_w`（+`int warps_per_block`），
声明加在 `moe_fused.cuh`。

**NB 为什么含 2**：down 是 2048×512 ⇒ NB=2；scan 的 S3 赢家（r4w1）正是这个形状。
NB=4/8 按 G22 的服务集保留（q6k 的 NB=8 没有退回去）。

## 2. `moe_fused.cu` 的签名改法

**没有改原函数签名**——只加 `*_ind_w` 版本。`--moe-fused`（devroute）分支的 4 个调用点、
原 6 个 kernel、原 2 个入口都一字未动。`model_gpu2.cu` 只改两处：
新增 `g27_moe_x_wpb()`（`ORNITH_MOE_X_WPB`，默认 **8**）与 `leg_ind` 分支里 5 个调用点
（ORNITH_LEGF1=1 的 gate+up / down 两个、LEGF1=0 的 gate/up/down 三个）。
`model_gpu2.cu` 保持 CRLF（4631 行）。

## 3. 判据（全部在目标机实测）

| 项 | 结果 |
|---|---|
| `SASS_GUARD` | **PASS**（q4k `2766/5.402`、q6k `3690/7.207` 不动；`_ind` delta 60 / 66 / 0） |
| g1 / g4（`ORNITH_DUMP_DIR=/tmp/dump-g2`） | **23/23**、**46/46** |
| g14 / g15 / g20-scan | 26 PASS / BITEXACT / 81 variants bitexact=81 |
| 新 twins 位相等（新写的 `bin/g27-bitcheck`） | **80/80 `memcmp=0`**（5 形状 × R{1,2,4,8} × WPB{1,2,4,8}） |
| 从零构建（私有树 `rm -rf obj-g6`） | `make -f Makefile.g6 all` **RC=0**，0 error |

## 4. 性能：BARE 没拿到，微基准给了否证

17:06 起 strata 重新占满两张 P100（15.3 GB/卡），**不能停服务**⇒ BARE tok/s 与
`--time-account` 的 2.90 ms 断言**都没有测**。改用单卡（卡 2；卡 1 被占）合成 slab 的
cudaEvent 微基准（800 iter × 3 pass，表内为 3 次中位数）。注意 footprint ≤ 4.7 MB，
会部分命中 P100 的 4 MB L2 ⇒ **绝对值偏乐观，形状之间可比**。

`gate+up`（512×2048 Q4_K，nslab=4，今值 r=2/w=8）：

```
r2w8 244 GB/s   r2w2 242   r2w1 238   r2w4 240   r4w2 251   r4w8 210   r8w2 228
```

`down`（2048×512 Q6_K，nslab=4，今值 r=1/w=8）：

```
r1w8 0.0207 ms / 166 GB/s     <- 今值
r1w2 0.0196 / 176  (+6%)      r2w8 0.0196 / 175  (+6%)
r4w8 0.0226 / 152  (-9%)      <- 只开 R 更差
r4w1 0.0146 / 236  (+42%)     r4w2 0.0147 / 233  (+40%)
```

结论：
* **gate/up 上 WPB 无效**（±3% 噪声内）；
* **down 上「R 与 WPB 成对」第四次复现**，且两者单独都无效（r4w8 反而 −9%）；
* 折算 ≈ 0.0061 ms × 40 层 = **0.24 ms/token ≈ +1.9% tok/s** ⇒ 在 ±3% 噪声内，
  **不是** 2.90 → <2.2 ms 那 0.7 ms。融合后 grid 已有 `nslab × nrows/(R·WPB)` 个块，
  G20-S1「只有 8 个 block」的困境不复存在——成对规律不能从 dn_qkv 直接外推。

## 5. 下一个窗口该测什么

`ORNITH_MOE_X_WPB=2` **`+`** `ORNITH_MOE_R_DOWN=4`，并加一组
`ORNITH_MOE_R_DOWN=4`（wpb 留 8）作对照——用来判定是「配对」还是「R 单独」。
预计 +2% 量级，务必 3 次测量取中位数。

## 6. 证据

远端 `md5sum`：
```
5c2bd7922689516698a1dcb7ca155195  matvec.cu
0629ba6317282bd184f2c2eca04322c3  moe_fused.cu
e220d65e350d3cf897418baec1fbb18f  moe_fused.cuh
60ae77078670fc547331da6e13bbea51  model_gpu2.cu   (file: CRLF line terminators)
```
`ls -la bin/`：`ornith-gpu2 25399848 17:08`、`g8-selftest 24104040 17:08`、
`g14-selftest 12243952 17:08`、`g15-selftest 12322944 17:08`。
`make -f Makefile.g6 all` → **RC=0**（私有树从零再验一次 RC=0、0 error）。
`nm` 四个 `_w` 符号均为 `T`（已链接，不是死代码）。备份：`*.cu.bak-g27` 四份。

## 7. 未做 / 不做

* 默认值仍是 8（未推未验证的默认值）。
* 没碰 `matvec.cu` 既有 tracked 实例、packer、`SASS_GUARD` 阈值、
  `moe_fused.cu` 里这两个函数之外的代码、`g21_rsel.cuh`、`common.cuh`。
* 本机 `engine/cuda/*.cu` **没有**被覆盖（本机副本本来就落后于目标机，例如
  model_gpu2.cu 14:35 vs 15:09）。补丁后的完整文件在
  `tmp/g27/{matvec,moe_fused,model_gpu2}.new.cu` 与 `moe_fused.new.cuh`，
  与目标机上的交付件 md5 相同（见表）。
* 复现用脚本：`tmp/g27/gen.py`（追加实例）、`tmp/g27/patch_wire.py`（接线）、
  `g27_ind_bitcheck.cu`（80/80 位相等）、`g27_ind_bench.cu`（微基准）、
  `run_correct.sh` / `run_bare.sh` / `evidence.sh`。

