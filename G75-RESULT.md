# G75 — 把 dense 投影也批量（layer-major，MoE 那条的路子）

树 `/home/yu/g75tree`（共享树 `/home/yu/orith-bench` 已落）。日志 `/home/yu/g75/`。
脚本 `r1.sh`(红线) `r2.sh`(自然文本+对照) `r3.sh`(PROJ=1 性能) `r4.sh`(decode+门禁)
`land.sh`(落树)，分析 `acc75.py` / `ties.py`，补丁 `patch.py` `patch2.py` `patch3.py`。

## 0. 一句话

四个投影入口（attn wq/wk/wv/wo、dn w_qkv/w_gate/beta/alpha/w_out）改成 **每层一次 M=n 的
GEMM**，`orn_attn_core` / `orn_dn_core` 保持逐 token（scan 仍逐 position 串行）；
**n=4096 116.6 → 163.6 tok/s (+40.3%)**，自然文本五项判据全过，`=0` 红线逐字节不变。

## 1. 改了什么（一个文件 + 一个纯新增函数）

| 文件 | 内容 | md5 |
|---|---|---|
| model_gpu2.cu | `g75_buf` / `g75_alloc` / `g75_dn_off` / `g75_slot_ok` / `g75_layer_ok` / `g75_dn_weights` / `g75_dn_gate_rows_kernel` / `g75_dense_batch` / `g75_proj_on`，驱动里加一个分支 | `e7b49eff` → `ecf916bc77d69ba9bff2469db2c2f9a9` |
| attn.cu | **纯新增** `orn_attn_ws_swap_rows()`（+23 行，算术零改动） | `3c8a06f2` → `c430eba52f417b38299d79bc2cc3b5c9` |
| attn.cuh | **纯新增** 该原型（+6 行） | `9aae48a4` → `09eeaa580cc15de6b99e924a024700f8` |

`deltanet.cu/cuh`、`gemm_q4k.*`、`moe_batch.*`、`kvcache.cu`、`matvec.cu`、`moe_fused.cu`、
`g21_rsel.cuh`、`rope.cu`、packer、`Makefile.g6`：**未动**。

### 批量表

| 层 | 批量（每卡 1 次 M=n，`orn_gemm_{q4k,q6k}_ex`，fp32 累加） | 保持逐 token |
|---|---|---|
| full attn (3,7,..,39) | B1 attn_norm(1 发) · B2 wq · B4 q 头 norm(1 发，n·n_head 行) · B5 wv · B6 k 头 norm(1 发) · B7 wk · B11 wo | B8–B10 `orn_attn_core`（iMRoPE/KV append/因果注意力/sigmoid 门）· reduce · 残差 · post_norm |
| delta-net (其余 30 层) | A1 attn_norm · A2 w_qkv · A3 w_gate · beta · alpha · A5/A6 gate(1 发，写进 strided 行) · A15 w_out | A7–A14 `orn_dn_core`（conv1d/qknorm/**串行 scan**/norm_gated）· reduce · 残差 · post_norm |

中间缓冲（每卡）= `hn(n×2048) big(n×4096) a1/a2/a3(n×2048×3) kb/vb(n×256) out(n×2048)
sc(n×16448) ba/bb(n×16)`：**n=512 61.2 MiB，n=4096 490 MiB**。
`sc` 的 16448 = deltanet `dn_layout()` 的镜像，分配时硬断言 == 导出的
`orn_deltanet_scratch_floats()`。delta-net 的 row gather/scatter 用 3 次
`cudaMemcpy2DAsync`（qkv 进、z 进、o 出），总量 8.6 GB @n=4096 ≈ 0.1% wall。
core 的 workspace 用 `orn_attn_ws_swap_rows` 指向第 i 行，层末换回。

## 2. 自然文本五项判据（1414 token，同 binary、同 prompt、只翻 PROJ 0→1）

| # | 判据 | 结果 | 门 | |
|---|---|---|---|---|
| 1 | margin≥0.10 过滤后 top-1 | 1305/1311 = **99.54%** | ≥99% | ✓ |
| 2 | 全部 position top-1 | 1377/1414 = **97.38%** | ≥95% | ✓ |
| 3 | 对方 argmax 落在本侧 top-5 内 | **1414/1414 = 100%** | 100% | ✓ |
| 4 | ppl | 37.657802 / 37.595839，rel **1.65e-3 (0.165%)** | ≤0.5% | ✓ |
| 5 | 两次独立运行逐位一致 | 两模式 logits+KV 各两次逐字节相同 | — | ✓ |

补充（如实）：top-5 集合相同 918/1414=64.9%，top-1 logit 差中位 4.0e-2 / max 3.1，
37 个 top-1 分叉里 31 个至少一侧 margin<0.10，6 个两侧 margin 都≥0.10（1 个 ≥0.5）。
比 MoE 那条（top-5 99.86%、logit 差 3.8e-6）大两个数量级：dense 投影每层 8 个 GEMM × 40 层，
分块 GEMM 的 K 累加顺序与逐 token GEMV 不同，差值再经 delta-net 递推放大。
**旁证**：`--ids ids512` 上 `PROJ=1` 的 GEN32 仍 **EQUAL**(32/32)。
`PROJ=0` 的 logits/KV 与 G74 已验收 b1 **逐字节相同**（`0cde67ab…`/`0beecef2…`）⇒ `=0` 未漂移。

## 3. prefill tok/s（各 3 次，丢首跑取中位；与本次同 binary 的对照同测）

| n | `PROJ=0`（对照，基线） | `PROJ=1` | 涨幅 | 目标 |
|---|---|---|---|---|
| 512 | 121.37（121.1） | **171.04** | **+40.9%** | — |
| 2048 | 118.04（118.0） | **171.57** | **+45.3%** | — |
| 4096 | 116.64（116.6） | **163.58** | **+40.3%** | ≥140 ✓ |

自然文本 1414 token 同一 A/B：93.47 → 123.81 tok/s（+32.5%），两模式各自两次 ±0.1%。
`ms_per_tok` n=4096：8.57 → 6.11。三项都是 host 侧 `wall_ms` 推的同一口径，不是 `dense_ms`。

## 4. 红线 / decode / 门禁 / 落树

* **=0 红线**：`LAYERMAJOR=0 BATCH_MOE=0 PROJ=0`，n=512 KV **`2f527fe798a92119eadc70dd6b0fd123` /
  86,835,200 B / GEN32 EQUAL(32/32)**；落树后在同一 binary 上复验同值。
* **decode 零影响**：BARE 32 ×3 `gen_ids_equal=YES`，三次互相 EQUAL 且与 g73 落地 binary
  **逐 token 相同**；`ms_per_token` 11.86/11.51/11.87 中位 **11.86**（G74 11.97；PROJ 只在前缀路径上）。
* **SASS_GUARD PASS**：q4k 2766/5.402、q6k 3690/7.207 未动，三条 `_ind` delta PASS。
* **g1 23/23 · g2 9/11（两条已知）· g3 单跑 7/7 · g4 46/46**，
  `ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0`（dr-xr-xr-x，只读）。
* **落树**：pre md5 硬断言（`e7b49eff`/`3c8a06f2`/`9aae48a4`）→ `.pre-G75` 备份 → 安装 →
  post md5 硬断言 == 源 → `make -f Makefile.g6 -j8 all` **rc=0** →
  `G6 DRY_RUN|status=PASS`（card 9.563 GiB，gpu_touched=0，`--bogus-flag` 仍报错）→
  落树后红线 + BARE + 性能复验。

## 4b. 落树后复验（共享树 binary）

```
RED LINE  md5=2f527fe798a92119eadc70dd6b0fd123 bytes=86835200 GEN32 EQUAL(32/32)
BARE 32 x3  gen_ids_equal=YES x3, mutually EQUAL, == g73 landed binary
            ms_per_token 11.98 / 11.66 / 11.76   median 11.76
PROJ=1 n=512  171.289 / 170.623 / 171.297  median 171.29
       n=2048 171.508 / 171.401 / 171.531  median 171.51
       n=4096 163.523 / 163.685 / 163.607  median 163.61
```

共享树最终 md5：model_gpu2.cu `ecf916bc77d69ba9bff2469db2c2f9a9`、attn.cu
`c430eba52f417b38299d79bc2cc3b5c9`、attn.cuh `09eeaa580cc15de6b99e924a024700f8`；
deltanet.cu `9098c603`、gemm_q4k.cu `b5a90145`、moe_batch.cu `2f84f2ee`、
Makefile.g6 `d1ca4cb7` **未动**；备份 `*.pre-G75` 就位。

## 5. 没做的（留给下一个）

`orn_attn_split_qgate` 仍是每行一次 launch（10 层 × n × 2 卡）；批量它在 attn.cu 再 +1 个
kernel（grid (n_head, n)）可再省一口气。n=4096 比 n=2048 低 4.7%（MoE 的 padded-prefix
行数随 n 增长），batch MoE 的 mtiles 仍是瓶颈之一。
