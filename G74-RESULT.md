# G74 — 用正确的判据验收并落地批量 MoE（已落地）

## 0. 一句话
合成 prompt（ids512 等差阶梯）上 top-1 = 93.16% 是「近平分布 × 数值噪声」的产物；
换成 1414-token 自然英文技术文档后：**top-1 1414/1414 = 100%，top-5 99.86%，
mutual-in-top-5 1414/1414，ppl rel 2.0e-4，两条路径各自逐位可重复 ⇒ 判据全过 ⇒ 已落地。**

## 1. 计量器（新增观测钩子，不在默认路径上）
`ORNITH_PF_LOGITS=<file>`：在 `g70_prefill_layer_major` 末尾，对每个 position 的 residual row
调同一个 `g6_head_lm()`，写 argmax / top5 / target logit / logZ。不回流进模型；不设该环境变量时零影响。
自检：dump 的 pos_last argmax == 采样出的 gen_ids[0]（合成 prompt 17/17、自然文本 28/28）。

## 2. 新判据结果（自然文本，1414 token，ASCII 文档拼接，非等差 id）
同一 binary、同一 prompt、`--n-predict 1`，只翻 `ORNITH_PREFILL_BATCH_MOE` 0→1（两边都 layer-major）。

| # | 判据 | 结果 | 门 | 判定 |
|---|---|---|---|---|
| 1 | margin ≥0.10 nats 过滤后 top-1 | 1334/1334 = **100.000%** | ≥99% | ✓ |
| 2 | 全部 position top-1 | 1414/1414 = **100.000%** | ≥95% | ✓ |
| 3 | b1 的 argmax 落在 b0 的 top-5 内 | **1414/1414 = 100%** | 100% | ✓ |
| 4 | ppl 差（pos0..1412 共 1413 个预测位置） | 37.650225 / 37.657802，rel **2.01e-4 (0.020%)** | ≤0.5% | ✓ |
| 5 | 两次独立运行逐位一致 | b0、b1 各两次：logits 汇总逐字节相同 + KV md5 相同 | — | ✓ |

补充：top-5 集合完全相同 1412/1414 = 99.86%，平均元素重合 99.97%；top-1 logit 差中位 3.8e-6、max 8.0e-2；
平均 target logprob −3.63（均匀为 12.42）⇒ 分布是尖的，这里的 top-1 才有意义。
子窗口：前 512 位 ppl rel 3.9e-7、前 1024 位 1.2e-7。

### 对照：合成 prompt（ids512，1000+37k 等差）为什么不算失败
top-1 477/512=93.16%、ppl rel 9.7e-4；但平均 target logprob −11.52（均匀 −12.42，248320 词表）
⇒ 分布近乎平；109/512 个 position 的 top1−top2 margin <0.085 nats（= 观测到的噪声幅度）；
35 个分叉 100% 是 top-5 内部互换；margin ≥0.10 的 359 个 position top-1 = 100%。
逐层：L00–07 ≤8.3e-7 → L08 position 24 单点 1.32e-3 → L09 8.1e-3 → L39 4.84e-2；logits 首个 argmax 分叉 pos 26。

## 3. 落地（两棵共享树，content 完全一致：/home/yu/orith-bench 与 /home/yu/g70tree）
流程：pre md5 硬断言（两树 6 文件全部命中 eeb34c1b/9759b49a/cf135676/c7654215/573e3adf/c2c9342e）
→ `.g74bak` 备份并复核 → 安装 → post md5 硬断言 == 源 → `make -f Makefile.g6 -j8 all` rc=0（两树）
→ `--dry-run` rc=0（DRY_RUN status=PASS，gpu_touched=0）。

| 文件 | 落地后 md5 |
|---|---|
| model_gpu2.cu | `e7b49eff8eb165582cc1917e24d3ef28` |
| Makefile.g6 | `d1ca4cb784e4d106a75b7025282a9713` |
| moe_batch.cu | `2f84f2eefd57653d54db601648fb6d3c` |
| moe_batch.cuh | `1d526b4e406a596e9eb19424e823bbb0` |
| gemm_q4k.cu | `b5a901453c5cb6e6a6f54a9d35aae197` |
| gemm_q4k.cuh | `2e9bac2e30e9dc7aa83a7a02dbf8ecb1` |

冻结文件未动（两树同值）：attn.cu `3c8a06f2…`、deltanet.cu `9098c603…`、kvcache.cu `04151543…`、
matvec.cu `5c2bd792…`、moe_fused.cu `0629ba63…`。

**默认翻转两处（缺一不可）**：`ORNITH_PREFILL_BATCH_MOE` → 1，且 `ORNITH_PREFILL_LAYERMAJOR` → 1
（批量 MoE 只存在于 layer-major 扫层内，只翻前者是空操作）。`=0` 仍是旧路径，逐位未变。

## 4. 落地后复验（在 /home/yu/orith-bench 上跑）
- **=0 红线**：M0B0 与 M1B0 的 n=512 KV **`2f527fe798a92119eadc70dd6b0fd123` / 86,835,200 B / GEN32 EQUAL**（32/32）
- **默认路径 == 被验收的 b1**：自然文本上 `ORNITH_PF_LOGITS` dump **与被验收的 b1 逐字节相同**（KV 亦相同）
- **性能（默认路径，3 次丢首跑，中位）**：n=512 **121.1** / n=2048 **118.0** / n=4096 **116.6** tok/s
  （G73：121.5 / 118.0 / 116.6 —— 一致）
- **BARE 32 ×3**：gen_ids 三次互相 EQUAL，且与落地前 g73 binary **完全相同**；ms_per_token 12.03/11.71/11.97
  （中位 **11.97**，G73 11.74，基线 11.1–11.8；decode 路径未被本次默认翻转触及，差异在噪声内）
- **SASS_GUARD**：`PASS`，q4k 2766/5.402、q6k 3690/7.207 **未动**，其余三条 delta 项 PASS
- **g1 23/23 · g2 9/11（attn_L07/attn_L11 两条已知项，与基线同）· g3 单跑 7/7 · g4 46/46**
  （`ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0`，`dr-xr-xr-x` 只读）

## 5. 产物
源树 `/home/yu/g74tree`（model_gpu2.cu 落地版 = 其 `e7b49eff…`）；日志 `/home/yu/g74/{cmp,gate,nat,def,post}`；
脚本 `/home/yu/g74/{accept.py,accnat.py,post.sh}`。
