# G77 — 批量 GEMM 的 K 顺序 vs 逐 token GEMV：结论是「K 顺序本来就是同一个」

树 `/home/yu/g77tree`（从 `/home/yu/g76tree` 复制，**未改任何一行**）。
共享树 `/home/yu/orith-bench` **未动**。日志 `/home/yu/g77/`。
探针：`/home/yu/g77/g77_kprobe.cu`（新文件，树外，`-arch=sm_60`，fp32）。

## 0. 一句话

**① 做不到，但不是因为「K 顺序不同」——`gemm_q4k.cu` 的 K 累加顺序本来就和 GEMV 一样，都是 k 升序 0..K-1。**
真正拉开的是两件别的事：**dequant 的代数重构**（GEMV 把 min 折进 `−dmin·mn·Σx`，GEMM 逐权重materialize `b=ds·q−mn`）和
**求和树结构**（GEMV 每个 256 块摊到 32 个 lane、再 shfl_down 树合并；GEMM 每个 (row,col) 只有一条 K 长链）。
⇒ 单靠「对齐顺序」到不了 1e-5，**只有逐位相同才行**；逐位相同就必须改成 warp-per-dot 结构。

## 1. 代码事实：K 顺序已经是升序（这条推翻了本单前提）

| 位置 | 循环 | 顺序 |
|---|---|---|
| `gemm_q4k.cu:360` (`orn_gemm_qk`) | `for (k0 = BK; k0 < K; k0 += BK)` | k0 = 0,16,32,… 升序 |
| `gemm_q4k.cu:285` (`orn_micro`) | `for (kk = 0; kk < BK; kk++)` | kk = 0..15 升序 |
| `gemm_q4k.cu:542` (`orn_gemm_qk_rows`) | 同上 | 同 |
| `matvec.cu:250` (`q4k_matvec_r`) | `for (b2 = 0; b2 < NB; b2++)` | 块 b2 升序 |

⇒ 合成顺序两边都是 **k 从 0 到 K−1 严格升序**，一个 (row,col) 的加数序列完全相同。
**没有「顺序」可以对齐**，`ORNITH_GEMM_KORDER` 没有可实现的语义，所以未落开关。

## 2. 探针实测（同一份数据、同一 fp32、device 上）

形状 K=2048 / NB=8 / 16384 行，Q4_K 块用真实量级的 fp16 d/dmin + 随机 6-bit scale + 随机 nibble，
x ~ N(0,1)。三个变体都 **k 升序**：

* **A `gemv_ref`** = `q4k_matvec_r` 的逐字转写（32-lane 分区 + 延迟 min + /16 高位 scale + shfl 树）
* **B `gemm`** = 升序链，权重值用 GEMM 的 `b = d·sc·q − dmin·mn`（`DeqQ4K::load`）
* **C `gemv_seq`** = 升序链，但每个 k 用 GEMV 的那两项（无树、无分区）

| 对比 | 逐位相同 | \|rel\| 中位 | p99 | max | \|ulp\| 中位 | p99 |
|---|---|---|---|---|---|---|
| **B vs A**（GEMM 现状） | **593/16384 = 3.62%** | **7.47e-07** | 2.78e-05 | 4.35e-03 | **9** | 323 |
| C vs A（只去掉树/分区） | 400/16384 = 2.44% | 1.02e-06 | 3.88e-05 | 4.33e-03 | 12 | 448 |

对 fp64 真值的平均 \|rel\|（越低越准，**不是**目标）：
**A 6.43e-07 · B 2.92e-06 · C 3.99e-06** ⇒ **批量 GEMM 比 GEMV 本身还不准 ~4.5×**。

（K=512/NB=2 复测同趋势：B vs A 6.43% 逐位相同、中位 4 ulp。）

## 3. 为什么「对齐顺序」到不了 1e-5

G76 实测：4K 档 logit 差中位 2.1e-3，而上面单个 GEMM 只有 ~9 ulp ≈ 7.5e-7
⇒ 端到端放大 ≈ **2.8e3×**（与 G72 那条 4.8e4 同量级）。
要到 logit 1e-5 需要单次 ≤ 1e-5/2.8e3 ≈ **3.6e-9 ≈ 0.03 ulp**。
**fp32 里唯一能做到的就是逐位相同。** 而 B vs A 只有 3.6% 逐位相同——差得不是顺序。

## 4. 逐位相同要付什么

必须复刻 GEMV 的 **lane 分区 + shfl 归约树**，即「一个 warp（32 lane）产一个 (row,col) 点积」。
算术强度从现在的 `2·BM/0.5625 ≈ 455 flops/B`（BM=128）掉到 `3.55·T flops/B`（T = 每个 warp 同时算的 token 数）。

* T=8（每 warp 吃 8 个 token × R 个权重行）：28 flops/B，仍高于两卡 P100 的算力/带宽拐点
  （≈10.6 TFLOPS / 1.4 TB/s ≈ 7.6 flops/B）⇒ **仍算力受限，方案可行**。
* 但 GEMV 算术本身比纯 FMA 链多约 **1.5×** 指令（`aq0/aq1` + 两次 min 修正）
  ⇒ 预计比现状 GEMM 慢 **1.5–2×**（对 n=4096 的 163.58 tok/s ≈ 落 85–110 tok/s）。
* 另有 32 路 shfl 归约（每 (row,token) 5 次）和 x 的 smem 暂存开销。

## 5. 建议方向（比 warp-dot 便宜得多的一条）

批注：**GEMM 比 GEMV 不准 4.5×** 是独立缺陷，且**修它几乎不花钱**。
G76 的失败形态是**尾部位置 ppl 单调恶化**（16–20K +1.62%、20–24K +1.94%），
这正是长 K 累加链误差累积的典型形态（现在 K=2048 只有一条 2048 长的 FMA 链）。

⇒ 建议下一单先试 **两级累加**：每个 256 块用一个独立累加器，块末再并入总累加（对齐 GEMV 的块结构）。
逐位仍不会等于 GEMV，但精度会从 2.9e-6 往 6e-7 走；若尾部 ppl 漂移随之消失，就**不需要放弃批量投影**，
也不必付 warp-dot 的 1.5–2× 代价。**在决定放弃之前值得先花一单验这个。**

## 6. 本单做了什么 / 没做什么

* ✅ 用代码事实推翻前提（K 顺序本来就同序）+ device 探针定量归因（dequant 重构 + 归约树，非 K 顺序）
* ❌ `ORNITH_GEMM_KORDER`：**未落**。没有可对齐的「顺序」，落了就是空开关，不做假交付。
* ❌ ② 滚动缓冲：未做（时间不够，且 ① 未过 ⇒ 不该继续投 32K）
* ❌ 未跑任何门禁 / BARE / SASS / g1–g4 / ppl 三档 / prefill 计时：**树没改，无可门禁之物**
* ✅ 红线核对：共享树 `model_gpu2.cu ecf916bc` / `main_gpu2.cu ce682159`，
  以及 `attn.cu c430eba5`、`attn.cuh 09eeaa58`、`deltanet.cu 9098c603`、`rope.cu 68977773`、
  `gemm_q4k.cu b5a90145`、`gemm_q4k.cuh 2e9bac2e`、`moe_batch.cu 2f84f2ee`、`moe_batch.cuh 1d526b4e`、
  `Makefile.g6 d1ca4cb7`、`matvec.cu 5c2bd792`、`kvcache.cu 04151543`、`moe_fused.cu 0629ba63`、
  `g21_rsel.cuh 965996a8` —— 全部与 G75 基线**逐位一致**（g77tree 内这些 TU 也与共享树一致）。
* ✅ 未导出 `ORNITH_DUMP_DIR`；未下载任何权重；未动 `attn.cu`/`deltanet.cu` 核心算术 / `kvcache.cu` / `moe_fused.cu` / `g21_rsel.cuh` / packer。
