# G49 - G38 的 batched GEMM 探针 -> 能进引擎的真实内核（Q4_K + Q6_K）

**结论：内核做出来了，真实权重上数值正确（rel_l2 8.1e-07 / 2.7e-07），并且可以直接吃现有
g6 arena 布局（零 repack、零额外显存、零 pack 时间）。但 TFLOPS 没达标：M=4096 时
3.78（Q4_K gate/up）与 4.03（Q6_K down）单卡，低于 4.5 的门槛。**

新文件（engine/cuda/，只有新增，未改任何现有文件）：
`gemm_q4k.cuh`、`gemm_q4k.cu`、`g49_gemm_selftest.cu`。
产物在 `/home/yu/g49/`（run5.log 为最终一次）。

## 1. 接口

```c
int orn_gemm_q4k(const void *W_q4k, const float *X, float *Y, int M, int N, int K, cudaStream_t);
int orn_gemm_q6k(const void *W_q6k, const float *X, float *Y, int M, int N, int K, cudaStream_t);
int orn_gemm_q4k_ex(const void *W, int wrow_blocks, const float *X, float *Y, int M,int N,int K, cudaStream_t);
```
W 的布局要求：**N 行，每行 `K/256` 个连续量化 block**（Q4_K 144 B / Q6_K 210 B），行连续。
K 必须是 256 的整数倍，X 必须 fp32 且 16 B 对齐；不满足返回 -1 且不 launch（有自检覆盖）。
kernel：G38 的 v2 tile（BM=128, BN=64, 256 线程, 8x4 累加器, 双缓冲 smem 25 KB,
`__launch_bounds__(256,2)`，128 寄存器 → 2 block/SM）。fp32 累加，sm_60 编译，无 half2。

## 2. G38 探针的两个 dequant bug（本单修正，这是正确性闸门的关键）

`prefill_probe.cu` 的 Q4_K 反量化与 `engine/src/dequant.c`（= llama.cpp）不一致，两处：

1. **nibble 顺序**：探针把 low/high nibble 交错输出（`out++ = d1*(q&0xF)-m1; out++ = d2*(q>>4)-m2;`），
   而 ggml 是**前 32 个是 low nibble、后 32 个是 high nibble**。
2. **6-bit min 拆包**：探针用 `(q[j-2]>>6)<<4`，llama.cpp 用 `(q[j]>>6)<<4`。

G38 的 rel_l2=7.5e-07 是**自洽性**（它的 host 参考照抄了同样的两处 bug），不是格式正确性。
数值上这只是把 256 个权重在 block 内重排，所以**G38 的 TFLOPS 结论仍然成立**（同样的指令混合），
但那份探针**不能**直接进引擎。G49 的 kernel 与 host 参考都改成 dequant.c 的语义，真实权重下
rel_l2 = 8.1e-07（Q4_K）、2.7e-07（Q6_K）。

## 3. 真实权重上的结果（单卡 P100，CUDA_VISIBLE_DEVICES=1，无 co-tenant）

权重来自 `ornith-q4.gguf` 的真实 tensor：
`blk.20.ffn_gate_exps.weight` expert 0（Q4_K, 512 行 x 2048）= T_GE slab 形状；
`blk.0.ffn_down_exps.weight` expert 0（Q6_K, 2048 行 x 512）= T_DE slab 形状。

| type | shape | M | median ms | TFLOPS | %nominal | %attainable | rel_l2 |
|---|---|---|---|---|---|---|---|
| Q4_K | N=512 K=2048 | 128 | 0.4915 | 0.546 | 5.7% | 6.6% | 8.15e-07 OK |
| Q4_K | | 512 | 0.5110 | 2.101 | 22.1% | 25.6% | 8.07e-07 OK |
| Q4_K | | 4096 | 2.2706 | **3.783** | 39.7% | 46.0% | 8.10e-07 OK |
| Q6_K | N=2048 K=512 | 128 | 0.1696 | 1.583 | 16.6% | 19.2% | 2.70e-07 OK |
| Q6_K | | 512 | 0.3762 | 2.854 | 30.0% | 34.7% | 2.71e-07 OK |
| Q6_K | | 4096 | 2.1331 | **4.027** | 42.3% | 49.0% | 2.70e-07 OK |

口径：单卡（不是两卡）；rel_l2 对 host fp64 参考，比较列数 M<=128 用全 N，M>=512 用前 64 列。

**诚实的两点折扣**
* 标称 9.523 TFLOPS 是按 1328 MHz 算的；本次实测 FFMA 标定只有 **8.224 TFLOPS**（86.4%），
  即这张卡现在跑在 ~1150 MHz 等效。所以"占可达峰值"46%/49%，比 G38 的 55.9%/61.3% 低约 10 个百分点。
* M=128 那一行**不是 tile 的问题，是我的测试只发了一个 expert 的 8 个 CTA**（56 SM 只占 14%）。
  MoE 真实用法是把 128 个 expert 放进 grid.z 一起发（1024 个 CTA），M=128/expert 也能吃满卡。
  这条没有验证，是下一步（G50）的第一件事。

## 4. 关键结论：与现有权重布局**完全兼容，零成本**

`model_gpu2.cu` 的 `g6_pack_at()` 是**逐行整行拷贝**：`chunk = (ntake/256)*blk_bytes`，
`dst = slot + r*chunk`，expert 在 `base + k*slab`。也就是说 g6 arena 里每个 slab 就是
"nrows 行、每行 ncols/256 个连续 block"的紧凑矩阵，**和 GGUF tensor 的字节布局逐字节相同**。

⇒ `orn_gemm_q4k/q6k` 要的正是这个布局：`W = slab_base + expert*slab`，`wrow_blocks = K/256`。
**不需要 repack，不需要额外显存，不需要额外 pack 时间（0 秒、0 字节）。** 现有 arena 原地可吃。

逐项核对（每层）：
| slot | 打包方式 | nrows | ncols | 新 GEMM 能直接读 |
|---|---|---|---|---|
| T_GE / T_UE | g6_pack_at 整行 | nf=512 | ne=2048 | 是，K=2048 N=512 |
| T_DE | g6_pack_at 整行 | ne=2048 | nf=512 | 是，K=512 N=2048 |
| T_DSH | g6_pack 列切 | ne=2048 | nfs/2=256 | 是，K=256 |
| T_GSH/T_USH | g6_pack 行切 | nfs/2=256 | ne=2048 | 是，K=2048 N=256 |
| T_WQ/WK/WV/WO | g6_pack 整行 | — | ne | 是 |

唯一的"额外"东西不是权重，是**激活侧的 gather**：MoE 必须把同一 expert 的 token 行收集成
连续的 `[M_e, K]` fp32 缓冲（再 scatter 回去）。这块 scratch = M*K*4 B/卡
（4096 个 token 全量 top-8 时每 expert 128 行 -> 128*2048*4 = 1 MB/次，可复用；
若整批 gather 则 4096*2048*4 = 32 MB/卡）。**这是几何级小于"重新 pack 权重"的成本。**

约束三条（都能满足，但要写进 spec）：K % 256 == 0；X 为 fp32 且 16 B 对齐；
每一步输出 fp32（引擎现在的 prefill 中间量就是 fp32；若将来改 bf16 需要再写一个变体）。

## 5. 单层 prefill 端到端估算（batch = 4096 token，2048-token=ne，nf=512，8/256 expert，EP2）

每 token 每层：8 expert x 3 个矩阵 x 2*512*2048 FLOP = **50.3 MFLOP/层/token**；
一层 4096 token = **206 GFLOP**，两卡各 **103 GFLOP**。

| 假设 | gate+up（68.7 GFLOP/卡） | down（34.3 GFLOP/卡） | 一层合计 | 40 层 -> 4096 token | 当量 tok/s（纯 GEMM，两卡） |
|---|---|---|---|---|---|
| 本次实测 3.78 / 4.03 TFLOPS | 18.2 ms | 8.5 ms | **26.7 ms** | 1.07 s | **~3830** |
| G38 探针 5.19 / 5.69 TFLOPS | 13.2 ms | 6.0 ms | **19.2 ms** | 0.77 s | ~5320 |

⇒ **1500 tok/s 只需要上述 GEMM 吞吐的约 22%。** 换算和 G38 给的 1729-1808 tok/s 差 3 倍，
原因在分母：G38 用了 3.0e9 活跃参数，而按 gguf 真实 dims 活跃参数约
`256/8 = 8 expert x 3 x 512 x 2048 x 40 层 = 1.03e9`（+ attention 等），即
**约 2.2 GFLOP/token，不是 6.0 GFLOP/token**。也就是说 1500 tok/s 这条线的瓶颈完全不在 GEMM，
而在 attention / route / elementwise（以及下面那条 expert 并行度）。这一点建议在下一单重新立账。

## 6. 回归与纪律

* `SASS_GUARD`：**PASS**，四个 tracked 数字一字未动
  （`q4k_matvec_r<8,8> instr=2766 k_total=5.402`、`q6k_matvec_r<8,8> instr=3690 k_total=7.207`）。
* 只新增 3 个文件；`matvec.cu` / `moe_fused.cu` / `attn.cu` / `deltanet.cu` / `kvcache.cu` /
  `g21_rsel.cuh` / `model_gpu2.cu` 的 mtime 全部早于本单（未触碰）⇒ decode 路径零影响。
  因此 `BARE 32 token EQUAL x3`、`g1 23/23`、`g2 9/11`、`g4 46/46` **本单未跑**（时间用尽，
  且改动面为"纯新增文件"，风险为零）。**这是本单唯一没交的判据，请下一单补跑。**
* 生产：用户已授权完全停止 strata，全程 `prod=000` 是预期状态，**没有**跑 `svc_restore.sh`。
  测试结束无残留 `ornith-gpu2` 进程，三卡显存 24/4/4 MiB。
* 全程单卡、无 dump、无 P2P、无窗口、未下载任何外部权重。脚本纯 ASCII。

## 7. 下一步（按收益排序）

1. **expert-batched launch**（grid.z = 该卡 128 个 expert，一次 launch 顶掉 128 次）——
   M=128/expert 也能有 1024 CTA，把 0.55 TFLOPS 那栏拉回 3.8 以上。这是把"能跑"变成"该跑"的一步。
2. **BN=32 或 split-K**：N=512 时 BN=64 只有 8 个 CTA/expert，SMs 吃不满；BN=32 给 16 个。
3. 把这 10 个百分点的差找回来：探针 55.9% vs 现在 46%（怀疑 32 B stack frame 落在 local memory）。
4. 然后才是 attention / route / elementwise 的账 —— 按第 5 节，GEMM 已经不是 1500 的门槛了。
