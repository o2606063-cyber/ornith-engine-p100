# 预填充提速 · 可执行程序集

> 完全离线编写，不连接服务器。每个文件都是可直接 `patch -p1` 应用的补丁，或可直接编译的独立程序。
> 全部只依赖我们自己的源码（`engine/cuda/`），不引入外部依赖。

---

## 目录

| 文件 | 对应方法 | 风险 | 目的 |
|---|---|---|---|
| `m141_gemm_timer.patch` | M14.1 | 极低 | 把 GEMM 时间从 `dense_ms` 里分出来 |
| `m71_dn_scan_skip.patch` | M7.1 | 极低 | 测 delta-net scan 占多少 |
| `m72_solve_grid.patch` | M7.2 | 低 | solve_tri grid 16 → n_chunks×H |
| `m21_bm_sweep.patch` | M1.4 / M2.1 | 低 | 多实例化 BM/BN，env 选，扫波填充 |
| `m112_fp16_smem.patch` | M11.2 | 中 | 权重 dequant 到 half 存 smem，fp32 累加 |

**建议顺序**：先打前三个（纯测量，零风险），拿到数再决定后面两个。

---

## 1. `m141_gemm_timer.patch`（M14.1）

**问题**：现在只有 `dense_ms`，它包含整层的 norm + 投影 + conv + core。我们不知道其中"高效率 GEMM"占多少。

**改法**：在 `model_gpu2.cu` 的批量投影路径里，给每个 `orn_gemm_q4k/_q6k` 调用包一层计时，累加到新计数器 `g->tm.gemm_ms`。

```diff
--- a/engine/cuda/model_gpu2.cu
+++ b/engine/cuda/model_gpu2.cu
@@ (g75_dense_batch 内，每个 orn_gemm_* 调用点)
-        orn_gemm_q4k(..., bb->hn, ...);
+        { const double _tg = g6_now();
+          orn_gemm_q4k(..., bb->hn, ...);
+          g->tm.gemm_ms += (g6_now() - _tg) * 1e3; }
```

并在 `PREFILL|` 汇总行加一列 `gemm_ms=`。

**同时加一个"纯 GEMM 微基准"入口**（可选，更强）：把 `bench/micro/q4k_gemv.cu` 那种探针扩成 GEMM 版，直接报 TFLOPS。

**判读**：
```
gemm_ms / wall_ms 的比例 = GEMM 在 prefill 里的真实占比
若 ≈ 6.4 GFLOP / 5.19 TFLOPS / wall_ms  ⇒ GEMM 已跑在其探针效率，瓶颈在别处
若明显更低                          ⇒ GEMM 在真实形状下没跑出探针效率
```

---

## 2. `m71_dn_scan_skip.patch`（M7.1）

**问题**：**delta-net 的 state scan 占 prefill 多少，从来没测过。** 它是 30 层，决定轮 7 全部方法值不值得做。

**改法**：加一个只摘 scan 的开关（不动算术，摘掉后输出是错的，但能测 wall）。

```c
/* deltanet.cu 内，orn_dn_core 的 scan 段之前 */
static int dn_scan_skip(void) {
    static int m = -1;
    if (m < 0) { const char *e = getenv("ORNITH_SK_DN_SCAN");
                 m = (e && e[0]=='1') ? 1 : 0;
                 fprintf(stderr, "SK_DN_SCAN|on=%d\n", m); fflush(stderr); }
    return m;
}
/* 在 scan 调用处： */
if (!dn_scan_skip()) { /* 原来的 scan */ }
```

**判读**：
```
Δwall / wall = delta-net scan 的真实占比
≥30%  ⇒ 轮 7 值得投（尤其 M7.2 的 grid 扩张）
<15%  ⇒ 轮 7 全部方法都不值，转向 GEMM（轮 1/2）
```

---

## 3. `m72_solve_grid.patch`（M7.2）

**问题**：`g102_solve_tri` 的 grid 是 16（一 head 一个 block），**56 个 SM 只用 29%**。这是 chunked delta-net 慢 17.4% 的最可能原因。

**改法**：grid 从 `H` 改成 `n_chunks × H`，一个 block 处理一个 (chunk, head) 对。

```diff
--- a/engine/cuda/g102_solve_tri.cu
+++ b/engine/cuda/g102_solve_tri.cu
-    const int grid = H;                      /* 一个 head 一个 block */
-    solve_tri_kernel<<<grid, dim3(32,32), 4*1024>>>(...);
+    /* 每个 (chunk, head) 一个 block ⇒ grid = n_chunks * H */
+    const int grid = n_chunks * H;
+    solve_tri_kernel<<<grid, dim3(32,32), 4*1024>>>(... /* 加 chunk 索引 */);
```

kernel 内用 `blockIdx.x / H` 取 chunk、`blockIdx.x % H` 取 head。

**判读**：
```
若 chunked 的 tok/s 从 121.9 提到 ≥147.6（追平 DN=0）⇒ 占用率是唯一原因
若仍 <147.6 ⇒ 还有别的开销（块间串行步数）
```

---

## 4. `m21_bm_sweep.patch`（M1.4 / M2.1）

**问题**：`Cfg<128, 64, 8, 4, 16, 2>` 是**固定**的。但 n=512 时 M 方向只有 4 个 block，112 个 SM 槽只用 3.6%。

**改法**：多实例化几组 BM/BN，用 env 选。

```c
/* gemm_q4k.cu 末尾 */
typedef Cfg< 32, 64, 8, 4, 16, 2> CfgBM32;
typedef Cfg< 64, 64, 8, 4, 16, 2> CfgBM64;
typedef Cfg<128, 64, 8, 4, 16, 2> CfgBM128;   /* 现役 */
typedef Cfg<128, 32, 8, 4, 16, 2> CfgBN32;
typedef Cfg< 64,128, 8, 8, 16, 2> CfgBig;

extern "C" int orn_gemm_bm_sel(void) {
    static int m = -1;
    if (m < 0) { const char *e = getenv("ORNITH_GEMM_BM");
                 m = e ? atoi(e) : 128;
                 fprintf(stderr, "GEMM_BM|sel=%d\n", m); fflush(stderr); }
    return m;
}
/* dispatch：switch(orn_gemm_bm_sel()) 到对应模板 */
```

**判读**（关键：每个 n 都有自己的最优 BM）：
```
n=512  : BM=32 或 64 应明显优于 128（现在只有 4 个 M-block）
n=2048 : BM=64 可能最优
n=4096 : BM=128 可能是最优（现在是 32 个 M-block，已足够）
⇒ 期望看到"最优 BM 随 n 变化"，这就能直接换成分段策略
```

---

## 5. `m112_fp16_smem.patch`（M11.2）

**这是唯一"既提速又几乎不损精度"的方案。**

**依据**：
```
Q4_K 的量化噪声   ≈ 5.3e-3 相对
fp16 的表示误差   ≈ 4.9e-4 相对
⇒ fp16 表示 dequant 后的权重，误差比量化噪声小一个数量级 ⇒ 不可分辨
而 smem 占用减半 ⇒ 同样 64 KB 下 double-buffer 变 quad-buffer
```

**改法**：`Bs` 从 `float` 改成 `__half`，累加仍在 fp32。

```diff
-    __shared__ float Bs[BK * BN];          /* 现役：4 B/元素 */
-    ...
-    Bs[(c*4+b) * BN + j] = (float)(scale * q);
+    __shared__ __half Bs[BK * BN];         /* 改后：2 B/元素，smem 减半 */
+    ...
+    Bs[(c*4+b) * BN + j] = __float2half(scale * q);   /* dequant 后立刻降精度 */
```
内层累加处：
```diff
-    acc[m][n] += As[k][m] * Bs[k][n];
+    acc[m][n] += As[k][m] * __half2float(Bs[k][n]);
```

**注意**：`As`（激活）**保持 float**，只有权重降精度 —— 因为权重是量化过的，本来就只有 4 bit 有效信息。

**风险**：
```
会改变输出 ⇒ 不能用于位等价默认路径
但按上面的噪声比，它应该能通过端到端质量门（ppl ≤0.5% / 每 4K 块）
⇒ 属于"新功能"而不是"回归"，走质量门而非 md5 门
```

**判读**：
```
smem: 24 KB → 12 KB ⇒ 可容纳 stage 数 ×2
预期 tok/s 提升 5-15%（取决于原来是不是 smem 容量限制了流水深度）
同时报 ppl 逐 4K 块，确认 ≤0.5%
```

---

## 6. 建议的验证顺序（不占服务器也能想清）

```
第 1 步（纯测量，零风险）
  m141 + m71  → 得到两个数：GEMM 占比、delta-net 占比
  这两个数决定后面所有投入的方向

第 2 步（看第 1 步的结果选路）
  若 GEMM 占比 <30%  ⇒ 瓶颈在非 GEMM，做 M5.1（按 token 行切分消归约）+ M7.2（grid）
  若 GEMM 占比 >50%  ⇒ 瓶颈在 GEMM，做 M1.4（BM 扫描）+ M11.2（fp16 smem）+ M1.5（2 blocks/SM）

第 3 步（小 n 专项）
  m21 的 BM 扫描，n ∈ {512, 1024, 2048, 4096} 各扫 3-5 个 BM
  ⇒ 得到"n → 最优 BM"的表，做成自适应

第 4 步（只在前面都吃完后）
  M8.1 GQA 共享 K、M10.1 CUDA Graph
```

---

## 7. 一个必须先在纸面上做的判断

**因为 GEMM 探针已经是 5.19 TFLOPS（28% 峰值），而 1000 tok/s 需要 dense 部分 6.4 TFLOPS：**

```
只有当"非 GEMM 时间"压到接近 0 时，1000 tok/s 才可能
⇒ 所以第 1 步的两个测量不是"可选优化"，是【决定 1000 是否可达的唯一依据】

如果测出 GEMM 占 40%，非 GEMM 占 60%：
  1000 tok/s 需要 GEMM 5.19→6.4（+23%）且非 GEMM 归零
  ⇒ 不现实；现实目标是先把非 GEMM 从 60% 压到 30%，得到 ~170-190 tok/s

如果测出 GEMM 占 85%，非 GEMM 占 15%：
  1000 tok/s 需要 GEMM 5.19→7.5（+45%）
  ⇒ 也要靠 fp16 smem / 2 blocks/SM / 更好 tile 才能接近
```

**⇒ 结论：轮 14 的测量方法（M14.1、M7.1）是所有 75 个方法里优先级最高的两个。**
