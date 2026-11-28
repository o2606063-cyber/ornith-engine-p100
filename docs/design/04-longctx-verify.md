# 04 · 长上下文（int8 KV + attention）与正确性验证方案

> 工单 **W3 前置设计**（只做分析与设计，不写 `engine/`、不跑基准、不碰 GPU、不碰 8080）
> 输入：`docs/design/arch-inventory.txt`（权威）· `CHARTER.md` §4/§6/§9 · `bench/gates.yaml` `w2_parity`/`w3_ppl` · `SUPERAGENT-OPS.md` §3/§6 · `STATE.md` §2/§6
> 标注约定：**【已证实】**=有输入文件或实测来源；**【推算】**=由已证实数据按第一原理算出，可复核；**【假设】**=未验证，必须实测才能当结论用。

---

## 0. 结论速览（先看这一节）

| # | 结论 | 性质 |
|---|---|---|
| 1 | int8 KV 采用 **ggml `q8_0` 兼容布局**（32 元素一块 + fp16 `d`），实测字节 **10,560 B/token**（不是整数 10 KB）。选它是因为 `q8_0` 是 llama.cpp 现成的、有社区 ppl 数据的档位，于是 `ppl_base` 可以直接用 `-ctk q8_0 -ctv q8_0` 对拍，**把"量化代价"和"实现保真"两件事拆开** | 设计决定 |
| 2 | **0.02% 的 ppl 门不是"能不能算准"的问题，是"比谁"的问题。** 若 `ppl_base` = 同配置 q8_0 KV 的参考实现 → 可判、预期能过（误差 O(1e-5)~O(1e-4)）；若 `ppl_base` = fp16 KV → 门在量化噪声底附近，**预期 0.01%~0.05%，属 50/50**（第 5 节给出证据与替代门） | **需 Router 裁决** |
| 3 | attention 内核：decode 必须做 **split-KV + GQA 打包（8 q-head/1 kv-head）**，否则每层只有 2 个可并行工作单元、56 SM 用不上 4%；**累加一律 fp32**，W3 阶段不许为省时间降到 half2 累加 | 设计决定 |
| 4 | CHARTER 风险 #7 的 **62 MB 数字核对通过**：30 层 × 32 v-head × 128 × 128 × 4 B = 60 MiB = **62.9 MB**，即"单方向"。读+写合计 125.8 MB/token。但**风险 #7 的结论错了**：这只占每 token 字节的 3.2%~6.4%、目标带宽的 1.5%~1.9%，**不是瓶颈，不值得为它冒精度风险** | **纠正既有判断** |
| 5 | CHARTER 风险 #8 的"256K prefill 2~2.5 min"偏乐观：按 W0 实测 489 tok/s 反推为 **~9 min**（2~2.5 min 是用被存疑的 1125 tok/s 算的） | **纠正**，影响排窗 |
| 6 | `matched==total` 这条硬门在 fp16 路径下**可达，但要靠"选题"而非"调阈值"**：先量参考实现的 argmax margin 直方图，选一条 512 步内 min margin 最大的 prompt。门不动，动测试向量 | W2 落地关键 |

---

## 1. int8 KV 方案与误差估算

### 1.1 尺寸复核（先把数对齐）

**【已证实】**（arch-inventory + STATE #15）：KV 只在 10 层（3,7,11,15,19,23,27,31,35,39）存在；`head_count_kv=2`，`head_dim=256`。blk.40 是 MTP/nextn 头，**decode 不走**，其 `attn_k/v` 不计入主 passthrough。

- 每 token 每层：`K + V = 2 head × 256 dim × 2 侧 = 1024` 元素 → fp16 **2,048 B**
- 每 token 全层：`10 × 2,048 = 20,480 B = 20 KiB` **【已证实】** ✓ 与任务书一致
- int8 裸算：`10,240 B = 10 KiB` ✓ 与任务书一致

**【推算】但 10 KiB 是取整后的数，别拿它当门。** 逐档精确值（1 GiB = 1.0737 GB）：

| 配置 | B/token | 16K | 128K | 256K |
|---|---:|---:|---:|---:|
| fp16 KV | 20,480 | 335.5 MB | 2.684 GB | 5.369 GB |
| int8 裸（无 scale） | 10,240 | 167.8 MB | 1.342 GB | 2.684 GB |
| **q8_0 兼容（推荐）** | **10,560** | **173.0 MB** | **1.384 GB** | **2.768 GB** |
| K fp16 + V int8（退路） | 15,360 | 251.7 MB | 2.013 GB | 4.027 GB |

> 对 STATE/W0-findings 的两处小订正：`int8 KV@128K = 1.310 GB` 用的是 10,000 B/token；精确值 1.342 GB（裸）或 1.384 GB（q8_0）。**差 2.4%~5.6%，不影响任何结论，但引用数字时要标口径。** `16K = 0.164 GB` 同理（精确 167.8 MB = 0.168 GB）。

### 1.2 布局与 scale 放哪

**决定：【推算】采用 ggml `q8_0` 兼容布局** —— 每 32 个元素一个 block，block = `{ggml_half d; int8 qs[32];}` = 34 B，`x = d · q`。

理由（三条，都很硬）：
1. **可对拍**：llama.cpp 能直接跑 `-ctk q8_0 -ctv q8_0`，于是 W3 的 `ppl_base` 可以是**同量化、不同实现**的参考 —— 这是唯一能让 0.02% 门有意义的方式（见 §5）。
2. **误差已知**：q8_0 KV 在社区有大量 ppl 数据，不需要我们从零建立信任。
3. **对齐友好**：34 B 不利，故实际按 `block 32 元素 × 8 = 256 元素`（正好一个 head_dim）打包成 **8 blocks = 272 B** 一个 head 向量；`d` 集中放成 8 个 fp16（16 B，连续，可一次 `LDG.128` 带走），`qs` 连续 256 B。**K 与 V 分开各自一块**，每 (layer, kv_head, token, K/V) 一条 272 B 记录。

**scale 存放：单独数组，不就地。** 每层每 token：K 8×fp16 + V 8×fp16 = 32 B（占 1,056 B 的 3.0%）。理由：就地混合会让 256 B 的 int8 段无法用 `LDG.128` 无对齐浪费地读（34 B 不是 16 的倍数），实测代价远大于 32 B 的额外读取。

- 每 token 合计：`10 × (256+16) × 2 = 10,560 B` ✓ 与上表一致
- scale 数组总量：128K 时 `131072 × 10 × 32 B = 42 MB`，可整体常驻 L2 之外的独立 buffer，不参与 tile 内寻址

### 1.3 反量化在 softmax 前还是后

**决定：K/V 元素都在 softmax 之前反量化到 fp16，但把 scale 抬出元素级循环。**

- **K 侧**：`score = Σ_d q_d · (d_{b(d)} · k̂_d) = Σ_b d_b (Σ_{d∈b} q_d k̂_d)`。把 `d_b` 预先乘进 q 的第 b 块即可 —— **q 只乘一次（每 q-head 每 block 一次，共 8 次 half2 乘），之后 K 反量化退化为纯 `int8→fp16` 转换（无乘法）**。
- **V 侧**：`out[g] += Σ_t p_t · d_{t,b(g)} · v̂_t[g]`。把 `d_{t,b}` 乘进 `p_t`（每 KV token 每 block 一次，8 次乘），然后 P@V 是纯 FMA。

**【推算】为什么不做"整数点积后在 softmax 后缩放"**：sm_60 无 `__dp4a`（STATE #5 已证实），int8 模拟点积只有 3.95 TOP/s（`half2` 的 1/4）。用整数点积省下的乘法远不够补损失的吞吐，而且要把 q 也量化（多一层误差）。**int8 KV 在这里是"省字节"的手段，不是"省算力"的手段** —— 点积仍然在 fp16 里做。

**【推算】反量化开销**（128K、每 token 要把整个 KV 过一遍）：`1,342 MB / 1 B = 1.34e9` 次 `int8→fp16`。用 `PRMT` 把 4 个 int8 展成 2 组 16-bit（0.5 instr/元素）+ `cvt.rn.f16.s16`（1 instr/元素），合计 ~1.5 instr/元素 → 2.0e9 instr；P100 int/ALU 约 64/clk/SM × 56 SM × 1.328 GHz = 4.76e12/s → **0.42 ms/token**。对照 128K@90 tok/s 的 11.1 ms 预算 = **3.8%**。**可接受，但必须实测**（若超过 8%，改用 `__byte_perm` 一次展 4 个 + `HADD2` 后处理）。

### 1.4 误差估算（int8 KV，q8_0 布局）

**【推算】** 设某 head 的 K/V 元素近似零均值、同分布、per-dim RMS = σ，per-32-block absmax 量化：

- `E[max|·| over 32]` ≈ 2.5σ（高斯），步长 `Δ = 2·2.5σ/127`（对称 8-bit 用 -127..127）= 0.0394σ
- 均匀量化误差 RMS = `Δ/√12` = **0.0114σ → 1.14% 每元素**
- **logit 误差**：`δ = q·e`，`RMS(δ) = σ_e·|q|`；而 `RMS(logit) = σ_k·|q|` → **logit 相对误差 ≈ σ_e/σ_k = 1.14% ⇒ 0.0114 nats×σ_L**
- 若 logit 标准差 `σ_L ≈ 4~6`（有 per-head qk-norm，量级可控）：**绝对误差 0.046~0.068 nats**，softmax 权重相对扰动 4.6%~6.8%
- **但这是一阶零均值扰动**，进入输出时被 `√(Σp²)` 稀释：`N_eff = 1/Σp_t²`。128K 长上下文下注意力较平坦，估 `N_eff ≈ 50~200` → 输出噪声 **0.3%~1.0%**
- ppl 对输出噪声是**二阶**响应：`ΔL ≈ ε²/2` → **0.5e-5 ~ 5e-5 nats = 0.0005%~0.005%**
- 另有一项**系统性偏差**（不可忽略）：softmax 的凸性使 `E[exp(x+δ)] = exp(x)(1+δ²/2)` → 注意力权重的正偏差 ≈ `δ²/2` = 6.5e-5~2.3e-3；换算到 ppl 与 O(1e-4~1e-3) 同量级，即 **0.01%~0.1%**

**【假设】经验锚点**：社区 q8_0 KV 的 ppl 代价在 +0.01%~+0.05% 区间（llama.cpp 多组报告）。**与本推算一致。**
→ 结论：**int8 KV 自身的质量代价是 0.01%~0.1% 量级，与 0.02% 这条门是同一量级。**
这直接决定了 §5 的门槛可达性判断：**拿 "int8 vs fp16" 去做 0.02% 的门，是拿量化噪声去卡量化噪声，不可判定。**

### 1.5 守门方案（如果必须守住 0.02%）

按代价从小到大，三道闸：

1. **默认双 int8（10,560 B/token）**，ppl 门对 `ppl_base = 参考实现 q8_0` → 纯实现保真，**能守**
2. 若 1 不过：**K fp16 + V int8（15,360 B/token，多 45%）**。KIVI 的结论是 K 进 softmax 更敏感，V 走加权和更抗噪。K 回 fp16 砍掉 logit 误差这一整项（1.14% → 0），代价是 KV 字节 +45%，128K 总字节 1.976+2.013 = 3.99 GB → 90 tok/s 需 359 GB/s（**超过 300 的门，等于放弃 128K 目标**）→ 所以这只在"必须保住 ppl、放弃一点速度"时选
3. 若 2 也不过：门必须重定义为 0.1%（见 §7 裁决项）

**明确说法：在 int8 KV 上做到"ppl 相对 fp16 偏差 <0.02%"，我不能承诺。** 需要的是实测第 1/2 档的 Δ，再回填门槛。

---

## 2. attention 内核设计（sm_60，无 tensor core / 无 FA2 假设）

### 2.1 可用与不可用的硬件事实

**【已证实】**（STATE #5/#12，CHARTER §3.2）：GP100 = 56 SM、fp32 FMA 64/clk/SM、fp16x2 FMA 等效 128 MAC/clk/SM、**无 `__dp4a`**、无 `mma`/tensor core、L2 = 4 MB、HBM2 单卡 732 GB/s；sm_60 **无 `cp.async`、无 `ldmatrix`、无 `LDGSTS`**（这三样是 FA2/FA3 的骨）。`__shared__` 每 SM 48 KB（默认上限），opt-in 到 64 KB 会掉到 1 block/SM。

**【推算】** 峰值：fp32 4.76 TFLOPS/卡；fp16 9.5 TFLOPS/卡（两卡 19，与 CHARTER 18.7 吻合 ✓）。

### 2.2 负载画像（先决定该优化什么）

**【推算】** 每 token 的 attention 工作量（10 层 × 16 q-head × 256 dim，K 与 V 各一次点积）：

| 上下文 | Q@K^T + P@V | 耗时@19 TFLOPS(fp16) | KV 字节(int8) | 耗时@732 GB/s | 预算（目标 tok/s） | attention 占比 |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 2.68 GFLOP | 0.14 ms | 0.173 GB | 0.24 ms | 9.1 ms (110) | **4%** |
| 128K | 21.5 GFLOP | 1.13 ms | 1.384 GB | 1.89 ms | 11.1 ms (90) | **~21%** |
| 256K | 43.0 GFLOP | 2.26 ms | 2.768 GB | 3.78 ms | —— | —— |

→ **16K 时 attention 可以写得粗糙；128K 时它是 20% 的预算，且是带宽受限（1.89 > 1.13）。int8 KV 省下的 0.96 ms 是这个设计唯一的经济意义。**
→ 同时反推：128K 每 token 总字节 1.976+1.384 = **3.360 GB**，90 tok/s 需 **302 GB/s** —— 与 W1 的 300 GB/s 门是同一件事（与 STATE §6.1 的"235 GB/s @16K"口径不同，因为这里含 KV）。**这是个跨工单的一致性检查，请 Router 记一笔。**

### 2.3 tile 与占用（两种形态分别定）

**共同约束**：smem ≤ 24 KB/block 才能拿 2 block/SM（48 KB 默认上限，不用 opt-in）；寄存器 ≤ 128/thread 才能 2 block/SM @ 256 thread（2×256×128 = 65,536 = 满寄存器堆）。

**(a) decode（q_len = 1）—— 必须 split-KV**

- **天然并行度只有 20**：10 层串行 × 2 kv-head。56 SM 用 3.5%，这块必须先解决。
- **GQA 打包**：1 kv-head 服务 8 个 q-head（16/2），K/V tile 一次加载、复用 8 次 → KV 字节**只按 cache 大小读一遍**，不重复。
- **split-KV（flash-decoding 式）**：把 T 切成 S 段，每段独立算 `(m_i, l_i, acc_i[8×256] fp32)`，第二个 kernel 做 log-sum-exp 合并。选 **S = 64**（128K 时每段 2048 token）→ 每层 128 个 block，56 SM 满 2 轮。合并开销：`10 层 × 2 kv-head × 64 段 × 8 head × 256 × 4 B = 5.2 MB/token`，可忽略。
- **tile**：`BN = 32`（KV token 数），`threads = 256`，smem = K 8 KB + V 8 KB + scale 0.5 KB ≈ **16.5 KB → 2 block/SM**；寄存器：S 8×32 fp32 = 256（1 reg/thr）、acc 8×256 fp32 = 2048（8 reg/thr）、q 8×256 fp16（4 reg/thr）→ **~40 reg/thread，占用由 smem 决定，不是寄存器**。
- **sm_60 流水线**：无 `cp.async`，标准写法是 `LDG.128 → 计算当前 smem tile → STS 到另一 buffer` 的手工双缓冲（把"下一 tile 的 LDG"发在"当前 tile 的 FMA"之前，靠 2 block/SM 掩盖延迟）。**这不是可选项，是两个 block/SM 的实际用途。**

**(b) prefill（q_len 大）—— BM×BN 双向 tile**

- 每 block = (layer, kv_head, q-tile)，`BM = 64`，`BN = 32`。
- Q 常驻寄存器：64×256 fp16 = 32 KB/block = 32 reg/thread；`acc` 64×256 fp32 = 64 reg/thread；S 64×32 fp32 = 8 reg/thread → **~110 reg/thread ≤ 128 ✓ → 2 block/SM**
- smem = K 8 KB + V 8 KB + 0.5 KB scale = 16.5 KB ✓
- **不做 split-KV**（q 已经够多），但要做 **causal mask 的跳过**：q-tile 起点确定后，kv-tile 只跑到 `q_end`，省一半算力（16K prefill 里 attention 占 17%，实测 CHARTER 127.4 TFLOP 中 22 TFLOP 是 attention）。
- 一个隐患：`BM=64, BN=32, head_dim=256` 时每 block 的 K/V 加载量 = 64×256 B，而计算量 = 64×32×256×2 MAC → **算术强度 = 64 MAC/byte**，远高于 ridge（26）→ prefill 是算力界，tile 不用再调大。

### 2.4 fp16 还是 fp32 累加

**决定：W3 阶段一律 fp32 累加，精度上一步都不许省。**

**【推算】** 为什么不能图 half2 的 2×：

| 累加方式 | 相对误差（随机相消） | 21.5 GFLOP/token@128K 耗时（两卡） |
|---|---|---:|
| 全 fp32（fp16 乘、fp32 加） | ~2^-24·√n ≈ 1e-7 | **1.13 ms** |
| half2 顺序累加 fp16 | √n·2^-11 = 45·4.9e-4 = **2.2%** | 0.56 ms |
| 32 元素分块 half2 + fp32 提升 | √32·2^-11 = **0.28%** | ~0.62 ms |

- 全 fp32 只比 half2 多 **0.57 ms/token**（128K），占 11.1 ms 预算的 **5%**。
- 而 half2 顺序累加给出 2.2% 的 logit 误差 —— 比 int8 KV 的 1.14% 还差一倍，**直接吃掉 0.02% 门的所有余量**。
- **结论：为了 5% 的速度去冒整条门的风险是坏交易。** 分块 fp16（0.28%）留给 W4，且必须过 §5 的 ablation 才能启用。

### 2.5 NaN 风险规避（引用 CHARTER 风险 #5）

风险 #5：CUDA 12.8 上 fp16 GEMM 的 attention 在 KV ≥ 4096 产 NaN，并**残留缓存至重启**。本机 CUDA 12.9，**未验证【假设】**。六条硬规矩：

1. **不用 cuBLAS 做 attention**。风险 #5 的触发体是 fp16 GEMM 路径（`GGML_CUDA_FA_GEMM_PREC`），我们写自己的 tiled kernel，从架构上绕开。**注意：CHARTER 给的缓解办法 `GGML_CUDA_FA_GEMM_PREC=32` 对我们不适用 —— 那是 ggml 的开关。必须自己另建防线。**
2. **online softmax 必做 running max 减除**：`m_new = max(m_old, rowmax(S))`，`exp2(S·scale − m_new)`。scale 里预先折 `log2(e)`，用 `exp2f` 不用 `expf`（少一次乘、动态范围小一半）。
3. **fp32 累加**（§2.4）—— NaN 的常见来源是 fp16 溢出，fp32 累加器把上界抬到 3.4e38。
4. **mask 用"在减 max 之后加 −inf"**，不要用 0 填充。0 填充会在 `Σ exp` 里引入假权重；−inf 在减 max 后是 `-inf`，`exp2` 得 0，正确且不产 NaN（`m` 本身取 max 时不会取到 mask 位置）。
5. **主动哨兵，不靠"看起来没坏"**：
   - 编译期 `-DATTN_FINITE_CHECK`：每层 attention 出口做一次 `isfinite` 归约（对 128K 每 token 多 2,560 次检查，可忽略），命中就置 flag 返回错误码，**不静默继续**（静默继续正是"残留缓存放毒到下一步"的成因）。
   - 进程级：一次生成结束后校验 `logits` 全有限；若发现 NaN，**该进程立即销毁重拉，不在旧进程里继续测**（CHARTER 明确说残留到重启）。
6. 风险 #5 的边界必须**先量出来**：W3 的第一个动作就是跑位点探针 4K / 4.1K / 6K / 8K / 16K / 32K / 64K / 128K 各 1 次 8-token 生成，判"首次 NaN 出现在多长"。这是 W3 的 **前置门**，不是可选诊断。若探针在 12.9 上只在 fp16 累加路径命中 → 我们的 fp32 路径本不该命中；若 fp32 也命中，**停止 W3 升级为 blocker**（说明是驱动/编译期问题，不是数学问题）。

### 2.6 两卡切分下 attention 的接口

**【已证实】** W0 裁决锁 `-sm tensor`（STATE §6）。对 attention 意味着：
- 16 个 q-head 按 8/8 分到两卡，2 个 kv-head 按 1/1 分到两卡 → **每卡的 K/V cache 就是自己那 1 个 head 的**（int8 @128K = 692 MB/卡），不需要跨卡同步 KV。
- `attn_output[4096→2048]` 是列切：每卡产出 2048 维的**部分和** → 每层 1 次 allreduce（2048 fp32 = 8 KB）。10 层 = 80 KB/token，Gen3×4 约 4 GB/s 有效 → **20 µs/token = 0.18%**，不构成问题。
- **要求**：`attn_output` 的 allreduce 用 fp32、固定树形（一次点对点或固定 ring），不要用自适应算法 —— 换算法换加法顺序，会破坏 §4 的对拍可重复性。

---

## 3. delta-net 状态精度与 "62 MB" 数字核对

### 3.1 62 MB 是怎么来的（核对结论：数字对，"读写"口径和影响都是错的）

**【推算】** 由 arch-inventory 的四个量唯一确定：
- `ssm.inner_size = 4096`、`ssm.state_size = 128`、`ssm.conv_kernel = 4`、`ssm.group_count = 16`
- 唯一自洽解：**num_k_heads = 16**（= group_count ✓），**k_head_dim = 128**（= state_size ✓），**num_v_heads = 32**，**v_head_dim = 128**。
  - 交叉验证 1：`inner_size = 32 × 128 = 4096` ✓
  - 交叉验证 2：`ssm_conv1d = [4, 8192]`，而 `2×(16×128) (k) + 32×128 (v) = 4096 + 4096 = 8192` ✓
  - 交叉验证 3：`ssm_out = [4096, 2048]`，输入 4096 = value dim ✓；`ssm_norm = [128]` = v_head_dim ✓
- 状态张量 = 每 v-head 一个 `128 × 128` 的矩阵（`S ∈ R^{d_k × d_v}`），fp32：
  `30 层 × 32 head × 128 × 128 × 4 B = 62,914,560 B = 60 MiB = 62.9 MB` **✓ 数字来源确认**

**三处口径必须说清（否则会被误用）**：
1. "62 MB"是**单方向/单序列**：每 token 要**读一次 + 写一次** → 实际流量 **125.8 MB/token**。CHARTER 写的是"62 MB/token 读写"，若指合计则少了一倍。
2. 在 2 卡 `-sm tensor` 下，这 30 层是分卡放的 → **每卡 31 MB 驻留、每 token 各读写 31 MB**，卡间**零通信**（状态逐层更新，不参与 row-split 的 collective）。
3. 它不随 ctx 增长（STATE #2 ✓），所以它是**常数开销**，不是长上下文问题。

### 3.2 风险 #7 的结论是错的（重要纠正）

**【推算】** 拿它对比每 token 量：

| | 16K | 128K |
|---|---:|---:|
| 权重字节 | 1.976 GB | 1.976 GB |
| int8 KV 字节 | 0.173 GB | 1.384 GB |
| **fp32 delta-net 状态（读+写）** | **0.126 GB** | **0.126 GB** |
| 状态占比 | 5.5% | **3.2%** |
| 110 / 90 tok/s 下所需带宽 | 13.9 GB/s | 11.3 GB/s |
| 占 732 GB/s | **1.9%** | **1.5%** |

→ **fp32 状态在目标速度下只吃掉 1.5%~1.9% 的带宽。** 改 fp16 省下 0.6~0.9% 带宽，代价是把 30/40 层的注意力输出引入 0.05%~0.3% 的舍入误差（§3.3）。**这是拿一条精度风险换 <1% 的速度，明确不该做。**

**建议 Router 把风险 #7 从"改 fp16"改成"保持 fp32，并把 62 MB 这个数改成 126 MB/token（读+写）"** —— 顺带把 STATE #9 的"每 token 必经字节"标注是否含状态（现在 1.840 GiB 权重 + KV 未含 0.117 GiB 状态，差 6%，不影响结论）。

### 3.3 若真要改 fp16：安全性分析与回归方法

**【推算】** 误差传播思路（三步，都可写成脚本）：
1. **递归本身是衰减的**：`S_t = S_{t-1}·diag(a_t) + 更新项`，`a_t = exp(−softplus(·)) ∈ (0,1)`。误差按 `∏a` 几何衰减，**有效记忆长度 H ≈ 1/(1−ā)**（估 H ≈ 20~60 token）。因此单步舍入误差 `ε = 2^-11 = 4.9e-4`（**相对误差，与状态量级无关**）累积为 `ε·√H ≈ 0.2%~0.4%`，**不发散**。
2. **真正的风险不是累积，是范围**：fp16 上界 65,504、次正规下界 6e-5。delta-net 状态的尾部通道可能超出 → 一旦溢出变 inf，`S` 永久污染（与风险 #5 同类）。**必须先在 fp32 下量出 128K 长文上 `max|S|/RMS|S|` 的比值**；若 `max|S| > 3e4` 就**不许**改 fp16（除非加 per-head 缩放）。
3. **输出侧影响**：`y = Sᵗq`，误差 ≈ 状态相对误差 ≈ 0.3%；这个量级与 int8 KV 的 1.14% 同阶但更小，**对 ppl 的影响估 0.002%~0.03%** —— 又落在 0.02% 门上。

**回归方法（可执行，三道）**：
- **R1 状态保真（离线，不跑全模型）**：同一 8K 输入，分别用 fp32/fp16 状态跑 30 层递推，逐步记录 `‖S_fp16 − S_fp32‖_F / ‖S_fp32‖_F`。**PASS 判据：token 8192 处 ≤ 1e-3，且序列内单调有界（不出现后段 > 前段 2×）。**
- **R2 长文漂移**：128K 输入，在 token 8K/32K/64K/128K 四个点取上面的比值。**PASS：≤ 2e-3 且不随时间增长（斜率 ≤ 0）。**
- **R3 端到端**：§5 的 ppl A/B（fp32 状态作 `ppl_base`），**PASS：Δ ≤ 1e-4**。R3 不过就回 fp32，不调参。

---

## 4. W2 对拍协议（`w2_parity` 的落地，可执行判据）

### 4.1 门槛原文与它真正要求的东西

`gates.yaml::w2_parity`：`matched == total` 且 `matched >= 512`，**硬条件，无容差**。任务书：`temp=0` 下 512 token 全等。

**这是全项目最容易被误读的一条门。** 它要求的不是"logits 全等"（那不可能），而是"**512 步 argmax 全部相同**"。两者关系是：argmax 相同 ⇔ 每步 `logit[ref_top1] > logit[其他]` 在我们的 logits 上也成立。只要我们的 logit 误差 `< 该步的 margin`，argmax 就稳。

**明确说清"不可能"的部分（避免有人去追）**：
- **logits 全等不可能**：MoE 路由后 8 个专家的累加顺序、GEMM tile 的归约树、softmax 的 max/sum 归约树、`rmsnorm` 的 `rsqrt` 实现、`half2` 乘积的舍入 —— **五项都必不同**，每项给 1e-7~1e-3 的相对差，合计 **|Δlogit| ~1e-3（logits 量级 ~10 时）**。这不是 bug，是浮点的定义。
- **token 全等是可能的**，但**不是必然**：若参考实现在某步 margin < 1e-3，我们的 1e-3 误差就会翻牌。

### 4.2 判据设计（三层，前两层是诊断，第三层才是门）

| 层 | 判据 | 阈值 | 作用 |
|---|---|---|---|
| **L0 前置**（tokenizer） | 双方对同一 prompt 文本产出的 token id 序列逐位相等；`sha256(ids)` 落盘 | 必须完全相等 | 否则后面全是噪声 |
| **L1 数值**（诊断） | 每步对参考实现的 top-1 token 取 `|Δlogit|`；全体最大值 `max_abs_dlogit` | **≤ 1e-3** | 预测 L2 是否稳；不是门，但**不过 L1 就不要去赌 512 步的运气** |
| **L2 门**（gates.yaml） | `matched`（512 步 argmax 全等的步数）/ `total = 512` | `matched == 512` | 写入 `bench/W2-parity.txt` |
| **L3 分歧归因**（仅当 L2 失败） | 见 §4.4 | —— | 决定"是平局"还是"是 bug" |

**关于"允许的容差"的明确回答**：`gates.yaml` 没有容差，**我们也不申请加**（OPS §7：Worker 不得擅改门槛）。但我们要在**测试向量**上做手脚，这是合法的：
- **先量参考实现的 margin 分布**：对手选 prompt 跑 512 步，记录每步 `margin = logit[top1] − logit[top2]`。
- **选题判据**：所选 prompt 必须满足 `min(margin over 512 steps) ≥ 0.05`（比我们的 1e-3 误差大 50 倍）。
- 若所有候选 prompt 的 `min(margin)` 都 < 0.01，**这条门在当前实现精度下不可靠判定**，需上报（见 §7 R4）。
- 副产物：margin 直方图存进 `bench/W2-parity.txt`，margin < 1e-3 的步一律标注 `tie_risk`，`matched` 统计时**仍算失败但不判 bug**。

> 说明：**选测试向量不改门**，是标准的 test-vector selection —— 门要证明的是"实现对不对"，不是"运气好不好"。

### 4.3 基线怎么产生

**参考侧：llama.cpp（版本写死并记录 commit）**
```
# 单一确定性配置：单卡、无 tensor split、fp16 KV、FA 关
CUDA_VISIBLE_DEVICES=1 llama-cli \
  -m /home/yu/models/ornith35b/ornith-q4.gguf -ngl 99 --no-mmap \
  -c 32768 -b 512 -ub 512 -t 4 \
  -ctk f16 -ctv f16 --no-flash-attn \
  --temp 0 --top-k 1 --top-p 1 --min-p 0 --repeat-penalty 1.0 \
  --seed -1 --no-display-prompt \
  -p "$(cat bench/data/parity-prompt.txt)" \
  -n 512 --logits-all
```
- `--temp 0 --top-k 1` = 贪心，配合 `--seed -1` 固定采样器初值（贪心不抽样，但避免采样器内部状态影响）。
- **必须单卡**：`-sm tensor` 的 allreduce 加法顺序受 NCCL 算法选择影响，跨次可能不确定 → 会让"参考"本身不可重复。
- `--logits-all`（若版本无此开关，用 `bench/tools/dump_logits` 这个只依赖 llama.cpp 的独立小程序，**放在 `bench/tools/`，不进 `engine/`**）输出 JSONL：
  `{"step":i,"argmax":id,"top5":[[id,logit],...],"margin":float}`
- 落盘：`bench/results/w2/ref-<ts>.jsonl` + `ref.meta.json`（含 commit、CUDA 版本、`nvidia-smi -q` 快照、prompt 的 `sha256`、id 流 `sha256`）

**被测侧：我们的引擎**
```
engine/build/orith -m ... --ctx 32768 --temp 0 --greedy \
  --dump-logits bench/results/w2/ours-<ts>.jsonl \
  --prompt-ids bench/data/parity-prompt.ids   # 直接喂 id，绕开 tokenizer 分歧
  -n 512
```

**prompt**：`bench/data/parity-prompt.txt`，要求
- 长度 ≥ 768 token（512 生成 + 余量）
- 混合英文散文 + Python 代码 + 数字列表（覆盖路由分支）
- 落盘前记录 `sha256`，**不许在 W2 期间改**
- 512 步的 `min(margin)` 按 §4.2 的选题判据验过

### 4.4 第一个分歧 token 的二分定位（可执行流程）

前提：第 `k` 步分歧 ⇒ **前 k 步两边输入完全相同**（贪心、同一 token 流），所以分歧是 `logits_k` 的**一阶**问题，不是"累积漂移"。这让定位变得干净。

```
S0  确认 L1：k 步的 |Δlogit| 有多大？
    ├─ < 1e-5 → 不是数值问题，是 argmax/采样器实现问题（查 top-k=1 的 tie-break、argmax 的 NaN 处理）
    └─ ≥ 1e-5  → 进 S1
S1  回灌试验（5 分钟，先做这个，最省事）
    强制我们的引擎在第 k 步采纳参考的 token，继续生成 32 步。
    ├─ 32 步全等 → 该步是"平局翻牌"（margin < 1e-3），按 §4.2 标 tie_risk，**不是 bug**
    │              处理：换 prompt（选题判据）或接受 L1 ≤1e-3 的数值现状
    └─ 继续分歧 → 真 bug，进 S2
S2  层级二分（需要"逐层残差流 dump"）
    在本地 llama.cpp 分支加 env 门控 dump（LLAMA_DBG_DUMP=stride,path），
    对同一条 prefix（截到第 k 步的 token 流）跑两边，逐层算 cos_sim(h_ours, h_ref)：
      层号 = 第一个 cos_sim < 1 − 1e-6 的层
    ├─ L 是 30 个 delta-net 层之一 → 查 ssm_* 四件事：conv1d 的 stride、dt 的 softplus、
    │                                  alpha/beta 门控顺序、状态 update 是否 fp32
    └─ L 是 10 个全注意力层之一 → 进 S3
S3  层内算子二分（同一层，四个断点，按序卡）
    a) rmsnorm 输出      判据 cos_sim ≥ 1 − 1e-7（不对 → eps 位置或 fp32/fp16 位置错）
    b) qkv gemv 输出     判据 cos_sim ≥ 1 − 1e-6（不对 → 查 attn_q[2048→8192] 的 8,192 拆分：
                         q+输出门 vs q+k。STATE #18 明确说这一项**尚待确认**，
                         这是 S3 最可能命中的坑）
    c) per-head qk-norm  判据 cos_sim ≥ 1 − 1e-6（不对 → 查 q_norm 是 [256] per-head、
                         rope 只转 64 维、mrope 三段 [11,11,10] 语义）
    d) attention 输出    判据 cos_sim ≥ 1 − 1e-5（不对 → 关融合、单 tile、fp32 全路径重测）
S4  若 a~d 全过但 L1 仍大 → 是 MoE 路由：检查 top-8 索引集合是否完全一致、
    gate_inp 的 softmax/top-k 归一化顺序、专家累加顺序
```

**可执行性**：S0/S1 是纯脚本（读两份 JSONL 比数）；S2~S4 每步都有 `cos_sim` 阈值，脚本能直接判 PASS/FAIL。

---

## 5. W3 ppl 协议与门槛可达性判断

### 5.1 口径先钉死：`rel_diff(ppl, ppl_base) <= 0.0002` 的含义

`0.0002` 是**相对差**，即 0.02%。**这等价于 `|Δ log(ppl)| ≤ 2e-4`，也就是"每 token 平均 NLL 差 ≤ 0.0002 nats"**。这个换算很重要：0.02% 的 ppl 偏差 ≈ 0.0002 nats/token 的 NLL 偏差 —— 这是一个**极小的绝对量**（自然文本的 per-token NLL 标准差约 2~3 nats）。

### 5.2 语料与测量

| 项 | 规格 | 理由 |
|---|---|---|
| 语料 | **两段拼接，总长 ≥ 140,000 token**：① 一本公有领域长篇（PG19 风格，≥100K token 连续叙述）② 一段 ≥40K token 的代码/结构化文本 | 单一连续长文才让"128K 上下文"有意义；两段覆盖不同路由分布 |
| 固定性 | 原始 bytes 的 `sha256` + **token id 流的 `sha256`** 双落盘，写进 `bench/W3-ppl.txt` | 换语料就是换测量，不可比 |
| 长度 | 评分 131,072 token，**丢弃前 1,024**（delta-net 状态预热区），N = 130,048 | 前 1K 的 NLL 天然偏高，会把门淹没 |
| 前向 | 单次 teacher-forcing 全窗（chunked prefill，chunk=8192），不采样 | 定值；chunk 只影响速度不影响 NLL（KV 轴循环顺序固定） |
| 输出 | `ppl = exp(Σ NLL / N)`，同时打印 `ppl_base` | 对齐 gates.yaml 的两个 pattern |
| 附加 | 按 8K 分桶打印 NLL（16 桶） | 长程误差只会污染远距离桶；分桶能一眼看出"全局小偏差"还是"远端炸了" |
| 确定性 | `--attn-tile-fixed`（tile 参数写死）+ `--no-fuse` 对照组 | tile 大小会改 online-softmax 的归约顺序 |

### 5.3 怎么"排除 KV 量化的影响"—— 结论：不能排除，只能**分开测**

这是本节最关键的判断。**必须做 ablation 阶梯**，全部同一语料、同一 token 流、同一评分代码：

| 档 | KV | 累加 | 状态 | 用途 |
|---|---|---|---|---|
| **C0** | fp16 | fp32 | fp32 | 我们的"数值黄金"（不是门，是分母） |
| **C1** | int8 | fp32 | fp32 | 目标配置 |
| **C2** | int8 | half2 分块 | fp32 | 只测累加方式的代价 |
| **C3** | int8 | fp32 | fp16 | 只测状态精度的代价（§3.3 R3） |
| **B0** | fp16 | —— | —— | llama.cpp `-ctk f16 -ctv f16` |
| **B1** | **q8_0** | —— | —— | llama.cpp `-ctk q8_0 -ctv q8_0` |

然后报三个**可分辨的**数（**不要只报一个 rel_diff**）：
- `impl_fidelity = rel_diff(C1, B1)` ← **纯实现保真**（同量化）
- `quant_cost    = rel_diff(C1, C0)` ← **纯量化代价**（同实现）
- `end2end       = rel_diff(C1, B0)` ← **端到端**（= 两者之和，量化的锅也算我们头上）

### 5.4 测量不确定度（这是"门是否可判定"的关键）

**【推算】** 用**配对**估计量：`ΔL̄ = (1/N) Σ (log p_ref(x_t) − log p_ours(x_t))`，`rel_diff(ppl) ≈ |ΔL̄|`。

- 配对差的标准误：`SE = σ_Δ / √N`，`σ_Δ` = per-token NLL 差的**样本标准差**
- `σ_Δ` 的量级：若两边只差累加顺序，绝大多数 token 的差 < 1e-6，少数近并列 token 差到 1e-2 → **`σ_Δ ≈ 1e-2 ~ 3e-2`**
- `N = 130,048` → `SE = 1e-2/360.6 = 2.8e-5`（0.0028%）；悲观 `σ_Δ = 3e-2` → `SE = 8.3e-5`（0.0083%）

| 情形 | `σ_Δ` | `SE(ΔL̄)` | 门 2e-4 是 SE 的几倍 | 可判？ |
|---|---:|---:|---:|---|
| 配对、同实现不同量化（C1 vs C0） | 1e-2~3e-2 | 2.8e-5 ~ 8.3e-5 | **2.4× ~ 7×** | **勉强可判**（需 N ≥ 130K，且必须配对） |
| 配对、同量化不同实现（C1 vs B1） | 1e-3~1e-2 | 2.8e-6 ~ 2.8e-5 | **7× ~ 70×** | **可判** |
| **非配对**（两边各跑各的语料/窗口，或各测一次 ppl 相除） | σ ~ 1（不同文本） | ~ 3e-3 | **0.07×（门比噪声小 15 倍）** | **完全不可判** |

**判决**：
- **0.02% 的门只有在"配对 + 同一 token 流 + 同一评分代码"下才有意义。** 若 W3 的做法是"跑一次我们的 ppl，跑一次基线的 ppl，两个数除一下"，**这个门在统计上不可判定，任何 PASS/FAIL 都是随机的**。这是必须写进 `bench/W3-ppl.txt` 的方法学约束。
- 若 `σ_Δ` 实测 > 3e-2（即差异主要不是数值噪声而是结构性偏差），`SE > 8e-5`，门只剩 2.4 倍余量 → 需要 N ≥ 500K token 才能稳定判定（要算语料成本）。

### 5.5 门槛可达性（诚实判断，本工单最重要的输出）

| `ppl_base` 的定义 | 门的实际含义 | 预期结果 | 判断 |
|---|---|---|---|
| **B1：参考实现 + q8_0 KV**（推荐） | 实现保真（tile/归约/rope/rmsnorm 对不对） | `Δ ~ 1e-5 ~ 1e-4`，SE 2.8e-6~2.8e-5 | **可达。** 预期 PASS，且有余量 |
| **C0：我们自己 + fp16 KV** | 纯量化代价 | `Δ ~ 1e-4 ~ 1e-3`（§1.4 推算 + 社区 q8_0 锚点） | **边际，50/50 偏 FAIL。** 大概率 0.01%~0.1%，即 **0.5×~5× 超过门** |
| **B0：参考实现 + fp16 KV**（gates.yaml 的默认读法） | 量化代价 + 实现保真叠加 | `Δ ~ 1e-4 ~ 1e-3` | **大概率 FAIL，且 FAIL 的原因是量化，不是我们写错** |

**明确结论（不许含糊）**：
> **"int8 KV 相对 fp16 KV 的 128K ppl 偏差 < 0.02%"，我判断在当前证据下不可承诺。** 依据是 §1.4 推算（1e-4~1e-3，即 0.01%~0.1%）与社区 q8_0 KV 的 +0.01%~+0.05% 锚点，两者一致地落在门的两侧。
> **但"0.02% 的数值保真门"是可承诺的**（对 q8_0 参考实现，预期 1e-5 量级，有 7× 以上余量）。
> **所以这不是工程做不到，是门的定义需要 Router 裁决。**

**替代门方案（供裁决，任选）**：
- **方案 A（推荐，不改门槛数值，改分母）**：`ppl_base` 定义为 llama.cpp `-ctk q8_0 -ctv q8_0` 在同一语料上的 ppl。门 0.0002 保持不变，含义变为"实现保真"。**量化代价另开一条信息性指标** `ppl_quant_cost`，暂不设门，但 W3 报告必须出现，由 Router 决定 W4 前是否收紧。
- **方案 B（拆两条门）**：`rel_diff(C1, B1) ≤ 0.0002`（保真，硬门）+ `rel_diff(C1, B0) ≤ 0.003`（端到端 0.3% 硬门，逐步收紧）。需在 `gates.yaml` 加一节 `w3_ppl_e2e`，**属门槛变更，须 Router 在 `STATE.md` 留痕**。
- **方案 C（不改门，改配置）**：走 §1.5 第 2 档，K fp16 + V int8。量化代价降到 ~1e-4 以下更稳，但每 token 字节 15,360 → 128K 需 359 GB/s，**与 128K@90 tok/s 直接冲突**。不推荐。

---

## 6. 256K 可用性验证

### 6.1 显存预算（**【推算】**，按 int8 KV / q8_0 布局）

| 项 | 计算 | 大小 |
|---|---|---:|
| 权重（Q4_K，4.890 bpw，含 MTP 头但不加载） | `tools/gguf_meta.py` | **20.212 GiB** |
| int8 KV @262,144 | `262144 × 10,560 B` | **2.578 GiB** |
| delta-net 状态（fp32，单序列） | 62.9 MB | 0.059 GiB |
| conv1d 状态 | `30 × 8192 × 3 × 4 B` | 0.003 GiB |
| logits + lm_head 工作区 | `248320 × 4 B` + scratch | ~0.02 GiB |
| prefill 激活（chunk 8192：q + KV 中间） | 估算 | ~0.35 GiB |
| CUDA context + cuBLAS workspace ×2 卡 | 实测科目 | ~1.0~1.6 GiB |
| **合计** | | **≈ 24.2~24.8 GiB** |
| 可用（2×16 GB 标称，实注 ~15.7 GiB/卡） | | **31.4 GiB** |

→ **余量 6.6~7.2 GiB（约 27%）。256K 在 int8 KV 下不紧张。**
→ 对照：**fp16 KV @256K 要多 2.58 GiB（合计 26.8~27.4 GiB），仍然装得下**。所以 **int8 KV 不是 256K 的准入条件，它是 128K decode 的流量条件**（§2.2：省 1.9 ms / 22% 的 attention 预算）。别把理由说错。
→ 前提：**测试窗口内 strata 必须停**（CHARTER 红线 #2）。strata 常驻 512K 上下文的 KV，不停则上面的预算全部作废。

### 6.2 最小验证步骤（6 步，全部可脚本判定）

```
P0  环境哨兵（必须全绿，任一红 → INVALID 不消耗配额）
    curl -s -o /dev/null -w '%{http_code}' localhost:8080  == 000（已停）
    ss -ltn | grep -c ':8080'                              == 0
    nvidia-smi --query-gpu=index,memory.used --format=csv  → 两卡 P100 used < 500 MiB
    nvidia-smi --query-gpu=clocks.sm,temperature.gpu       → 记录起始时钟（Watchdog 基线）

P1  分配即验（256K 的 OOM 一定发生在加载期，因为 KV 要按 ctx 全额预分配）
    ./orith -m ... --ctx 262144 --kv int8 --dry-run-alloc
    判据：退出码 0；打印 kv_bytes == 2,768,240,640（= 10,560 × 262,144）；
          nvidia-smi 采样峰值 ≤ 15.5 GiB/卡（留 0.2 GiB 给显示/驱动）

P2  短探针（先证明 256K 位置编码不炸，成本 ~10 s）
    --ctx 262144 --prefill-chunk 8192 --prompt bench/data/probe-256k.txt --max-new 8 --temp 0
    判据：退出码 0；8 个 token 全有限 logits；无 ATTN_FINITE_CHECK 命中

P3  真跑一次（"一次生成"的正式判定）
    同 P2 但 --max-new 32；后台 500 ms 采样 nvidia-smi 到 logs/w3-256k-vram.log
    判据（四条全满足）：
      a) 退出码 0
      b) 峰值显存 ≤ 15.5 GiB/卡
      c) 32 token 全有限；distinct(32 token) / 32 ≥ 0.3（防"退化成同一 token 重复"这种静默坏掉）
      d) 无 NaN 哨兵命中、无 Watchdog INVALID

P4  时间记账（不是门，但要落盘）
    prefill 耗时：按 W0 实测 489 tok/s 推算 262144 token ≈ 536 s ≈ 8.9 min【推算】
    （CHARTER 风险 #8 的"2~2.5 min"是用被存疑的 1125 tok/s 算的，见 STATE §6.4；
      按实测值排窗请按 ~9 min + 加载 90 s + 余量 = 12 min/次）

P5  复跑一次（确认可重复，且不残留污染）
    同样命令再跑一次；判据同 P3，且两次输出 token 序列逐位相同（贪心、同 KV、同 tile → 应完全相同）
    两次不同 → 存在非确定性（原子加法/归约顺序/温度漂移），必须查清才能宣布"可用"
```

**"可用"的操作性定义**：P1~P5 全绿。**只证明"不 OOM"是不够的** —— 一个 NaN 化的进程同样不 OOM 且退出码 0。P3c/P3d 就是为了堵这个。

---

## 7. 风险清单 & 需要放宽/改写的门

| # | 风险 / 问题 | 等级 | 处置建议 |
|---|---|---|---|
| **R1** | **`w3_ppl` 的 0.02% 门在"int8 vs fp16"口径下不可达/不可判**（§5.5） | **高** | **需 Router 裁决**：采用 §5.5 方案 A（改 `ppl_base` 定义为 q8_0 参考）或方案 B（拆两条门）。门槛变更须 `STATE.md` 留痕 |
| **R2** | `w3_ppl` 若**非配对测量**，门比噪声小 15 倍，判 PASS/FAIL 无意义 | **高** | 写死测量协议（§5.3 的 C0~C3/B0~B1 六次、同一 token 流）。`bench/W3-ppl.txt` 必须打印 `σ_Δ` 与 `SE`，否则视为无效测量 |
| **R3** | **风险 #5 的 NaN 在 CUDA 12.9 上未验证** | **高** | W3 第一个动作 = §2.5 的位点探针（4K/4.1K/6K/8K/16K/32K/64K/128K）。这是 W3 前置门，不是诊断 |
| **R4** | `w2_parity` 硬门依赖 margin，prompt 选得差则随机 FAIL | 中 | 按 §4.2 选题判据选（min margin ≥ 0.05），margin 直方图落盘。**不改门** |
| **R5** | **CHARTER 风险 #7 的结论错**（62 MB 不是瓶颈，占带宽 1.5%~1.9%）；"读写"少算一倍 | 中 | 改为"保持 fp32 状态；数字订正为 125.8 MB/token（读+写）。改 fp16 不值得" |
| **R6** | **CHARTER 风险 #8 的 256K prefill 时间偏乐观 4×**（2~2.5 min → ~9 min） | 中 | 排窗按 12 min/次；依据：W0 实测 489 tok/s × 7.78 GFLOP/token = 3.9 TFLOPS → 2.04 PFLOP / 3.9 TFLOPS ≈ 536 s |
| **R7** | `attn_q[2048→8192]` 的 8,192 拆分（q+输出门 vs q+k）**仍未确认**（STATE #18） | 中 | 它会让 W2 直接 FAIL 且表现为"qkv 之后全错"（§4.4 S3b）。建议 W2 开工前先用 gguf 张量 + config 把它钉死 |
| **R8** | STATE/W0-findings 的 KV 字节用 10,000 B/token 取整，与精确值差 2.4%~5.6% | 低 | 引用时标口径；`gates.yaml` 不依赖这个数，不影响判定 |
| **R9** | `prefill ≥1100 tok/s` 这条验收线**没有可信基线**（STATE §6.4：1125.6 口径未定，实测稳态 489.4） | 中 | **需 Router 裁决**：建议改写为"相对 W0-A `tensor` 实测不退化（pp512@16K ≥ 465，-5%）"，否则该门不可判定 |
| **R10** | tile 参数改变会改 online-softmax 归约顺序 → 影响 ppl 到 1e-5 量级 | 低 | W3 测量锁 `--attn-tile-fixed`；W4 若要调 tile，须重跑一次 ppl 确认仍在门内 |

### 附：跨工单一致性检查（顺手发现，供 Router 记一笔）

- **128K@90 tok/s ⇔ 有效带宽 302 GB/s**（3.360 GB/token，含 int8 KV）。这与 **W1 的 300 GB/s 门是同一件事**，但与 STATE §6.1 的"296 GB/s"有差异（那里 KV 用 1.310 GB 取整）。**三个数（296 / 300 / 302）应统一口径**，否则以后会出现"W1 过了但 128K 不达标"的口水战。
- **16K@110 tok/s ⇔ 227 GB/s 的权重侧带宽**（1.976 GB / 8.7 ms），比 STATE 的 235 GB/s 略低，因为 attention 在 16K 只占 0.4 ms。→ 结论不变：**W1 的 300 门对 16K 够用且有余量。**

---

## 8. 附：本文档所有"可执行判据"一览（脚本要能直接判 PASS/FAIL）

| ID | 判据 | 阈值 | 数据来源 |
|---|---|---|---|
| KV-1 | `kv_bytes_per_token` | `== 10560` | 引擎启动打印 |
| KV-2 | `kv_bytes(ctx=262144)` | `== 2768240640` | 同上 |
| ATTN-1 | smem/block | `≤ 24576` B | 编译期 `cudaFuncAttributes` |
| ATTN-2 | regs/thread | `≤ 128` | 同上 |
| ATTN-3 | `blocks_per_sm` | `≥ 2` | 同上 |
| ATTN-4 | `finite_check_hits` | `== 0` | 运行时哨兵计数 |
| ATTN-5 | NaN 位点探针（各 ctx 长度 8-token 生成） | 全部退出码 0 | 探针脚本 |
| STATE-1 | `state_rel_err` @8K（fp16 vs fp32） | `≤ 1e-3` | R1 |
| STATE-2 | `state_rel_err` 在 8K→128K 的斜率 | `≤ 0` | R2 |
| W2-L0 | `sha256(ids)` 双方相等 | `==` | 两份 dump |
| W2-L1 | `max_abs_dlogit`（参考 top-1 上） | `≤ 1e-3` | JSONL |
| W2-L2 | `matched` / `total` | `matched == total == 512` | **gates.yaml `w2_parity`** |
| W2-L3 | 回灌 32 步复现率 | `== 32/32` 判 tie_risk；否则判 bug | S1 |
| W3-1 | `N` 评分 token 数 | `== 130048` | W3 日志 |
| W3-2 | `se_delta` | `≤ 3e-5`（否则测量无效） | W3 日志 |
| W3-3 | `rel_diff(ppl, ppl_base)` | `≤ 0.0002` | **gates.yaml `w3_ppl`** |
| W3-4 | 8K 分桶 NLL 的最大桶间差 | 报告（不设门，>1e-3 要查） | W3 日志 |
| M256-1 | 峰值显存/卡 | `≤ 15.5 GiB` | P3b |
| M256-2 | `distinct_tokens/32` | `≥ 0.3` | P3c |
| M256-3 | 两次运行 token 序列相同 | `==` | P5 |

---

*本文档为设计分析：未运行任何基准、未修改 `engine/`、未触碰 8080 上的 strata、未用 sudo。所有【推算】均给出算式，可用已核实的张量元数据（`docs/design/arch-inventory.txt`）与 W0 实测（`STATE.md` §6）复核。*
