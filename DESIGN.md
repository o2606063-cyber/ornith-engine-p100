# Ornith-1.5-35B-A3B 专用推理引擎 —— 设计要点 (v3)

> 目标硬件：RTX 3050 8G + 2×P100-16G(HBM2) + 32G DDR4
> 目标模型：`ornith-ai/Ornith-1.5-35B-A3B`（GGUF 内 arch **`qwen35moe`**，34.66B / ~3.2B active）
> v3 变更：**W0 实测落地**（量化/切分/ctx 全部补齐）+ 四份并行设计定稿 + 三处社区结论校正。
> 纯理论数字来自 `tools/roofline.py`；标 `[实测]` 的来自本机 W0-A（`bench/W0-baseline.csv`）；标 `[社区]` 的来自 qr0n/p100-llama-cpp。
> 详细设计见 `docs/design/01..04`，本文件是决策层。

---

## 0. v3 设计定稿（先读这一节，下面 v1/v2 的旧结论已标注废弃）

### 0.1 三条被实测推翻的旧判断

| 旧判断（v1/v2） | v3 实测/复核 | 影响 |
|---|---|---|
| MoE 上 `-sm layer` 优于 `tensor`（引用社区 50–51 vs 20–22，4 卡 Q6_K） | **本机 2 卡 Q4_K 上 `tensor` 全档更优**：16K 53.92 vs 51.76、128K 47.99 vs 41.56、prefill +35% | 社区结论不可跨机器/跨量化迁移。切分定稿见 §0.3 |
| 每 token 必经权重按 Q5_K 2652 MB 估 | **实际 Q4_K，1.976 GB**（专家活跃切片 0.568 + 稠密 1.272） | 验收线所需带宽从 300 降到 235 GB/s（16K） |
| 退路 1（fp16 dense）字节数 1.9× | **3.27×**；整模型 fp16 需 70 GB（装不下）；只换稠密段封顶 78 tok/s | **退路 1 算术上出局，W1 失败应直接跳退路 2** |

### 0.2 核心结论：瓶颈是指令发射 + 固定开销，不是带宽

用 16K 与 128K 两个实测点做差分（这是 W0-A 最大的副产品）：

- **KV 的边际带宽 = 1.146 GB / 2.292 ms ≈ 500 GB/s**（峰值的 68%）
- **权重路径只有 108.5 GB/s**，且**对上下文长度不敏感**（depth-0 交叉验证误差 0.9%）
- ⇒ 128K 的"有效带宽更高"（158 vs 115）**纯粹是稀释效应**：便宜的 KV 字节掺进了分子，不是权重路径变快了。
- ⇒ **"有效 GB/s" 不宜再当 KPI**，应改用 **SASS/字节**：Q4_K 每字节需 ~15 条 SASS，int8 KV 只需 ~1.5 条。

**每 token 18.55 ms 的预算拆解（16K）**：

| 项 | ms | 占比 |
|---|---:|---:|
| 稠密 GEMV | 8.59 | 46% |
| 专家 GEMV | 5.60 | 30% |
| 专家路由 | 0.58 | 3% |
| KV 读取 | 0.33 | 2% |
| **跨卡归约** | **2.10** | **11%** |
| **内核启动/调度** | **0.90** | **5%** |
| elementwise | 0.45 | 2% |
| **固定开销 F 合计** | **3.45** | **18.6%** |

**指令预算**：`BW[GB/s] = 2908 · η / k`（η=0.527 由 `[社区]` 165.8 GB/s @ 9.25 反解）
- 235 GB/s（16K@110）需 **k ≤ 6.5**
- 300 GB/s（W1 门）需 **k ≤ 5.1**
- 现状反推 **k ≈ 11**（不是社区的 9.25 —— 差在专家 GEMV 的 prologue 摊薄不足与 Q6_K 部分）
- 交叉校验（第二份独立分析）：现状 IPC 仅峰值 19%，允许 k = 4.3（IPC 0.77）～6.8（IPC 1.2）

**⚠️ CHARTER 漏掉的必要条件**：只把 k 压到 5，若 F 仍是 3.45 ms，**只有 94 tok/s**；
只压 F 不压 k → 63 tok/s；只压 k 不压 F → 69 tok/s。**两者必须同时做才够 110。**
→ 建议把「归约 ≤1.23 ms」与「启动 ≤0.3 ms」写进 W2 门，不要只押 W1 单点。

### 0.3 五条定稿（W2 起照此实现）

| # | 定稿 | 依据 |
|---|---|---|
| 1 | **切分 = EP2 + TP2 混合**：256 个路由专家按 `e%2` 轮转整专家放置（18.80 GiB，占权重 93%），**永不按行切**；稠密/shared expert/embed/lm_head 全部 TP2。每卡 10.106 GiB，零字节差 | `03-memory-split.md` §1 |
| 2 | **3050 完全不用**（只做 tokenizer/HTTP/采样）。lm_head 放 3050 净亏 0.85 ms；dense 全放净亏 ≥5.8 ms，且已被 21.4 tok/s 实证 | 同上 §2 |
| 3 | **归约是延迟问题不是带宽问题**：每 token 跨卡仅 1.343 MB（纯字节 0.341 ms = 1.8%），但实测归约开销 **3.5 ms = 19.4%**（每次 ~43 µs）。PCH ×4 只解释其中 9.7%，升到 ×16 也只降到 3.2 ms。**真杠杆是把每次归约从 43 µs 压到 ≤15 µs** | 同上 §3 |
| 4 | **KV 用 ggml `q8_0` 兼容 int8**（10,560 B/token，非整 10 KB），per-head-per-token 对称量化，按 KV-head 一卡一个、永不跨卡。用 q8_0 是为了能拿到"同量化参考基线" | `04-longctx-verify.md` §1 |
| 5 | **attention 与 delta-net 状态一律 fp32 累加 / fp32 状态**。half2 顺序累加引入 2.2% logit 误差（比 int8 KV 的 1.14% 还差一倍），而全 fp32 只多花 0.57 ms/token（5% 预算）。**精度不省** | 同上 §2.4 / §3 |

### 0.4 计算图：两处最容易写反的地方（`01-compute-graph.md` 已用源码行号钉死）

1. **全注意力层 `attn_q[2048→8192]` 是 `q(4096) + 输出门(4096)`，且按头交织** `[q256, gate256]`；门 sigmoid 后逐元素乘注意力输出，`wo` 只吃 4096。**按连续块切会静默出错。**
2. **线性层 `attn_qkv[2048→8192]` = q(2048) + k(2048) + v(4096)**（k-head 128×16，v-head 128×32，偏移 0/2048/4096）；`attn_gate[2048→4096]` 是 **z**，做 `ssm_norm` 的 **SiLU 门**，不是 q/k 分量。

其余已钉死：delta-net 前向（conv k=4 → per-head rms_norm → 状态 s[128,128,32] → ssm_norm⊙silu(z) → ssm_out）、
**post-norm + 双残差**（`x+=attn; r=x; x+=moe(post_norm(x))`）、qk-norm 在 RoPE **之前**、
**IMRoPE 只转每头前 64 维**（NEOX 半劈配对 i↔i+32，sector%3 交错 [t,h,w]=[11,11,10]）、
MoE 无 bias / softmax(256) / top8 / **renormalize** / 共享专家 sigmoid 标量门。

### 0.5 W1 工单要改的口径（需签发人确认，见 §10 留痕）

| 项 | CHARTER 原文 | 建议 | 理由 |
|---|---|---|---|
| 微基准量化 | **Q5_K** GEMV 2048×512 | **Q4_K** | 模型里 **Q5_K 占 0% 字节**；只有 Q4_K(75.4%) / Q6_K(24.2%) / F32。用 Q5_K 做门等于把 300 抬到 ~337 |
| 门槛 | ≥300 GB/s | 保持 300，口径改 Q4_K | 按真实 1.976 GB/token，235 GB/s 就够 110 |
| 漏测项 | —— | **加测 Q6_K lm_head**（0.417 GB，占每 token 字节 **21.1%**） | 从未测过，却占五分之一流量 |
| 附加产出 | —— | 同窗口加做**固定开销 F 的逐 kernel 拆解**（10 分钟） | 决定 k 目标取 6.5 还是 5.1 |

### 0.6 需要签发人裁决的三处门（`04-longctx-verify.md` §5.5/§7）

1. **`w3_ppl` 的 `ppl_base` 分母定义**。0.02% 是"比谁"的问题，不是"算不算得准"的问题：
   - 分母 = q8_0 KV 参考 → **可达**（预期 Δ~1e-5，7× 余量）
   - 分母 = fp16 KV 参考 → **我判断不可承诺**（推算 0.01%~0.1%，正好跨在门两侧）
   - 建议：改分母为 q8_0 参考，或拆成"实现保真"与"量化代价"两条门。
2. **CHARTER 风险 #7 措辞订正**：62 MB 数字**是对的**（30×32×128×128×4 = 62.9 MB 单方向，读写 125.8 MB/token），
   但"fp32 状态是瓶颈"**是错的** —— 只占流量 1.5~1.9%。**结论改为：保持 fp32，不改 fp16。**
3. **`prefill ≥1100 tok/s` 无可信基线**：实测 pp512@16K 为 363.66(layer) / 489.42(tensor)。
   建议改为「pp512@16K ≥465 不退化」，或补测 `-p 16384 -n 0 -d 0` 定口径后再定门槛。

---

## 0. 这个模型为什么能塞进这台机器

它不是普通 35B MoE，是 **30 层 linear_attention + 10 层 full_attention 的混合架构**：

| 项 | 值 | 含义 |
|---|---|---|
| 层 | 40（`full_attention_interval=4`） | 30 线性 + 10 全注意力 |
| KV | **只有 10 层**，2 KV-head × head_dim 256 | 10 KB/token(fp16) / 5 KB(int8) |
| 线性状态 | 30 × 32 × 128 × 128 = 15.7M vals | 31 MB fp16，**不随 ctx 增长** |
| 256K 上下文 KV | 2.68 GB(int8) / 5.37 GB(fp16) | 不是全注意力模型的 20 GB+ |

**这就是能跑 256K 的根本原因。** 现有 DSH 那个模型逼近 128K 就被显存卡死，是因为它每层都有 KV；这个模型 3/4 的层是常量状态。

容量账（Q6_K 专家 + int8 KV）：

```
ctx=256K   dense 1.80 + expert 26.42 + KV 2.68 + state 0.03 = 33.6 GB / 40 GB   (84%)
ctx=128K   dense 1.80 + expert 26.42 + KV 1.34 + state 0.03 = 29.6 GB / 40 GB   (74%)
```

**32G DDR4 完全用不上**，不需要 expert offload。社区也验证过：176B-A3B 用 `-ncmoe` 把专家放系统内存时，75% GPU 时间耗在一次性模型上传上，端到端反而退 13%（噪声量级）——DDR4 流式对 decode 是陷阱。

---

## 1. 核心约束：P100 的 decode 是**指令发射受限**，不是带宽受限

这一条决定所有内核和量化选型，优先级高于本文其他任何内容。

`[实测]` llama.cpp 在 P100 上跑 decode：

| 指标 | 值 |
|---|---|
| `mul_mat_vec_q` 占 decode 时间 | **92.4%** |
| SASS 指令数 / 每权重 | **9.25** |
| GPU 忙碌率 | 97% |
| 实际带宽 | **165.8 / 607 GB/s（27%）** |
| int8 MAC 利用率 | 14% |
| warp-instruction issue | 76–99% |

原因：**sm_60 没有 `__dp4a`**（sm_61+ 才有），Q4/Q5 的 unpack 只能靠标量 XMAD 模拟。GP100 是唯一具备全速 fp16 的 Pascal：`half2` FMA **15.80 TOP/s** vs 模拟 4-way byte dot **3.95 TOP/s**，**恰好 4.0 倍**。

**推论一（对 roofline 的修正）**：我按带宽算出的 128K → 195 tok/s 不成立。按 165.8 GB/s 有效带宽，Q5 每 token 必经 2.52 GB（dense 1.54 + expert 0.71 + lm_head 0.27）→ **15.2 ms → 66 tok/s**。这是现实起点，不是 195。

**推论二（解释了现有体感的违和）**：3050 的 179 GB/s 和 P100 现在跑出来的 166 GB/s 差不多——**P100 的带宽优势被指令发射限制吃掉了**。所以"3050+双 P100"目前感觉不如预期，不是卡的问题，是内核的问题。

**推论三（自研的价值锚点）**：把 9.25 条/权重压到 3 条以下 → 166 → 400+ GB/s → **66 → 150 tok/s**。这才是这个项目的 ROI 所在，而不是"手写更快的 GEMV"这种笼统说法。

**推论四（量化选型的反直觉结论）**：由于带宽只用 27%，你有 3.7× 的带宽余量。fp16 的成本是 Q4_K 的 3.56× 字节，但每 2 个权重只需 1 条 `HFMA2`。**所以 fp16 / Q8 在 P100 上可能不比 Q4_K 慢，且质量好得多**——前提是它装得下。Ornith 的专家 fp16 = 64 GB、Q8 = 32 GB，都装不下，所以只能 Q5/Q6；但 **dense 部分（2.2B）和 lm_head 应该上 Q8 甚至 fp16**，不要无脑 Q4。

---

## 2. 多卡切分：P2P 必须关闭，`par/pipe` 是实测题不是理论题

### 2.1 P2P：双路机器上一律不开（v1 结论已反转）

`[实测]` upstream README 原文：

> Do not set `GGML_CUDA_P2P` — on a dual-socket P100 box it is a **10.7x regression** (pp2048 **357.34 → 33.45**), even though `cudaDeviceCanAccessPeer` returns true both ways. Peer access across the **UPI hop** is pathological here.

另一份 4×P100 双路 X99 报告：`GGML_CUDA_P2P=1` 损失 **40%**，`GGML_CUDA_ALLREDUCE=none` 损失 **25%**。两者都保持不设置。

三条路径的真实排序：

| 路径 | 实测 | 机制 |
|---|---|---|
| P2P 跨 UPI | 357 → **33 tok/s** | 两卡在不同 socket，P2P 穿 UPI |
| 上游默认回退 | 占 GPU 时间 **23.1%** | Pascal 被判不合格（`__nanosleep` 需 sm70+）→ 退回 **f32 过主机内存 + 独立 add kernel**；2048-token prefill 产生 **20.5 GB** PCIe 流量（256 次 D2H + 258 次 H2D，每次 40.0 MB） |
| 主机中转 + 4 项优化 | **最快** | 见下 |

主机中转要快的四个必要条件（缺一个就退回慢路径）：

1. **bf16 wire format** — 交换字节数减半（`GGML_CUDA_AR_BF16_THRESHOLD`）
2. **小张量走融合 chunked kernel** — decode 的 10 KB 级交换不启动 copy engine，靠 kernel 内融合 + `clock64` 自旋（pre-Volta 无 `__nanosleep`）
3. **copy-engine H2D 用独立流** — P100 有 2 个 copy engine（`asyncEngineCount=2`），上游把 D2H/H2D 放同一条流 → 每卡一次只拷一个方向（2048-token prefill 每卡 642 ms 拷贝、零重叠、占墙钟 12.2%）。拆双流后 2 MB pinned 拷贝 **100–111 ms → 55 ms**
4. **正确的事件依赖** — compute 流必须等本卡自己的 D2H 完成（add kernel 写 D2H 正在读的 buffer）。漏掉这条"同样快"但困惑度 **7.68 而非 3.53**

⚠️ 上游内部 AllReduce **只支持恰好 2 个设备**（否则日志 `n_devices != 2?` 并退回通用路径）。三卡 tensor 切分需要自己扩展到 N。

### 2.2 `-sm layer` vs `-sm tensor`：MoE 上实测反转

`[实测]` **A3B MoE 偏好 `-sm layer`：50–51 vs 20–22 tok/s**；dense 27B 则相反（`-sm tensor`，4 卡 @262k 从 stock ~13 提到 22–25）。

能对上账：Q6_K 下每 token 必经约 3.1 GB，单卡 585 GB/s → 5.3 ms；四卡层切分串行 4× = 21 ms ≈ **47 tok/s**，实测 50–51 吻合。张量切分只跑到 20，说明每层同步延迟没被摊掉。

**判据：每层工作量 vs 单次同步延迟。**
- 短上下文（每层只搬 ~18 MB 专家）→ 层切分赢
- 128K 以上（10 层 full-attn 把每层工作撑大）→ 张量切分才可能赢

所以：**P1 先用 `pipe`（层切分，零同步）求正确性，但它可能就是终点**。张量切分必须等 GEMV 提速之后才有意义——在 166 GB/s 的时代，多出来的并行度会被同步开销吃掉。

---

## 3. 放置策略：3050 不能当主力

有效带宽 P100 585 GB/s（×0.8）、3050 179 GB/s。三种放置的**理论** roofline（Q5_K，int8 KV；实际要按 §1 打约 1/3 折）：

| ctx | 3050 当主力 | 层流水 | par（head+expert 切） |
|---|---|---|---|
| 8K | 87 | 211 | 466 |
| 128K | 42 | 78 | 195 |
| 256K | 27 | 46 | 120 |

3050 一旦持有 dense 权重就是固定损耗：always-on 1.54 GB + lm_head 0.27 GB，`1.81 / 179 = 10.6 ms`，与 ctx 无关。

**分工**：
- **P100#0 / #1**：routed experts（各 128 个）+ 全部 dense/attn + KV + 线性状态
- **RTX 3050**：vision tower（纯文本就不加载，省 0.4B）、MTP draft head、sampler、prefix cache 池、tokenizer

3050 的 bf16 / int8-TC / FA2 在这个 workload 里全部用不上：tensor core 提的是算力，你被卡的是指令发射。

---

## 4. 内核优先级（按 ROI）

1. **GEMV / MoE GEMV —— 唯一真正重要的事**（占 92.4% 时间）
   目标：**每权重 SASS 指令从 9.25 压到 <3**。
   - 用 `prmt` + `half2` 做 Q6_K/Q5_K → fp16 的批量 unpack，不要逐元素
   - GP100 上 fp16 packed FMA 是 int8 模拟的 4 倍，dequant 后立刻用 `HFMA2` 消费
   - 每 expert 仅 3.14M params（2048→512→2048）、inter=512，粒度极细 → CTA-per-expert，一次流式读完
   - 验收指标：**有效带宽 ≥ 400 GB/s**（当前 165.8），或 `mul_mat_vec` 占 decode 时间 < 60%

2. **Fused GatedDeltaNet decode**（30 层）
   qk L2-norm → conv1d(k=4) → beta/gate → rank-1 delta 更新 → 输出门控 融成一个 kernel；状态 32×128×128 常驻 shared mem。
   `mamba_ssm_dtype=float32` 意味着原始实现每 token 读写 62 MB 状态，改 fp16 减半，但要做长上下文精度回归。

3. **head_dim=256 / 2 KV-head 的 tiled online-softmax**
   FA2 的 warp-specialization 需 Ampere，P100 只能 FA1 风格 shared-mem tiling。只有 10 层用到。
   `attn_output_gate=true`：o_proj 前要乘 sigmoid gate。

4. **lm_head 分片 + top-k only**
   vocab 248320 untied，Q8 下 540 MB/token = 0.92 ms（P100）；两卡各分一半 vocab、只回传 top-k。

---

## 5. MTP 投机解码：收益不确定，必须设 kill 条件

checkpoint 自带 MTP 头（`mtp_num_hidden_layers=1`），但社区实测在 **A3B MoE 上"MTP slower in every case it tried"**——推测是 ~50 tok/s 的普通 decode 太便宜，draft 开销盖过收益。dense 27B 上则明确有效（**26.2 → 40.9 tok/s**，真实 prompt）。

所以本项目的定位：**P5 阶段做，带 kill 条件**，不要当成板上钉钉的 1.5×。

| draft 数 | 接受率 | 期望 tok/次 | 理论净加速 |
|---|---|---|---|
| 2 | 65% | 2.07 | 1.54× |
| 2 | 75% | 2.31 | 1.71× |
| 3 | 65% | 2.35 | 1.38× |

draft=2 优于 3：带宽/指令受限时，验证成本上升快于接受长度收益。
**kill 条件**：端到端 tok/s 无 ≥10% 提升，或质量退化超 1 个标准误 → 直接砍掉，把预算还给 §4.1。

---

## 6. 社区已有成果（先站在上面，别重复踩坑）

| 仓库 | 是什么 | 对本项目的用处 |
|---|---|---|
| `Kmic-68/llama.cpp`（别名 `Kmic-68/llama`） | Pascal 专用 fork，2026-09 建，README 称 decode 1.86×、带 MTP 3–4×、prefill 2× | 主要参考实现；建议直接拿它当 **P0 基线**，而不是原版 llama.cpp |
| `qr0n/p100-llama-cpp` | 18 个 patch 的**逐条测量与机理分析** | 最有价值的是「为什么」：AllReduce 三条路径、9.25 instr/weight、fp16 4×、CUDA 版本坑。**先读它再写代码** |
| `Keoian/dual-p100-qwen-3-8-27b` | Docker 部署套件（校验和下载、启动脚本、Unraid） | 部署脚手架 + 一份真实可跑的参照配置 |

参照成绩（2×P100，Qwen3.8-27B Q6_K，CUDA 12.4 / driver 580 / 250W cap）：原版 llama.cpp **17.5 tok/s** → fork 无 MTP **32.6** → fork+MTP **49.2**（写文档）/ **66.7**（低推理档逻辑题）；**128K 时掉到 37**；prefill 仅 400–493 tok/s（30k token 编码 agent 提示词等 75 秒）。

对你的 35B-A3B：dense 部分比 27B 小（2.2B vs 27B），专家每 token 只读 0.71 GB，**理论上应该比 37 tok/s 快得多**——前提是 §1 的指令发射问题被解决。

---

## 7. 数值与格式陷阱

- 模型是 **bf16**，P100 **不支持 bf16** → 必须转 fp16。残差流建议全程 fp32（hidden 只有 2048，成本可忽略）。
- **CUDA 12.8 + fp16 GEMM attention → NaN**（补丁 0010 路径）：仅在 KV cache ≥ 4096 token 后启用该路径，NaN 会**留在 KV cache 里**，llama-server 之后每个请求都返回垃圾直到重启。cuBLAS 12.4 不发生。修法：非 12.4 强制 fp32（32k 深度 prefill −16.8%，355→295）或 `GGML_CUDA_FA_GEMM_PREC=32`。
- `partial_rotary_factor=0.25`：256 维里**只有 64 维**做 RoPE，其余原样通过。整维旋转是常见 bug。
- `mrope_interleaved=true` + `mrope_section=[11,11,10]`：纯文本也要按三区间 interleave。
- `rope_theta=1e7`，`max_position=262144`；YaRN 按需（factor 4 → ~1M），静态缩放会损伤短文本。
- 官方 8bit 版是 **MLX 风格 group-64 affine + zero-point，不是 GGUF**，不能直接当权重源。

---

## 8. 风险（按严重性）

| # | 风险 | 影响 | 处置 |
|---|---|---|---|
| 1 | **指令发射受限**（9.25 instr/weight，带宽只用 27%） | 直接决定能不能超过 66 tok/s | §4.1，验收指标写死「有效带宽 ≥400 GB/s」 |
| 2 | **CUDA 13 已移除 Pascal**；Pascal 被判不合格（`__nanosleep` sm70+） | 编译不过 / 默认回退到最慢路径 | 锁 CUDA 12.x；12.4 的 nvcc 拒 gcc-15 → `gcc-13`；显式 `-gencode arch=compute_60` |
| 3 | 误开 P2P / 跨 UPI 交换 | **10.7× 回退**，且 `CanAccessPeer` 返回 true 会骗人 | 永久不设 `GGML_CUDA_P2P`；先 `nvidia-smi topo -m` 看是 `SYS` 还是 `PHB` |
| 4 | **双架构编译拉低 Pascal 调优**（3050 是 sm_86） | 混编后 P100 侧性能莫名下降 | 分开编两套 cubin / 两个 .so，不要 `ARCHITECTURES="60;86"` 一次过；改完比 `cuobjdump -sass` |
| 5 | expert 负载不均（256 选 8） | 张量切分退化为层切分 | 用真实 trace 做 balanced assignment，不按 expert-id 切 |
| 6 | 长 prefill 极慢（理论 256K ≈ 2–6.5 min） | 编码 agent 体验差 | chunked prefill + prefix cache；参考值 400–493 tok/s |
| 7 | P100 约 **60 秒后热降频** | 静默污染 A/B 测量 | 所有对比从相同起始温度测；固定 250W / 150W cap |
| 8 | deltanet 状态 fp32 带宽 | 128K 预算里占 5–10% | 改 fp16 + 长上下文精度回归 |

---

## 9. 阶段计划

| 阶段 | 内容 | 通过标准 |
|---|---|---|
| **P0** | `Kmic-68/llama.cpp` + 现成 GGUF 跑基线（不是原版）；`nvidia-smi topo -m` + `p2pBandwidthLatencyTest` | 拿到 8K/64K/128K 的 prefill/decode 实数；确认 `-sm layer` vs `-sm tensor` 在你的机器上哪个赢 |
| **P1** | 两卡 `pipe` 模式，Q4/Q5 专家，纯正确性，无融合内核 | logits 与 GGUF 基线对齐（top-5 一致）；先不计性能 |
| **P2** | **GEMV 重写**（§4.1），目标是全部收益的 60% | 有效带宽 166 → ≥350 GB/s；`mul_mat_vec` 占比 <70% |
| **P3** | 融合 GatedDeltaNet kernel | 30 层部分耗时降 ≥40% |
| **P4** | int8 KV + tiled attention，打通 128K/256K | 128K ≥90 tok/s |
| **P5** | MTP（带 kill 条件） | 端到端 ≥10% 提升，否则砍 |
| **P6** | OpenAI 兼容 server，接进 DSH | 与现有 harness 对齐 |

**关键顺序调整**：v1 把"切 par 拿 2.5×"放在 P2，现在改为**先把 GEMV 提速**。理由：在 166 GB/s 的时代，增加并行度只会放大同步开销——社区已经用 50 vs 20 的实测证明了这一点。

---

## 10. 要不要 fork llama.cpp？

**不建议 fork，但建议复用三样东西**：GGUF 量化格式/张量布局、`qr0n` 那 18 个 patch 的**机理结论**（不必搬代码）、以及把 `Kmic-68` 的构建当 logits 对齐 oracle。

理由：llama.cpp 的 ggml 图调度器按 backend 切图、均匀 tensor-split，是非对称放置的最大障碍；而且它的 `mul_mat_vec_q` 就是那个 9.25 instr/weight 的瓶颈。模型结构静态、只有 40 层，手写 unroll 的执行计划反而更简单——这也才是"特化"的真实含义：**不是重写框架，是把每权重指令数砍掉 2/3。**
