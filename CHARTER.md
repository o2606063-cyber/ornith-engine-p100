# 任务书 · Ornith-1.5-35B-A3B 专用推理引擎

| 项 | 内容 |
|---|---|
| 编号 | OE-001 |
| 签发 | 2026-11-26 |
| 阶段 | 立项 + W0 准备 |
| 目标主机 | `192.168.50.127`（Debian 13，OpenSSH 10.0p2，SSH:22 已开） |
| 目标硬件 | RTX 3050 8G + 2×Tesla P100-PCIE-16GB(sm_60) + 32G DDR4 |
| 目标模型 | `ornith-ai/Ornith-1.5-35B-A3B`（`qwen3_5_moe`，34.66B / ~3.2B active） |

---

## 1. 一句话目标

在不动模型质量的前提下，把 **16K 上下文的 decode 从 52.2 tok/s 提到 ≥110 tok/s（2.1×）**，128K 上下文 ≥70 tok/s。
**不以 prefill 为主 KPI**（理由见 §3.2）。

---

## 2. 现状基线（实测，不可再争议）

| 指标 | 实测值 | 条件 |
|---|---|---|
| prefill | **1125.6 tok/s** | 16K prompt |
| decode | **52.2 tok/s** | 16K 上下文 |
| 量化档位 | **未记录** | ← W0 必须补齐 |
| 切分方式 | 未记录 | ← W0 必须补齐 |
| 上下文 / slot | — | ← W0 必须补齐 |

### 2.1 环境事实（已探明）

- 主机 `192.168.50.127`：Debian 13，SSH 22 开放；445/5985/8090 关闭。
- **8080 端口是生产服务**，不可干扰：
  ```
  {"status":"ok","max_context":524288,"model":"qwen3.8-flash-next-iq2_xs",
   "service":"strata","loaded":true,"total_slots":1}
  ```
- 该服务 `total_slots=1`，且 512K 上下文的 KV 常驻显存 → **与新引擎抢 VRAM 与热预算**。

---

## 3. 差距分析 —— 这份任务书最重要的一节

### 3.1 decode：已经贴着"朴素内核"的天花板

社区实测 P100 上 `mul_mat_vec_q` 占 decode 时间 **92.4%**，每权重 **9.25 条 SASS**，带宽只用到 **27%（165.8/607 GB/s）**——P100 的 decode 是**指令发射受限**，不是带宽受限。

按 16K 上下文、每 token 必经字节数反推：

| 量化 | 每 token 必经 | 165.8 GB/s 下上界 | 相对实测 52.2 |
|---|---|---|---|
| Q6_K | 3090 MB | **53.7 tok/s** | **97%（已饱和）** |
| Q5_K | 2652 MB | 62.5 tok/s | 84% |
| Q4_K | 2126 MB | 78.0 tok/s | 67% |

**结论：当前部署没有任何"调参空间"。** 放 置、切分、KV 位置这些层面的余量最多 0~30%，而天花板本身就在 54–78 之间。
唯一的杠杆是**每权重指令数**：9.25 → <5 能把有效带宽推到 300 GB/s，→ <3 能到 400+ GB/s。

| 有效带宽 | 16K decode | 128K decode |
|---|---|---|
| 165.8（现状） | 60 | 42 |
| **300（W1 门槛）** | **110** | 76 |
| 400（W4 目标） | 144 | 101 |
| 550 | 198 | 139 |

**W1 门槛 ≥300 GB/s 与验收线 110 tok/s 是同一件事**，不是两个指标。

### 3.2 prefill：性质完全不同，不设为主 KPI

16K prompt ≈ 127.4 TFLOP，三卡有效算力约 19 TFLOPS → 上界 2444 tok/s。实测 1125.6 = **46%**。

prefill 缺的是**算力**（P100 无 tensor core，fp16 峰值 18.7 TFLOPS 就是顶），不是指令效率。46% 已经是无 TC 下 GEMM 的常见水平，继续优化收益有限且与 decode 抢工期。
**处置：prefill 只做"不退化"约束（≥1100 tok/s），不作为验收线。**

---

## 4. 验收标准

| 等级 | 指标 | 值 |
|---|---|---|
| **必须** | 16K decode | ≥110 tok/s |
| **必须** | 128K decode | ≥90 tok/s <br/>*（2026-11-26 由签发人从 70 上调；留痕见 `STATE.md` §9）* |
| **必须** | 128K perplexity 相对基线偏差 | <0.02% |
| **必须** | prefill 16K | ≥1100 tok/s（不退化） |
| **必须** | 256K 上下文可用 | 不 OOM，可完成一次生成 |
| 期望 | 16K decode | ≥140 tok/s |
| 理想 | 16K decode | ≥180 tok/s |
| 明确不做 | prefill 优化、多模态、多 slot 并发、量化精度再压 | —— |

---

## 5. 组织与运行机制（Super-agent 五模块）

| 模块 | 在本项目里的实现 |
|---|---|
| **Router** | 单一调度者。持有 `STATE.md`，只做分派/裁决/改门槛。**不亲自跑基准、不直接写内核。** |
| **Worker** | 每工单一独立上下文，产出物落盘后只回报结论。全工具，禁跨工单改产物。 |
| **Trigger** | 基准完成 / 回归失败 / 阈值越界 / GPU 降频 → 开下一张工单。无自动化时为人工触发，但**判定必须由脚本给出**。 |
| **存算分离** | 权重、perf trace、bench 原始输出全部留盘（`bench/results/`、`logs/`）。**上下文只放结论与数字。** |
| **Watchdog** | `bench/harness.py` 内置：采样 SM 时钟与温度，降频 >15% 或 >80°C 即判 `INVALID` 并拒绝入库。 |

**两级过滤**：一级由脚本按 `bench/gates.yaml` 判 PASS/FAIL/INVALID；只有 `FAIL` 或 `INVALID` 才升级到模型分析。正常通过时 Router 只读一行结论。

**观察模式先行**：前两张工单（W0/W1）Worker 只允许**测量与出方案**，不允许改 `engine/` 下的代码。W1 达标后才开放写权限。

> **可执行细则见 `SUPERAGENT-OPS.md`**：Router 裁决规则、Worker 上下文契约（9 字段/6 段回报）、Trigger 两级过滤、存算分离三区、Watchdog 归属、权限阶梯、失败升级路径。
> 本表只是"谁对应谁"，OPS 才是"什么情况下必须停"。

---

## 6. 工单

| 工单 | 触发 | 内容 | 产出物 | 门 |
|---|---|---|---|---|
| **W0** 环境取证 | 立项 | 补齐基线元数据（量化/切分/ctx）；`nvidia-smi topo -m`；两卡是 `SYS` 还是 `PHB`；`-sm layer` vs `-sm tensor` 各跑一遍；nsight 复核 effective BW 是否也 ~166 GB/s | `bench/W0-baseline.csv` | 无硬门，但决定 W2 形态 |
| **W1** GEMV 微基准 | W0 完成 | Q5_K GEMV（2048×512，单 expert gate_proj，batch=1），测有效 GB/s + `cuobjdump -sass` 数每权重指令 | `bench/W1-gemv.md`、`bench/sass_count.sh` | **≥300 GB/s** |
| **W2** 正确性骨架 | W1 通过 | 两卡 `pipe` 层切分，Q4/Q5，不融合不优化 | 可出 token 的最小引擎 + `bench/W2-parity.txt` | temp=0 下 512 token 全等 |
| **W3** 长上下文 | W2 通过 | int8 KV；10 层 full-attn 的 tiled online-softmax（FA1 风格）；deltanet 状态迁移 | `bench/W3-ppl.txt` | 128K ppl 差 <0.02% |
| **W4** 内核优化 | W3 通过 | 4.1 GEMV 正式重写 → 4.2 deltanet 融合 → 4.3 attention → 4.4 lm_head 分片 | `bench/W4-bandwidth.csv` | 16K ≥110、128K ≥70 |
| **W5** 可选件 | W4 达标后**主动**触发 | 5.1 张量切分（社区在 4 卡 MoE 上实测 layer 赢 50 vs 20，2 卡需自测交叉点）；5.2 MTP（draft=2） | A/B 数据 | 各 ≥10%，否则砍 |
| **W6** 服务化 | W4 通过 | OpenAI 兼容 server（**独立端口，默认 8091**）+ chunked prefill + prefix cache，接 DSH | 可日常使用 | 与现有 harness 对齐 |

### W1 失败的退路阶梯（开工前写死，不得事后放宽）

1. **fp16 dense + lm_head**：带宽只用 27%，有 3.7× 余量；GP100 `half2` FMA 是 int8 模拟的 4.0 倍，字节数 1.9× 但指令数砍一半以上，可能反超。
2. **放弃自研 GEMV**，改用 `Kmic-68/llama.cpp` 当底座，只做它没做的多卡非对称放置 + 服务层。目标从 2.1× 降到 1.3×，约 3 天。
3. **终止**，回去优化现有 DSH。

---

## 7. 红线（违反即回滚，不接受理由）

1. **禁止干扰 8080 上的 strata 服务**。新引擎一律独立端口（8091+）、独立 systemd unit、独立权重目录。
2. **禁止在 strata 正在服务时做性能测量**。512K KV 常驻 + 单 slot 会让 A/B 数据全面失真。测量需先申请维护窗口。
3. **禁止设 `GGML_CUDA_P2P`**。双路 P100 上实测 10.7× 回退（pp2048 357.34→33.45），且 `cudaDeviceCanAccessPeer` 会返回 true 骗人。
4. **禁止 `-ncmoe` / 专家落 DDR4**。decode 上 DDR4 是陷阱。
5. **禁止 CUDA 13**。Pascal 已移除；锁 CUDA 12.x（12.4 需 `gcc-13`）。
6. **禁止 `ARCHITECTURES="60;86"` 一次编译**。混编可能拉低 Pascal 调优，sm_60 与 sm_86 分开出 cubin。
7. **禁止 Worker 擅自改门槛**。门槛只能由 Router 在 `STATE.md` 里留痕后修改。
8. **禁止把 `bench/results/` 的原始输出读进上下文**。只读 harness 打印的一行结论。

---

## 8. 产物规范

```
orith-engine/
├── CHARTER.md          本文件
├── DESIGN.md           设计与依据（含社区实测校正）
├── TICKETS.md          工单板
├── STATE.md            外置全局状态（Router 唯一真相源）
├── bench/
│   ├── harness.py      测量框架：PASS/FAIL/INVALID + 温度/时钟采样
│   ├── gates.yaml      阈值定义（口径写死在文件里，不可口头修改）
│   ├── sass_count.sh   每权重 SASS 指令数统计
│   └── results/        YYYY-MM-DD.jsonl，追加写
├── engine/             引擎源码（W2 起）
├── weights/            量化产物（不入库）
└── logs/               perf trace、模型日志（不入库）
```

**每条测量记录必须含**：`ts / name / verdict / metrics / quant / sm_mode / ctx / gpu_before / gpu_after / duration`。
缺任一项的记录视为无效——这是为了让三个月后的对比还有意义。

---

## 9. 风险登记册

| # | 风险 | 等级 | 应对 |
|---|---|---|---|
| 1 | 量化档位未知，天花板可能在 53.7（Q6_K）也可能在 78（Q4_K） | **高** | W0 第一件事就记下来；若为 Q6_K 则 97% 饱和，必须同时评估降档 |
| 2 | 测量与 strata 抢资源 | **高** | 维护窗口 + Watchdog 判 `INVALID` |
| 3 | 指令压缩达不到 <5 instr/weight | **高** | 退路阶梯（§6），W1 只花 1–2 天 |
| 4 | 双路 P100 跨 UPI，allreduce 走 host bounce | 中 | 先做 `pipe`；张量切分留到 W5 |
| 5 | CUDA 12.8 fp16 GEMM attention 在 KV≥4096 产 NaN 并残留缓存 | 中 | 非 12.4 强制 fp32，或 `GGML_CUDA_FA_GEMM_PREC=32` |
| 6 | P100 约 60 秒热降频污染 A/B | 中 | 固定功耗 cap + 记录起始温度 |
| 7 | deltanet 状态 fp32（62 MB/token 读写） | 中 | 改 fp16 并做长上下文精度回归 |
| 8 | 256K prefill 极慢（理论 2–6.5 min） | 低 | chunked prefill + prefix cache；不列入 KPI |

---

## 10. 变更控制

- 验收线（§4）只能由任务签发人修改，且必须在 `STATE.md` 留痕（旧值 → 新值 → 理由）。
- 工单门（§6）由 Router 判定，Worker 无权自评通过。
- 退路阶梯一旦触发，**不得回退到"再调调试试"**，必须整档切换。

---

## 11. 阻塞项（需人工提供才能开工）

| # | 缺什么 | 影响 |
|---|---|---|
| 1 | **`192.168.50.127` 的 SSH 凭据**（及是否允许我直连操作） | 没有就只能人工代跑，Router 无法闭环 |
| 2 | **52.2 tok/s 那次的量化档位与 `-sm` 参数** | 天花板在 53.7~78 之间，目标值要据此校准 |
| 3 | **strata 的维护窗口约定**（能否临时停、停多久） | 决定 W0 能否产出可信基线 |
| 4 | 目标模型权重是否已在该机、放在哪个路径 | 决定 W2 能否直接开工 |

---

## 当前目标（2026-11-28 更新，权威记录见 `TARGETS-CONFIRMED.md`）

**三个【已确认可达】的目标，禁止再论证不可达：**

| # | 目标 | 当前 | 可达依据（实测） |
|---|---|---|---|
| ① | **解码 ≥100 tok/s** | 80.4 | `dn_qkv` 已 195 GB/s、`lm_head` 达 243 GB/s、MoE 专家仅 65 GB/s（2 倍空间）、`q6k_ind` R=1→4 减 40% 指令、MTP k=2 1.08–1.18× |
| ② | **预填充 ≥1500 tok/s** | 83.7 | G38：同权重 batched M=4096 = 5.19 TFLOPS = **54.5% fp32 峰值**，GEMV M=1 仅 **0.5%**；纯算力题，反算 1200–1800；**batch 必须按 BM≥128 组装** |
| ③ | **上下文 ≥512K** | 256K 已跑通 | 修掉 30 个死 KV slot 后 KV 降 1/4；512K 用 fp16 KV=5.4 GiB/卡 或 int8=2.7 GiB/卡均放得下；KV 量化已获批准 |

**判定基线（不得混用口径）**：clean（不开 `--time-account` / `ATTN_PROF`）、3 次中位数、本机噪声 ±2.8%；位等价红线 = `BARE 32 token EQUAL` + `SASS_GUARD PASS`；量化 KV 则改用 `bin/kvqual` 质量项。
