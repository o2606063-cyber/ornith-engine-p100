# W0 环境取证 · 结论

采集时间：2026-11-26 20:14–20:20 (+08:00)　方式：**纯只读**（未启动任何模型、未触碰 8080）
原始证据：`logs/W0-recon-2026-11-26.txt`　数据表：`bench/W0-baseline.csv`

> 状态：W0 **部分完成**。可只读取证的部分全部拿到；需要 GPU 空闲的两项（`-sm layer/row` 对跑、nsight 复核）**被 strata 阻塞**。
> 未做任何性能测量——红线 §7.2 仍然有效。

---

## 1. 一句话

量化档位不是 Q6_K，是 **Q4_K（4.890 bpw）**；两卡是 **PHB 且走 PCH x4**，不是 UPI；
而"decode 已贴着天花板、没有调参空间"这个核心判断**不成立**——单流 decode 只跑出 ~102 GB/s，同一台机器两路并发时聚合能到 **~172 GB/s**。瓶颈是 batch=1 的并行度，不是每权重指令数单独一项。

---

## 2. 补齐了 CHARTER §2 的三个空格

| 项 | 实测 | 证据 |
|---|---|---|
| **量化档位** | **Q4_K_M 级别：file_type=15，Q4_K 75.35% + Q6_K 24.23%，4.890 bpw，20.212 GiB** | `tools/gguf_meta.py` 解析 GGUF 头 |
| **切分方式** | **`-sm layer`（默认）**——`start.sh` 从头到尾**没有传过 `-sm`** | `/home/yu/ornith/start.sh` |
| **上下文 / slot** | `-c 65536 -np 2` → **32768 token/slot，共 65536**。**不是 16K** | `/home/yu/ornith/logs/llama.log` L28 |

完整基线命令行（已恢复，可直接复跑）：

```
CUDA_VISIBLE_DEVICES=1,2 llama-server \
  -m /home/yu/models/ornith35b/ornith-q4.gguf -c 65536 -np 2 -ngl 99 \
  -t 8 -b 8192 -ub 1024 --cont-batching --port 8106
```

二进制：`/home/yu/src/llama.cpp/build-multi/bin/llama-server`（0.4.1-dev，gcc 14.2.0）

---

## 3. 硬件事实（CHARTER 里没有的）

| 项 | 实测 | 影响 |
|---|---|---|
| 拓扑 | **三个 GPU 两两 PHB**；`NUMA nodes=1`；CPU = i5-12600KF 单路 16 线程 | **单路，不存在 UPI**。CHARTER 风险 #4「双路 P100 跨 UPI」前提错误 |
| **PCIe 链路** | **两张 P100 都是 Gen3 ×4（上限 ×16）**，都挂在 PCH root port（`00:1c.x`）下 | Gen3×4 = 3.94 GB/s 理论。P2P 10.7× 回退终于有了解释。任何跨卡通信都要过 DMI |
| 显存峰值带宽 | P100 HBM2 715 MHz × 4096-bit × 2 = **732 GB/s** | CHARTER 用的 607 GB/s 对不上任何 P100 SKU（12G 版是 549） |
| 驱动 / CUDA | 580.196.07 / `/usr/local/cuda-12.9` | 满足红线 #5（锁 12.x）。但风险 #5 的 12.8 fp16-FA NaN 在 12.9 上仍需验证 |
| 功耗/温度 | 两卡 P0 1189 MHz / 1328 MHz 上限，55–56 °C，`hw_thermal_slowdown=Not Active` | 当前无降频 |

---

## 4. 定量重算：每 token 到底要读多少字节（这是全篇的基石）

按真实张量布局算，不用经验值（`tools/gguf_meta.py`）：

| 组成 | 字节 |
|---|---|
| 路由专家（256 选 8）**活跃切片** | 0.568 GiB |
| 稠密部分（attention / shared expert / output 等）**全读** | 1.272 GiB |
| **合计每 token 必经** | **1.840 GiB = 1.976 GB** |
| int8 KV @16K | 0.164 GB（10 层 × K+V × 2 head × 256 × 1 B） |
| int8 KV @128K | 1.310 GB |

（`token_embd` 只做 gather 不计；blk.40 是 MTP/nextn 头，decode 不走，0.509 GiB 不计）

**据此重算验收线需要多少有效带宽**：

| 目标 | 每 token 字节 | 需要的有效带宽 |
|---|---|---|
| 16K ≥110 tok/s（必须） | 2.14 GB | **≥235 GB/s** |
| 128K ≥70 tok/s（必须） | 3.29 GB | **≥230 GB/s** |
| 16K ≥140（期望） | 2.14 GB | 300 GB/s |
| 16K ≥180（理想） | 2.14 GB | 385 GB/s |

→ CHARTER 把"300 GB/s ⇔ 110 tok/s"绑成同一件事，**是因为字节数用错了**（它按 Q5_K 2652 MB 算，实际 Q4_K 是 1976 MB）。真实关系是：**235 GB/s 就够必须线，300 GB/s 对应期望线 140**。W1 的门槛本身不用改，但它的含义要改。

---

## 5. 最重要的发现：双卡在 decode 上没买到带宽，只买到容量

从盘上真实日志反推有效带宽（`/home/yu/ornith/logs/llama.log`）：

| 场景 | ctx | decode | 反推有效带宽 |
|---|---|---|---|
| **单流**（task 0） | ~1.09K | **51.75** tok/s | **102 GB/s** |
| **双流并发**（task 82/83，每路） | ~2.1K | **43.52** tok/s | 86 GB/s/路 |
| **双流并发聚合** | ~2.1K | **87.0** tok/s | **172 GB/s** |

**结论：这张卡在 batch=1 时只能跑出 ~102 GB/s，但两路并发就能到 ~172 GB/s——已经和社区实测的 165.8 GB/s 同量级。**

也就是说：
- 机器带宽没坏，**是 batch=1 时并行度不够**（每个 expert 的 GEMV 太小，塞不满 SM）。
- `-sm layer` 下，一个 token 必须串行穿过两卡：耗时 = 卡A字节/BW + 卡B字节/BW。**第二张卡对单流 decode 的带宽贡献是 0**，只贡献容量。
- 所以"双 P100 只有 166 GB/s 可用"是切分方式造成的，**不是硬件上限**。

推论：**`-sm row`（tensor）是唯一能立刻让单流 decode 用上第二张卡的开关**，理论上界 ~2×。
算一下它的通信代价（Gen3×4，host bounce，不用 P2P）：每层 2 次 allreduce × 隐藏维 2048 × fp16 = 4 KB，40 层 = **320 KB/token**；按 ~3 GB/s 走 ≈ **0.1 ms**，占 19 ms 的 0.5%。**x4 链路不会杀死 row split。**

这正是 CHARTER §3.1"没有调参空间"漏掉的那一格。

---

## 6. 与 CHARTER 的偏差清单（建议修订，我不擅自改）

| # | CHARTER 写的 | 实测 | 处置建议 |
|---|---|---|---|
| 1 | §2 decode **52.2 tok/s @16K** | 盘上无 16K 记录。最接近的是 **51.75 @1.09K**、**43.52 @2.1K** | 16K 真值必然 **低于** 52.2。基线要重测 |
| 2 | §2 prefill **1125.6 tok/s** | 盘上最高 **585 tok/s @1K**、427 @1.5K、355 @12K | 1125.6 无出处，**不可作为"不退化"基准** |
| 3 | §2 量化档位"未记录，可能是 Q6_K" | **Q4_K，4.890 bpw** | 风险 #1 解除：天花板不是 53.7，是 78（按 165.8 GB/s 口径） |
| 4 | §3.1 "165.8 GB/s 是硬件上限" | 是**单流**上限；**聚合已达 172** | 天花板表要增列"单流/BW 并行度"一维 |
| 5 | 风险 #4「双路 P100 跨 UPI」 | **单路 CPU，PHB，且两张 P100 各只有 ×4** | 改成"PCH x4 链路" |
| 6 | 300 GB/s ⇔ 110 tok/s | 235 GB/s ⇔ 110；300 ⇔ 140 | 门槛数值不动，含义改 |
| 7 | 隐含 607 GB/s 为 P100 峰值 | 732 GB/s | 修正 |
| 8 | STATE §1「128K ≥90 tok/s」 vs CHARTER §4「128K ≥70」 | 不一致 | 需人工确认哪个是准 |

---

## 7. W0 还差什么（都要维护窗口）

**当前 strata-iq2xs（pid 665026）占着 7044 + 15488 + 15384 = 37.9 GB 显存，P100 各只剩 ~880 MiB；RAM 也只剩 1.3 GB。任何基准现在都跑不了。**

需要维护窗口完成的三件事（预计 40–60 分钟）：

1. `llama-bench`：`-sm layer` vs `-sm row`，pp512 / tg128 / tg@16K / tg@128K 各一遍 ← **最高 ROI，决定 W2 形态**
2. nsight 复核单流有效带宽，确认是 102 而非 165.8
3. 重测 16K / 128K 基线，替换 CHARTER §2 的两个无出处数字

复跑脚本已能复原（见 §2 命令行），`/home/yu/ornith/start.sh` 里的停服/起服顺序现成可用（它会 `systemctl stop strata-iq2xs` 并在 `stop.sh` 里恢复）。

---

## 8. 顺带查明的环境事实

- 端口占用比 CHARTER 记的多：3080（MainThread）、3081、8017、8018、**8080（strata 生产）**、8085 都在监听。**新引擎取 8091 之前要避开 8085**。
- `systemctl` 只有 `strata-iq2xs`（enabled）和 `strata-q2_0`（disabled）两个 unit；**`yu` 用户 sudo 需要密码**，所以启停 strata 目前只能由人工或已配置 polkit 的路径完成。
- 同一份 `ornith-q4.gguf` 还挂在 3050 上跑 strata（profile `ornith.json`，:8097）：12K 上下文下 decode 只有 **21.4 tok/s**——证实 CHARTER"3050 当主力是陷阱"的判断。
- `ornith-q4.gguf` 内含 blk.40（MTP/nextn 头，0.509 GiB）但 llama.cpp 报 unused → **W5 的 MTP 素材在文件里就有**，不用另找。
