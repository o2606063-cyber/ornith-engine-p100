# 工单板 —— 按 Super-agent 结构组织

> 参照：DeepSeek Harness《Super-agent 设计探索：迈向更自主的 Agent 系统》（2026-10-31），
> 五模块 = 双层架构(Router/Worker) + 事件驱动 + 面向人的交互 + 存算分离 + Watchdog。
> 原型：`dsh-superagent-prototype`（MIT，研究原型，非正式产品）。

---

## 0. 为什么这个项目需要这套结构

这个项目的产物不是代码，是**测量**：几十次长跑基准、logit 对拍、内核 profile、A/B 对比。
这些如果全塞进一个会话，一天内就会撞穿 128K —— 而这恰好是现有 DSH 的老病。

所以这里的核心不是"用一个 Agent 编排另一个 Agent"，而是三条硬约束：

1. **上下文只放结论**，原始日志/权重/trace 全落盘（存算分离）
2. **每个工单一个隔离 Worker**，互不污染（Worker 层）
3. **人的注意力只花在两处**：定规则、做裁决（Router 层）

---

## 1. 角色定义

| 角色 | 职责 | 禁止 |
|---|---|---|
| **Router**（本会话） | 分派工单、维护全局状态（当前基线 / S1 带宽数 / 已证伪的假设）、裁决是否进入下一阶段 | 不亲自跑 benchmark；不直接改内核代码 |
| **Worker Wn** | 在独立 workspace 执行单一工单，产出物落盘后回报一段结论 | 不跨工单改别人的产物；不擅自进入下一阶段 |
| **Trigger** | 事件源：基准完成 / 回归失败 / GPU 告警 / 阈值越界 | —— |
| **Watchdog**（独立进程） | 盯长跑：卡死、掉卡、热降频；超时强制 kill 并把该次测量标为作废 | 不能读模型权重，只读状态 |

**全局状态（Router 唯一持有，必须随时可答）**
- 基线：8K/64K/128K 的 prefill/decode 实测值，`-sm layer` 与 `-sm tensor` 各一组
- 关键假设是否成立：每权重 SASS 指令数（当前 9.25 是社区值，需在自机复核）
- 已证伪清单：不设 `GGML_CUDA_P2P`、不用 `-ncmoe`、MTP 在 A3B 上未经证实

---

## 2. 工单

### W0 · 环境取证（人触发）

| 项 | 内容 |
|---|---|
| 输入 | 192.168.1.179 |
| 动作 | `nvidia-smi topo -m`；`p2pBandwidthLatencyTest`；编 `Kmic-68/llama.cpp`；现成 GGUF 跑 8K/64K/128K × `-sm layer`/`-sm tensor` |
| 产出物 | `bench/W0-baseline.csv`（含每次的起始温度、功耗 cap）+ 一段结论 |
| 门 | 无硬门。但拓扑是 `SYS` 还是 `PHB`、哪个 `-sm` 赢，直接决定 W2 的形态 |
| 失败 | 无 |

### W1 · 微基准 —— **唯一硬闸门**（W0 完成触发）

| 项 | 内容 |
|---|---|
| 输入 | P100 单卡 |
| 动作 | 写一个 Q5_K GEMV kernel（2048×512，单 expert gate_proj，batch=1），测有效 GB/s；`cuobjdump -sass` 数每权重指令数 |
| 产出物 | `bench/W1-gemv.md`：GB/s / instr-per-weight / 与 165.8 GB/s 基线的比值 |
| 门 | **有效带宽 ≥300 GB/s**（或每权重指令 ≤5） |
| 失败 | 走退路阶梯，见 §3 |

### W2 · 正确性骨架（W1 通过触发）

| 项 | 内容 |
|---|---|
| 动作 | 两卡 `pipe` 层切分，Q4/Q5，GEMV 用 W1 版本，不融合、不优化 |
| 产出物 | 能出 token 的最小引擎 + `bench/W2-parity.txt`（与 GGUF 基线的逐 token 对拍） |
| 门 | temp=0 下 512 token **全等**；top-5 logits 一致 |
| 失败 | 优先查 `partial_rotary_factor=0.25`（只转 64 维）、mrope `[11,11,10]` 三区间、`attn_output_gate` |

### W3 · 长上下文（W2 通过触发）

| 项 | 内容 |
|---|---|
| 动作 | int8 KV；10 层 full-attn 的 tiled online-softmax（FA1 风格，sm_60）；deltanet 状态迁移 |
| 产出物 | 128K/256K 可用 + `bench/W3-ppl.txt` |
| 门 | 128K perplexity 与基线差 **<0.02%** |
| 失败 | 优先查 CUDA 12.8 fp16 GEMM attention NaN（KV ≥4096 才触发，NaN 会残留缓存） |

### W4 · 性能主战场（W3 通过触发）

按 ROI 串行，每个子项单独测、单独回滚：

| 子项 | 目标 | 回滚条件 |
|---|---|---|
| 4.1 GEMV 正式重写 | 有效带宽 ≥400 GB/s | 任一层 logits 漂移超阈 |
| 4.2 deltanet 融合 | 30 层部分耗时 −40% | 长上下文精度退化 |
| 4.3 attention | 10 层占比下降 | —— |
| 4.4 lm_head 分片 | 540MB → 两卡各半 | top-k 结果不一致 |

门：128K **≥90 tok/s**

### W5 · 可选件（W4 达标后**主动**触发，不必排进计划）

| 项 | 内容 |
|---|---|
| 5.1 张量切分 | 只在 W4 完成后测；社区在 4 卡 MoE 上实测 layer 赢（50 vs 20），2 卡需自测交叉点 |
| 5.2 MTP 投机解码 | draft=2；**kill 条件：端到端 <10% 提升就砍**（社区在 A3B 上实测更慢） |

### W6 · 服务化

OpenAI 兼容 server + chunked prefill + prefix cache，接进 DSH。

---

## 3. W1 失败的退路阶梯（不是直接放弃）

1. **改 fp16 dense + lm_head**：带宽只用 27%，有 3.7× 余量；GP100 的 `half2` FMA 是 int8 模拟的 4.0 倍，字节数 1.9× 但指令数砍一半以上，可能反超
2. **放弃自研 GEMV**，改用 Kmic fork 当底座，只做它没做的多卡非对称放置 + 服务层。收益从 2.5× 缩到 1.3×，约 3 天可上线
3. **放弃这条线**，回去优化现有 DSH

阶梯必须写死在开工前，否则会在 S1 失败时给自己找理由。

---

## 4. 三条护栏

1. **先观察后执行**：新 Worker 默认只出方案不写文件，Router 审完才给写权限；权限逐级给（W1 达标才给 W4 写内核）。
2. **沙箱**：原型文档明确 Worker 以本机用户权限运行，建议放 VM / 独立账号。**禁止让 Worker 直接跑在 192.168.1.179 的生产面上**——那台在跑 DSH、Caddy、Strata，一个跑飞的 benchmark 能拖死它。基准跑在独立账号 + 限功耗 + cgroup 里。
3. **Watchdog**：P100 约 60 秒热降频，会静默污染 A/B。所有对比必须记录起始温度与功耗 cap，Watchdog 发现降频即把该次测量标废。

---

## 5. 这套结构**不**解决什么

- **不压缩墙钟时间**。W1→W2→W3→W4 是强串行依赖链，多开 Worker 只隔离上下文，不产生并行加速。
- 官方自测（300 条消息 / 20 工单，一半 12.4 min、95% 15.7 min）是合成负载下的调度效率，不能当工程加速比。
- 真实收益只有两处：长跑期间人能脱手；三个月后每个工单的产出物和验收数据还在，不用重跑。

---

## 6. W0 派单契约（SUPERAGENT-OPS §2 九字段，缺一项不派发）

> 派发前提：`strata-iq2xs` 已由**人工**停掉（Router 无 sudo，且 unit 是 `Restart=on-failure`，kill 会被拉起）。
> Worker 不得试图停/起它。

```
【工单号】W0-A split-mode 对跑

【一句话目标】用 llama-bench 把 ornith-q4.gguf 在 2×P100 上跑出 9 组数字
              （layer/row/tensor × 深度 0/16384/131072），交出对照表。

【输入（只给路径，不给内容）】
  模型     /home/yu/models/ornith35b/ornith-q4.gguf      # Q4_K, 4.890 bpw, 20.212 GiB
  基准器   /home/yu/src/llama.cpp/build-multi/bin/llama-bench
  执行器   bench/w0_run.sh          # 部署在目标机 /home/yu/orith-bench/w0/w0_run.sh
  入口     bench/bench.sh           # 同步 harness → 远端跑 → 拉回记录
  判据     bench/gates.yaml  →  w0_split_sweep

【产出物（精确路径）】
  bench/results/<今日>.jsonl        9 条记录（含 gpu_before/after、samples、thermal）
  bench/W0-sweep-summary.md         9 行对照表：sm / depth / pp512 / tg128 / verdict
  bench/results/raw/<今日>/*.log    原始输出（自动落盘并拉回，不要搬动）

【验收门（数字）】
  每组必须 PASS：tg128 >= 15.0 tok/s 且 pp512 >= 300.0 tok/s
  这两条只是"跑错配置"的保险丝，不是性能门。
  任一组 INVALID（降频 >15% / >80°C / 超时 / PREFLIGHT_FAIL）→ 立即停止并回报，
  **不要自行重跑**；INVALID 不消耗重跑配额，FAIL 才消耗。
  真正的裁决（哪档切分赢）由 Router 做，Worker 不自评。

【禁止事项】
  ✗ 碰 8080 上的 strata（含 systemctl start / stop / kill，一律不许）
  ✗ 改 bench/gates.yaml 或任何门槛
  ✗ 设 GGML_CUDA_P2P、用 -ncmoe、把专家放 DDR4
  ✗ 用 GPU0（RTX3050）；CUDA_VISIBLE_DEVICES 固定 1,2（w0_run.sh 已写死）
  ✗ 编译任何东西、改 engine/ 下任何文件（W0 无写码权，见 OPS §6）
  ✗ 自己拼 ssh/scp 命令绕过 bench/bench.sh（本机 bash 是 WSL，会踩 ssh 配置坑）
  ✗ 读其他工单的日志、读 bench/results/*.jsonl 的历史记录
  ✗ 为了"跑通"而调整参数后不报告

【可用工具与权限】
  bash bench/bench.sh（唯一入口；内部用 Windows ssh.exe/scp.exe）
  可写：bench/results/、bench/W0-*
  可读：本工单自己的 bench/results/raw/<今日>/*.log（只 grep 表格那两行）

【时间预算】25 分钟（9 组 × ~90 s，首次加载 ~30 s）
  超 2× 即停并回报卡点，不许"再给一点时间"。

【回报字段（固定 6 段，≤500 字，不贴代码、不贴日志）】
  1. 完成了什么（对照上述目标）
  2. 产出物路径 + 条数
  3. 关键数字：9 组的 (sm, depth, pp512, tg128)
  4. 与门的比较（自评，不作为通过依据）
  5. 需 Router 裁决的取舍（≤3 条）
  6. 若失败：卡在哪一步 + 下一步建议
```

**Router 收到回报后做什么**（不读原始 jsonl）：见 OPS §1 裁决规则表；把 `-sm` 谁赢写进 `STATE.md` §4，据此定 W2 形态。

**派发命令模板**（Worker 逐组执行，每组一条）：
```bash
bash bench/bench.sh w0_split_sweep \
     "bash /home/yu/orith-bench/w0/w0_run.sh <layer|row|tensor> <0|16384|131072>" --timeout 900
```

