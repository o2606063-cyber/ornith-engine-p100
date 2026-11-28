
# §0.5 ⚠️ 环境状态变更（2026-11-28 07:12，用户指令）

## **`strata` 生产服务已被用户授权【完全停止】，测试期间不再恢复**

```
状态：strata 进程 0 个；GPU 显存 24 / 4 / 4 MiB（全空）；prod=000
systemd unit: inactive（enabled，开机会起来，但当前不跑）
```

**⇒ 看到 `prod=000`、`8080` 无监听、GPU 空闲，是【预期状态】，不是生产故障。不要"好心"去恢复它。**

### 为什么改（用户问"有没有必要每次恢复"，结论是没必要）
| 旧流程的成本 | 停掉后 |
|---|---|
| 每次测试 90 s 停 + 60 s 恢复 = **150 s 开销** | 0 |
| **`PPID=1` 的 strata control 守护进程中途把引擎拉起来抢 GPU**，杀掉 BARE（rc=137） | 消失 |
| 残留 `ornith-gpu2` 占显存把 strata 挡在外面（G48 那次） | 消失 |
| Worker 停完生产后失败退出，服务被晾着（G45 那次） | **不会发生 —— 它本来就该停着** |

### 🔴 关键发现：以前"自行拉起"的元凶
`strata` 有一个 **control 守护进程**（`strata.py serve --profile abl_iq2xs.json`，`PPID=1`），它管着引擎和 vision 两个子进程。
**`svc_stop.sh` 只停引擎 ⇒ control 又把引擎拉回来。** 必须停 control 那一棵树才真停住。
（systemd unit 一直是 `inactive`，所以"自行拉起"从来不是 systemd 干的。）

### 恢复方法（交付前必须做）
```bash
bash /home/yu/orith-bench/svc_restore.sh
curl -s -m 10 -o /dev/null -w 'prod=%{http_code}\n' http://127.0.0.1:8080/v1/models   # 必须 200
```
**⇒ 交付给用户前，必须恢复并核实 200。这是交付清单的一项。**

### 派单纪律变更
**测试窗口不再需要 `svc_stop.sh` / `svc_restore.sh`**；GPU 一直可用。
但仍需：
- 清理按 PID（`nvidia-smi --query-compute-apps=pid`），**绝不 `pkill -f ornith-gpu2`**
- 每个测试跑完清掉自己的残留进程（否则下一个 Worker 会撞上）

<!-- ============================================================
     ⚠️ 本文件第 57–2311 行（§1–§18 的历史章节）曾发生【双重编码损坏】:
        UTF-8 文本被当作 GBK 解码后又存成 UTF-8，2026-11-28 16:5x 发现。
     已做尽力恢复（gb18030 逆变换）:
        ·  94 行【完美】还原
        · 1074 行【部分】还原，每行丢 1–2 个字节
     恢复结果里，凡出现【?】的位置 = 一个不可恢复的字节。
     ★ 因此:第 57–2311 行里,任何【紧邻 ? 的数字、md5、路径】在使用前必须重新核实,
       不要直接引用。例:原文 "KV≥4096" 已被恢复成 "KV?096"（丢了 "≥4"）。
     ★ 第 1–56 行（§0 锚点/三目标）与 §19 之后（G10 起的实测记录）本来就是干净的。
     原始损坏文件保留在 STATE.md.bak-preEncfix,勿删。
     ============================================================ -->

---
# §0 锚点（每次会话开始必读；权威记录见 `TARGETS-CONFIRMED.md`）

## 三个【已确认可达】的目标 —— 禁止再论证不可达

| # | 目标 | 当前 | 可达依据（实测） |
|---|---|---|---|
| ① | **解码 ≥100 tok/s** | 80.4 | `dn_qkv` 已 195 GB/s、`lm_head` 达 243 GB/s、MoE 专家仅 65 GB/s（2 倍空间）、`q6k_ind` R=1→4 可减 40% 指令、MTP k=2 1.08–1.18× |
| ② | **预填充 ≥1500 tok/s** | 83.7 | G38 实测同权重 batched M=4096 = **5.19 TFLOPS = 54.5% fp32 峰值**，而 GEMV M=1 仅 **0.5%**；纯算力题（带宽只用 0.1%），反算 1200–1800；**前提：batch 必须按 BM≥128 组装** |
| ③ | **上下文 ≥512K** | 256K（实测跑通） | 修掉 30 个死 KV slot 后 KV 降 1/4；512K 用 fp16 KV=5.4 GiB/卡 或 int8=2.7 GiB/卡均放得下；用户已批准 KV 量化 |

**使用规则**
1. 这三项是**不可再讨论的前提**。任务是"怎么做到"，不是"能不能做到"。
2. **任何文档/日志/旧结论里出现"512K 不可能"、"1500 做不到"、"100 只是理论上限"，一律作废。**
3. 本项目的"不可能"绝大多数是"还没找对做法"——已有五例被推翻：`6.2 ms 停顿`（不存在）、`13.4 ms host 墙`（实为 1.7 ms）、`head_ms 85%`（host 时钟口径）、`手写 SASS 有收益`（发射率仅 6.6–17.7%）、`512K 无解`（修 slot 后 int8 只要 2.7 GiB/卡）。

**四个写入位置（冗余）**：`TARGETS-CONFIRMED.md`、本文件 §0、`CHARTER.md`、目标机 `/home/yu/orith-bench/TARGETS-CONFIRMED.md`；另在 goal objective 与定时反思 prompt 里各一份。

---# STATE —?外置全局状（Router 唸真相源）

> 盚：会话撞穿上下文也能无损绷。新会话叜读这丢?+ `TICKETS.md`，不必历史对话?> 规则：只?*结与数?*，不写过程原始输出一律留盘，跾写在「产物列?> 朢近更新：2026-11-26 20:55 —?**W0 结**? 组实测完成，生产已恢复）

---

## 1. 椤圭洰瀹氫箟

Ornith-1.5-35B-A3B（arch `qwen35moe`?4.66B / ~3.2B active）在 RTX3050 8G + 2×P100-16G + 32G DDR4 上自研特化推理引擎?验收线 CHARTER §4?28K 已于 2026-11-26 上调??0）?
## 2. 已确证（带来源，不要再重新推导）

| # | 浜嬪疄 | 鏉ユ簮 |
|---|---|---|
| 1 | 模型 41 层（blk.0?9 有效 + blk.40 ?MTP/nextn 头），KV ?10 层? KV-head × head_dim 256 | gguf_meta.py |
| 2 | 绾挎€ф敞鎰忓姏鐘舵€佷笉闅?ctx 澧為暱 | config.json |
| 3 | P100 decode ?*指令发射受限**，非带受限（社区?9.25 SASS/权重、单流带?27%?| qr0n/p100-llama-cpp |
| 4 | 双路 P100 弢 P2P ?**10.7× 回**；本?Gen3×4 链路昅物理原因 | 同上 + lspci |
| 5 | sm_60 鏃?`__dp4a`锛沗half2` FMA 15.80 vs 妯℃嫙 byte dot 3.95 TOP/s | 鍚屼笂 |
| 6 | CUDA 13 宸茬Щ闄?Pascal | 鍚屼笂 |
| 7 | CUDA 12.8 + fp16 GEMM attention ?KV?096 后产 NaN | 同上?2.9 未证） |
| 8 | 量化 = **Q4_K?.890 bpw**（Q4_K 75.35 / Q6_K 24.23 / F32 0.42），20.212 GiB | `tools/gguf_meta.py` |
| 9 | **姣?token 蹇呯粡鏉冮噸 = 1.840 GiB = 1.976 GB**锛堜笓瀹舵椿璺冨垏鐗?0.568 + 绋犲瘑 1.272锛?| 鍚屼笂 |
| 10 | int8 KV?6K = 0.164 GB?28K = 1.310 GB ??token 合 2.140 / 3.286 GB | 同上 |
| 11 | **拓扑 = 三卡两两 PHB，单?i5-12600KF ?NUMA，无 UPI** | topo -m + lscpu |
| 12 | **两张 P100 ?Gen3 ×4（上限?6），?PCH root port**；峰值带?732 GB/s | nvidia-smi -q + lspci |
| 13 | **`-sm tensor` 全档朢?*；`-sm row` ?build 不可甼加载即失败） | W0-A 实测 |
| 14 | 有效带随上下文升高?6K ?111?15 GB/s?28K ?137?58 GB/s | ?#9/#10 与实测反?|
| 15 | **层构成：30 ?delta-net 线注意力 + 10 层全注意?+ 1 ?MTP**。全注意力层?= 3,7,11,15,19,23,27,31,35,39；其?30 层是 `ssm_*`（inner_size 4096, state_size 128, group_count 16, time_step_rank 32, conv_kernel 4?| `tools/arch_inventory.py` |
| 16 | **每层都有 MoE**?56 ?8，expert_ff=512，共亸?ff=512，`ffn_gate_inp[2048?56]` F32 + `ffn_gate_inp_shexp[2048]` F32 | 同上 |
| 17 | **rope 叽 64 ?*（`rope.dimension_count=64`，即 hidden 2048 ?1/32），mrope 三 `[11,11,10,0]`，freq_base=1e7；全注意力层?per-head qk-norm `[256]` | 同上 |
| 18 | 全注意力?`attn_q[2048?192]`、`attn_output[4096?048]`；线性层 `attn_qkv[2048?192]` + `attn_gate[2048?096]` + `ssm_out[4096?048]`?192 的拆分（q+输出?vs q+k?*尚待**， `docs/design/01-compute-graph.md` | 同上 |


## 3. 已证伪（不要再尝试）

- 弢 `GGML_CUDA_P2P` —?双路必慢（本?PCH ×4，只会更糟）
- `-ncmoe` / 专?DDR4 —?decode 昙?- 3050 当主力承?dense 权重 —?12K ctx ?decode ?21.4 tok/s（`profiles/ornith-engine.log`?- 双架构一次编译（`ARCHITECTURES="60;86"`?- ?MTP 当保?1.5× —??blk.40 头就在权重里，W5 叛接测
- **"切分方式能单流 decode 翻?** —?W0-A 实测证伪：`tensor` ?`layer` ?16K ?+4.2%?3.92 vs 51.76），128K +15.5%，短上下?+1.1%?*不是 2×?* 原因?batch=1 ?MoE GEMV 已是指令发射受限，切丢刢叇少每卡工作量，同步开锢吃掉收益?- **"`-sm row` ?** —??build `failed to load model`，与 depth 无关，判不可?- **"prefill 1125.6 tok/s 无出处所以是错的"**（我臷上一轚判断?*过度**）??§6.4，口径不同，否定也未袯?
## 4. 未证假设（当前朢大险）

| 假 | 验证方式 | 门 | 状?|
|---|---|---|---|
| **每权?SASS 指令叻 9.25 压到 <5** | W1 徟?| 有效带 ?00 GB/s | **朵 —?现在它是唸的杠?* |
| 16K 霢?235 GB/s（实?115，差 **2.04×**）→ 指令数须减半 | W1 + W4 | ?10 tok/s | 推算 |
| 128K 霢?296 GB/s（实?158，差 **1.88×**）→ 同上 | W4 | ?0 tok/s | 推算 |
| fp16 dense 昐反超 Q4/Q5 | W1 失败后的逢?1 | —?| 待定 |
| charter ?prefill 1125.6 昐可 | 补一?`-p 16384 -n 0 -d 0` | —?| 朵（需窗口，约 1 min?|

## 5. 宸ュ崟鐘舵€?
| 宸ュ崟 | 鐘舵€?| 浜х墿 |
|---|---|---|
| W0 取证 | **?完成?026-11-26?* | `bench/W0-baseline.csv`、`bench/W0-findings.md`、`bench/W0-sweep-summary.md`、`logs/W0-recon-2026-11-26.txt` |
| W1 GEMV 徟?| **?通过?026-11-26 21:52?06.0 GB/s vs ?300?* | `bench/micro/W1-sass.md`、`W1-runbook.md` |
| W2 正确性?| **叼?*（前罷清） | `bench/W2-parity.txt` |
| W3 长上下文 | 阻?W2 | `bench/W3-ppl.txt` |
| W4 内核优化 | 阻?W3 | `bench/W4-bandwidth.csv` |
| W5 叢件 | 达标后主动触?| —?|
| W6 鏈嶅姟鍖?| 鈥斺€?| 鈥斺€?|

## 6. 当前基线（W0-A 实测?026-11-26 20:33?0:45，维护窗口内?
参数：`-ngl 99 -t 8 -n 128`，`-p 512`?28K ?`-p 0`），CUDA_VISIBLE_DEVICES=1,2

| 切分 | depth | prefill (pp512) | decode (tg128) | 有效带宽 |
|---|---:|---:|---:|---:|
| layer | 0 | 456.80 | 53.84 | 106.4 GB/s |
| layer | 16K | 363.66 | 51.76 | 110.8 GB/s |
| layer | 128K | n/a | 41.56 | 136.6 GB/s |
| **tensor** | 0 | **576.87** | **54.42** | 107.5 GB/s |
| **tensor** | 16K | **489.42** | **53.92** | 115.4 GB/s |
| **tensor** | 128K | n/a | **47.99** | 157.7 GB/s |
| row | 浠绘剰 | 鍔犺浇澶辫触 | 鍔犺浇澶辫触 | 鈥斺€?|

**裁决：W2 起统丢?`-sm tensor`?* 依据：decode 全档不劣?0.6/+2.1/+6.4），prefill 全面更优?26%/+35%），且长上下文衰减更缓（0?28K ?12%，layer ?23%）?
### 6.1 涓庨獙鏀剁嚎鐨勭湡瀹炲樊璺?
| 盠 | 霢要有效带?| 当前朢好（tensor?| 倍数 |
|---|---:|---:|---:|
| 16K 鈮?10 tok/s | 235 GB/s | 115.4 | **2.04脳** |
| 128K 鈮?0 tok/s | 296 GB/s | 157.7 | **1.88脳** |

?**切分已成定局，剩下的必须?每权重指令数"?* CHARTER §3.1 的核心判於唸杠杆昌令数?*成立**；W1 ??00 GB/s 门方向正确?
### 6.2 CHARTER 搂2 鏃у熀绾跨殑澶勭疆

| CHARTER 写的 | W0 实测 | 结论 |
|---|---|---|
| decode 52.2 @16K | **51.76**（layer? 53.92（tensor?| **基本准确**。我上一"上下文标注错询真值必低于 52.2"—?*这条我错了**，实?16K ?51.8 |
| prefill 1125.6 | ?§6.4 | **口径不同，未定** |

### 6.3 事实（已探明?
- `192.168.50.127` Debian 13（kernel 6.12）；Router 叅?`ssh debian-ip`（用?`yu`?- **`yu` ?sudo**（唯丢 NOPASSWD ?`/usr/local/bin/fakedesk-priv`，白名单叜 smartctl/rapl/argb ?`restart-strata`?*另一?* unit `strata-q2_0`?- **polkit `manage-units` 对本会话 `pkcheck rc=2`（需认证），?yu 会话内无 polkit 代理** ?`systemctl` ?Router 不可?- **?strata 进程属主?`yu`**：`kill -TERM <MainPID>` 叼雅停机（实测 6 s，`Result=success`、`NRestarts=0`，systemd **不会**拉起，因 `Restart=on-failure` 非零逢出生效）
- 恢：以朔?`nohup strata serve --profile /home/yu/profiles/abl_iq2xs.json --host 0.0.0.0 --port 8080` 拉起（与 unit ?ExecStart 逐字相同），实测 70 s 就绪?*归位霢 root**：`pkill -f 'abl_iq2xs.json' && sudo systemctl restart strata-iq2xs`
- **当前 8080 生产跑在 systemd 之**（unit 显示 inactive），功能正常但需人工归位 ?待办
- 竏?080/3081/8017/8018/**8080**/8085 均在监听 ?新引擎避弢 8085
- 权重：`/home/yu/models/ornith35b/ornith-q4.gguf`?1.7 GB，含 MTP 头）

### 6.4 prefill 鍙ｅ緞璇存槑锛堜笉瑕佹贩娣嗭級

`pp512 @ d16384` = **?16K 上下文长度上评估 512 token 的稳?prefill 速率**?64 / 489）?CHARTER ?"prefill 1125.6 @ 16K prompt" 若是 `pp16384`（整?16K prompt 的平均），则两?*不可直接?*—长 prompt 前更便宜，平均值会高于稳?判定方法：补?`-p 16384 -n 0 -d 0`（约 1 min）?*朁之前不宣布 1125.6 昔的?*

## 7. 下一步（唸丢件）

**W2 正确性?*，但笸件事不是架，?*?406 GB/s 搿引擎并验证它还活睢**?- 徟准是稠密矩阵读；引擎?8/256 专散点 gather?*406 能保留少，昕両盚成败分水?*，不能假设?- 先做单卡、单层单 token ?expert-GEMV 落地测量（能?406 掉到多少?- 同时?*固定弢锢**：归?2.10 ms 与启?0.90 ms 至今仍是**推算值，?profile ?*。这两项现在昊 108 tok/s 推到 110+ 的唯丢剩余杠杆（ §12.9?- 权限：OPS §6「W1 达标后已生效，Worker 叆 `bench/` ?`engine/kernels/`（Router 臊批准）；`engine/` 全量写仍霢人工丢次（W3 阶?
窗口流程已固化为 `tools/svc_stop.sh` + `tools/svc_restore.sh`（纯 ASCII、带三信号校验兼?systemd ?nohup 两归属），Router 叇主开关?
## 8. 寰呬汉瑁佸喅

1. **W1 何时弢?*（需?P100 空闲；同 W0 流程，Router 叇主开关，已授权）
2. **8080 归位**：跑 `pkill -f 'abl_iq2xs.json' && sudo systemctl restart strata-iq2xs`（我做不到，霢 root?3. **CHARTER 待修?*（未擅自落地）：
   - §3.1 天花板表增列"有效带 × 切分"，并注明切分不是杠杆（已证伪?   - 风险 #4「跨 UPI」→「PCH Gen3 ×4?   - 607 GB/s ?732 GB/s
   - §2 prefill 1125.6 标注口径待确认（?§6.4?4. **W1 若失败，走?1（fp16）还昢?2（Kmic fork?*

## 8.1 ⚠️ 吁 strata 的硁法（已实测，分?systemctl 绕）

| 鍔ㄤ綔 | 鍛戒护 | 澶囨敞 |
|---|---|---|
| 鍋滄満 | `kill -TERM $(systemctl show -p MainPID --value strata-iq2xs)` | 6 s 浼橀泤閫€鍑猴紝systemd 涓嶆媺璧?|
| 恢 | `nohup strata serve --profile ?abl_iq2xs.json --host 0.0.0.0 --port 8080 &`（`STRATA_DROP_CACHE_ON_EXIT=1`?| 70 s 就绪 |
| 褰掍綅 | `pkill -f 'abl_iq2xs.json' && sudo systemctl restart strata-iq2xs` | **闇€ root锛屽彧鑳戒汉宸?* |

**恢后必须三信号核实**：`curl http_code==200` + `ss -ltn | grep :8080` 非空 + `nvidia-smi` 显存回升?理由：`logs/_restore_strata.sh` 曾出?*单信号假阳?*（一?curl 返回 200 就?健康"，实际服务是停的）单丢返回值不足以判定恢成功?
### 8.2 sudo 密码试过了，没用?026-11-26 已实测，勿重试）

用户提供?`yu` 的登录密码并让我试结果：

| 尝试 | 结果 | 含义 |
|---|---|---|
| `echo <pw> \| sudo -S id -un` | `Sorry, user yu is not allowed to execute ...` | **认证通过、授权拒?* —?密码的，?sudoers 没给这条命令 |
| `sudo -S -l`（用该密码） | 白名单仅 `(root) NOPASSWD: /usr/local/bin/fakedesk-priv` | yu **没有任何**通用 sudo 权限 |
| `echo <pw> \| script -qec 'su -c id root'` | `su: 躻验证失败` | 该密?*不是** root 密码 |

?**结：密码不昂道门，sudoers 白名单才昢?* 任何 `sudo systemctl ...` 都会袋，重试无意义??`fakedesk-priv` 也不叔：它?`svc restart-strata` 映射的是 **`strata-q2_0`**（另丢丷禁用 unit），不是生产?`strata-iq2xs`；那昈意收窄的信任边界，不去扩大它??若?Router 臸吁，只能在 sudoers 里加丢?*窄?*（需 root 丢次操作）?```
yu ALL=(root) NOPASSWD: /usr/bin/systemctl stop strata-iq2xs, /usr/bin/systemctl start strata-iq2xs, /usr/bin/systemctl restart strata-iq2xs
```


## 9. 变更留痕（?0 要求：旧??新??理由?
| 鏃ユ湡 | 椤?| 鏃у€?| 鏂板€?| 鐞嗙敱 | 绛惧彂浜?|
|---|---|---|---|---|---|
| 2026-11-26 | CHARTER §4 128K decode | ?0 tok/s | **?0 tok/s** | ?STATE 旧统一，取?| 用户 |
| 2026-11-26 | gates.yaml 新 `w0_split_sweep` | ?| tg128?5 / pp512?00 | OPS §3 要求判定叔脚本给；两条变保险?| Router |
| 2026-11-26 | gates.yaml 新 `w0_decode_only` | ?| tg128?5 | 128K ?`-p 0`，不要求 pp512 存在 | Router |
| 2026-11-26 | W2 切分形?| 朮（charter 倾向 pipe/layer?| **`-sm tensor`** | W0-A 实测全档朢?| Router |
| 2026-11-26 | "切分能翻?decode 带" | 我的假 | **已证?* | tensor ?layer 16K ?+4.2% | Router（实测） |

## 10. 运手册（`SUPERAGENT-OPS.md`）齐情?
| OPS 条 | 落地状?|
|---|---|
| §1 Router 不亲臷基准 | 基本对齐? 组中 8 组由 Worker 执?*?1 组由 Router 亲自?*（作为道冒烟测试，已披露） |
| §3 判定叔脚本?| 已齐：`bench/bench.sh` 唸入口 + gates.yaml |
| §5 Watchdog 必须采到 P100 | 已修：harness 改为**在目标机执行**，采样是本地调用 |
| §5 失败?INVALID | 已修：`PREFLIGHT_FAIL` 哨兵 ?INVALID，不消重跑配?|
| §4 单读取 ?0 ?| 首违?72 ?recon + 88 ?log 进上下文）；后续已改?grep 定向?|

**鏂藉伐绾у潙锛堥伩鍏嶉噸澶嶈俯锛?*
1. `bench/results/*.jsonl` ?4 ?`w1_gemv` ?harness （`cmd` ?`sleep`/`echo`），**不是测量**，勿引用?2. 朜 `bash` ?**WSL**：WSL ?ssh 不 `~/.ssh/config`、不?`/mnt/c` ?0444 私钥；必须用 `C:\Windows\System32\OpenSSH\ssh.exe`。 ssh.exe 不稳定（0.3 s ?74 s），**绝不叔?2 秒采样循?*?3. `bench/bench.sh` 拉回结果?*合并去重**，不盖?4. 单 `curl` 不足以判定服务健康（?§8.1）?5. 128K 深度塅分别?365 s（layer? 382 s（tensor），排窗口时?~7 min/?计?
## 11. 设阶?026-11-26 完成? 份并行?+ 1 份交叉校验）

| 文档 | 内 | 状?|
|---|---|---|
| `docs/design/arch-inventory.txt` | GGUF 753 张量逆推的架构事实（唸权威?| ?已核?|
| `docs/design/01-compute-graph.md` | 层模板算子衼形状/dtype/源码行号）delta-net 前向、IMRoPE、MoE、MTP | ?|
| `docs/design/02-decode-kernels.md` | 18.55 ms 预算拆解、指令算Q4_K 解包跺、MoE 8 专合并、W1 规格 | ?**主版?* |
| `docs/design/02b-decode-kernels-crosscheck.md` | 同一的独立二分析（IPC 视?| ?交叉校验，与主版?5 点上分 |
| `docs/design/03-memory-split.md` | EP2+TP2 放置?050 裁决、信预算、KV 布局、状态?| ?|
| `docs/design/04-longctx-verify.md` | int8 KV、sm_60 attention?2MB 核、W2 对拍、W3 ppl 叾?| ?|

### 11.1 Router 裁决（两份计冲突?
| 冲突 | 甲?3?| 乙?4?| **裁决** |
|---|---|---|---|
| int8 KV 昐?256K 前置 | 2 slot ?fp16 ?0.25 GiB，int8 昉?| 1 slot ?fp16 也得下，int8 不是容量条件 | **验收口径为单 slot**（CHARTER §4「明硸做 slot 并发」）?**不是容量前置**；int8 的价值是**?128K ?token 流量?3.29 GB 降到 2.63 GB（−20%?*。若日后?2 slot，int8 才变成硬前置 |
| delta-net 状?fp32→fp16 | 叜 0.26 ms?.8%?| 反流量 1.5~1.9%?*不?* | **保持 fp32**。省 0.26 ms 换归状精度险不值；DRC 风险 #7 掾要改（数字、结论错?|
| 128K@90 霢多少带 | —?| 302 GB/s（q8_0 布局实测字节?| **采用 302 GB/s**（我此前算的 296 用的昐?10 KB/token，q8_0 实际 10,560 B/token?|
| 两份 02 文档 | 主版?k?.5（?反解?| 交叉?k?.3（IPC 0.77?| 保留两份?*W1 用实测收?*，不在刻强行统丢。两者在"必须同时砍固定开锢"上一?|

### 11.2 三条?CHARTER 的实质挑战（待发人?
1. **W1 量化对象 Q5_K ?Q4_K**（模型里 Q5_K ?0%?2. **风险 #7 结订**?2 MB 数字对，?fp32 状是瓶"错，应改为保?fp32
3. **prefill ?100 tok/s 无可信基?*（实?363.66/489.42），建改口径或补测

### 11.3 已作废的伢?
`bench/results/passed.jsonl` 曾有丢?`w1_gemv PASS, eff_bw=402.1`，其 `cmd` ?`sleep 1; echo 'eff_bw=402.1 GB/s'`、raw log ?18 字节、时间戳早于 W0 基线 22 分钟 —?**?harness 产物，非测量**。两?Worker 狫提出应作废，已从 `passed.jsonl` 移除（完整录仍?`2026-11-26.jsonl` 留作证据）现?6 ?PASS 全部?W0-A 真实测量?
## 12. W1 首实测?026-11-26 21:26，窗口内）?**门未?*

### 12.1 缁撴灉

工具链：`nvcc 12.9 -arch=sm_60`，`cuobjdump -sass`。测形?`W[512,2048]·x[2048]`?.5625 B/权重?*fp32 紊**（无 half2 紊、无 int8 紊）?**关键方法**：CHARTER 原?576 KiB **小于 P100 ?4 MiB L2**，按定义测不?HBM。已改为?`--rows` 放大工作集，门叜工作??×L2 时输出?
| 妗?| 宸ヤ綔闆?| ms/iter | eff_bw | tok/s 褰撻噺 |
|---|---|---:|---:|---:|
| rows=512 | 0.56 MiB（L2 档，吊延迟主?| 0.0076 | 78.0（非 HBM，不入门?| 39.5 |
| rows=32768 | 36 MiB锛?脳L2锛?| 0.1815 | 208.0 | 105.3 |
| **rows=131072** | **144 MiB锛?6脳L2锛?* | 0.7069 | **213.6** | **108.1** |
| rows=131072 变体1（half 魔数?| 144 MiB | 0.6452 | 234.0 ⚠️ **已否决，非门口?* | 118.4 |

**判定?00 GB/s ?FAIL**?13.6 = 71%；变?1 = 78%）?
### 12.2 朢有价值的产出：IPC 标定

`BW[GB/s] = 0.5625 脳 56 SM 脳 1.328e9 脳 32 脳 IPC_eff / k`锛坘 = 姣忔潈閲?SASS 鏁帮級

| 椤?| 鍊?|
|---|---|
| 内核 k_body（稳态循玽?| **4.875** |
| 内核 k_total（含每 prologue 摊销?| **7.219**（prologue 130 ??= 27%?|
| **实测 IPC_eff** | **1.152** warp 指令/clk/SM = 理 4 ?29%（变?1 ?1.278?|
| 交叉验证 | 用同式反解社区锚?165.8 GB/s @ k=9.25 ?**IPC 1.145**，与朜 1.152 几乎重合 |
| **今后预测兼** | **`BW ?1.3386e12 × IPC / k`** |

?反推朜旧锚点：108.5 GB/s ?k=11 下得 IPC 0.89（偏低），明?k?1"的反推偏小，**真实 k ??.3**?
### 12.3 门门槛重算（臈纠?
此前我判?300 门偏严?35 就"?*这条 16K 成立**。用户把 128K 上调??0 后，绑定约束变成 **128K：需 302 GB/s**（q8_0 KV 实际 10,560 B/token）?*扢??00 这个门是对的，不要改门，改内核?*

### 12.4 两个必须记住的现场坑

1. **内核默跑在 GPU0 = RTX 3050**（sm_86 ?compute_60 PTX JIT，k 完全不用）所有窗口命令必?`CUDA_VISIBLE_DEVICES=1`。这昜危险的隐性错诺?2. **笸次跑?`bad=512 -> MISMATCH`，Worker 按矩立即停?*，查出是**?bug**：高 nibble 组的 min ?`dmin·m` ?1/16（只?`d·sc` 应除 16）修复后四档 `bad=0`，`max_rel_err ?3.4e-5`?   ?这条验证?正确性不过就停手"的则价值：若不设规则，会拿一台算错的核去测带宽?
### 12.5 处置（按 OPS §1：FAIL 允丢次带变更说明的重跑）

**已定位的叉行改?*（不?再调调试?，是有量化依捚重构）：
- 丢 warp 处理多 ?摊掉 prologue（k_total 7.219 ?~5.4?- 预解?scale ?shared
- 变体 1（half 魔数，IPC 1.278）为默?- 预 `BW ?1.3386e12 × 1.278 / 5.4 ?317 GB/s`?*刚好过门**

**若重跑仍不过 ?直接走?2（改?Kmic-68/llama.cpp 当底座）**，因为?1（fp16 dense）已袸份独立分析从算术上否决：fp16 霢 6.465 GB / 3.83 ms = 1688 GB/s = 聚合峰?115%，物理不參?
### 12.6 W1-R 重跑过程（两次窗口，第一次作废）

**窗口 #2?1:44）作废，机生任何测量?* 新版内核?无分?6-bit scale 解码"有两处实?bug，`bad=512/512`，Worker ?bad>0 立即停手"规则在量带前终??**不消?OPS §1 的重跑配?*（重跑尚朜正执行）?
**bug 定位过程值得记下**：Worker 观察到`gp<4` 时组 0 ?scale ?min 错组 1 ?min ?scale 错这?*奇偶交替**，据此判斸昕捔而是字节选择子错，最终确?`get_scale_min_k4` ?`j<4` ?`j?` **不是同一丅?*（我让它去核对了 llama.cpp 原实现）纯 Python 位精?**4000/4000** 通过后才上卡。教讼**无分攔写最容易?两分攅实不同构"处出?*?
**⚠️ 变体 1（half 魔数）已袐?—?纠丢条我之前记录的数?*

`--rows 512 --variant 1` ?**`bad=18/512`，max_rel_err 9.4e-4**（超出巼。根因是结构性的：魔数把操作数放大到 `1024+n`，再?`t'=dmin·m+1024·d·sc` 抵消，抵消比 ?1024/7.5 ?**136×**，固有丢 2? 位十进制；fp16 里能精确表示 0..15 的最?binade 就是 [1024,2048)，换更小的魔数不參?
?因 **§12.1 ?变体 1 ?234.0 GB/s、IPC 1.278"从未做过正确性验?*（旧 runbook 号?`--variant 0`） 234.0 參?该路径的理 IPC 上界"参，**不得作为门口?*。`bench` 默已改?`--variant 0`?
**当前唯一有效的门口径内核：v0 / R=8**

| 鍙ｅ緞 | k_total | 瀵勫瓨鍣?| smem | 姝ｇ‘鎬?|
|---|---:|---:|---:|---|
| **v0 / R=8锛堥粯璁わ級** | **5.402** | 95 | 32 KB | `bad=0` 鉁?|
| v0 / R=4 | 5.625 | 87 | 16 KB | `bad=0` 鉁?|
| v1 / R=8锛堢簿搴︿笉鍚堟牸锛?| 4.934 | 鈥?| 鈥?| `bad=18/512` 鉁?|

`k_body ?4.1`。旧?7.219 ?5.402?*?5%**）?`BW = 1.3386e12 × IPC / 5.402`?- 沿用?IPC 1.152 ?**285 GB/s**（差 5%?- 过门霢 **IPC ?1.211**
- R=8 已从"1 ?1 紊?改为"8 跋立累加器 + ?warp 10 条在?LDG"，IPC 很可能高?1.152 ?**成败參实测**

### 12.7 鉁?W1 鏈€缁堢粨鏋滐細**闂ㄥ凡閫氳繃**

窗口 #3?1:50）?三条命令，全?`bad=0`、全?`[device guard: PASS]`、`CUDA_VISIBLE_DEVICES=1`?
| 鍛戒护 | ms/iter | eff_bw | 璇存槑 |
|---|---:|---:|---|
| `--rows 131072` | 0.3719 | **406.0 GB/s** | 144 MiB = 36脳L2锛孒BM 妗ｏ紝**姝ｅ紡鍊?* |
| `--rows 131072 --probe stream` | 0.3544 | 426.0 GB/s | 复测?5% 运间波劼记为上界?|
| 同上 stream 探针 | 0.2561 | **589.6 GB/s** | 同布屢天花?= HBM2 峰?**80.5%** |
| `--rows 32768` | 0.0998 | 378.2 GB/s | 36 MiB = 9脳L2 |

`max_rel_err = 5.66e-07`銆?
**判定：PASS?06.0 / 300 = +35%，不用任何豁免?*

### 12.8 归因（本次最有价值的产出?
**`gemv_over_stream = 0.723`** ?GEMV 叐到同布局内存天花板的 72%?*瓶昏?依赖链，不是内存系统**。与静估算的"延迟隐藏?~9× 余量"丢致：16 warp × 2048 B ?1.8 MB 在，?426 GB/s × 600 ns 叜 ~256 KB?
**瀹炴祴 IPC 鍙嶈В**锛坄IPC = BW 脳 5.402 / 1.3386e12`锛夛細
- 406.0 GB/s 鈫?**IPC 1.638**
- 426.0 GB/s 鈫?**IPC 1.719**
- 鏃у唴鏍?1.152 鈫?**鎻愬崌 +42%**

?**"IPC ?.15 恒定"这个假袯?*，它"1 ?+ 单累加器"的极串内核成立。今后一律用 **1.64** 外推，不要再?1.152?
**两个杠杆同时兑现**：`k_total 7.219 ?5.402（−25%）` × `IPC 1.152 ?1.638?42%）` ?**213.6 ?406.0 GB/s?.90×?*?
**?CHARTER §3.1 的校?*：CHARTER 判断"唸杠杆是权重指令?—?*结方向对，但机制不完整**。实测益里 **IPC 贡献比指令数更大**?42% vs ?5%），?IPC 的提升来?*打断串依赖?*? 跋立累加器 + 更大 LDG 在深度），不是靠减指令。这条必须写进计前提?
**剩余空间**：k 再降 28%?.402 ?~3.9）即叴?589.6 GB/s 的天花板。但那已不是过门扢必需（门已过 35%）?
### 12.9 ⚠️ 门过??盠达成（必须住的换算?
徟准的 406 GB/s 换算??GEMV 流式"?**205.5 tok/s 当量**?*不是整引?*。引擎还有专?gather、路由KV、跨卡归约启动?
?§0.2 的算表，若?GEMV 在内核里真能维持 406 GB/s（乐观）?- 稠密 GEMV 8.59 ms ?1.366 GB / 406 = **3.36 ms**
- 专 GEMV 5.60 ms ?0.610 GB / 406 = **1.50 ms**
- 其余（路?0.58 + KV 0.33 + 归约 2.10 + 吊 0.90 + elementwise 0.45 = 4.36 ms）不?- 合 **9.22 ms ?108.4 tok/s**?6K），?110 **仅差 1.5%**

**?结：W1 通过?16K@110 ?不可?变成"踄够得睢"，但固定弢锢（归?2.10 + 吊 0.90 = 3.0 ms）现在成了唯丢还站睢的大山?* 若把归约压到 1.23 ms、启动压?0.3 ms（省 1.47 ms）→ 7.75 ms ?**129 tok/s**，过线?
**但这昹观口?*：微基准没有专 gather 的散点闃罚，真实引擎会低?406。所?W2 的丢件事应?*在内核里验证这个 406 能保留?*，不昁设它成立?
## 13. 三个归因探针?026-11-26 22:0x，窗?#4 实测）?方向已定

### 13.1 缁撴灉

| 鎺㈤拡 | 瀹炴祴 | 鎰忎箟 |
|---|---|---|
| **gather 8 slab**?.5 MiB，模?8 专?| **411.0 GB/s**，`ratio_gather_over_gemv = **1.013**` | **散点代价 = 0**。随机 8 丸家比稠密 GEMV 还快 1.3% |
| gather 24 slab?3.5 MiB?| 514.5 GB/s，ratio 1.269 | 更大的迭代摊掉启??更高 |
| **纵式天花板**（同布局?| **588.5 GB/s** = 峰?80.4% | 内存系统上限 |
| **launch（独立背靠背?* | **1.782 µs/?*；持久化 0.0185 µs/内层迻?*96.6×** | 240 ?launch 的吞吐成??**0.43 ms** |
| **allreduce 16 KiB**（host bounce，未弢 P2P?| **26.94 µs/徢?*；`implied_82_trips = **2.21 ms**` | 引擎推算 2.10 ms?*吻合 +5%，坐?* |
| allreduce 1 MiB | 652 µs/徢?| **PCIe 有效叜 ~3.2 GB/s/单向（往?~1.65 GB/s?* |
| 两点式拟?| `t ?17.0 µs 固定 + 6.06e-4 µs/byte` | 小包延迟主，大包撞带?|

**两个狫探针互证**（最硚丢条）? slab ?11.5 µs 里，?24 slab ?514.5 GB/s 折算纆存只霢 9.17 µs?* 2.33 µs ?实测单吊 1.782 µs + 尾部**?
### 13.2 三条袎?的既有判?
| 鏃у垽鏂?| 瀹炴祴 | 澶勭疆 |
|---|---|---|
| DESIGN §0.3-3「归约是**延迟**不是带；真杠杆昊每归约 43 µs 压到 ?5 µs?| 单 26.94 µs（不?43），?*合并 82? 后立刻变成带宽主?*?.31 MB / 1.65 GB/s ?0.83 ms?| **改判**：杠杆不?压单次延?，是**减少徢返?+ 控制载荷大小**。下?~0.83 ms |
| DESIGN §0.3-3「PCH ×4 叧?9.7%，升?×16 也只降到 3.2 ms?| 实测 PCIe 有效 **3.2 GB/s/单向** = Gen3 ×4 链路基本饱和 | ×4 **确昡?*。任何跨卡方案都要按 3.2 GB/s 算，刌标称 |
| ?06 GB/s 在散?gather 下会掉很多，昈败分水岭?| **持平?.013?* | 分水岸存在?06 门式的真实上限 |

### 13.3 主攻方向定?*持久化内?+ 设竐?*

依据：GEMV 已吃到门式上限（405.6，比散点可?514.5、纯流式 588.5），继续?GEMV 收益有限；?launch + allreduce 合 3.0 ms ?*纐?徢?*，只?整个 token 丢丆?能消掉?
**手写 PTX/SASS 的投放入口（用户已授权）?*
1. **持久化内核的调度与备 flag 同** ?首，省的?ms ?2. GEMV 内层?k_body 4.1 再压?~3.2（约 +20% 带）← 次，省?1 ms

### 13.4 引擎级前景重算（把实测数代回去）

| 椤?| 鏃ф帹绠?| 瀹炴祴/鏂扮畻 | 渚濇嵁 |
|---|---:|---:|---|
| GEMV?.976 GB?*按每?406 GB/s × 2 ?*?| 14.19 ms | **2.43 ms** | 两卡各 0.988 GB |
| 璺ㄥ崱褰掔害 | 2.10 ms | **0.83 ms** | 82鈫? 鍚堝苟锛?.31 MB / 1.65 GB/s |
| 内核吊 | 0.90 ms | **~0.1 ms** | 持久化（1.782 µs × 240 的吞吐成會叜?|
| 跔 + KV + elementwise | 1.36 ms | 1.36 ms | 朵，沿?|
| **合?6K?* | 18.55 ms ?53.9 tok/s | **?.7 ms ??12 tok/s** | |

**即使把未测项（路?KV/elementwise）放大一倍，仍有 ~143 tok/s?*

⚠️ 这个 212 ?*纎算的上界**，它假 406 GB/s 在真引擎里完全保住（gather 探针攌这个假，但引擎还有 MoE 加权求和、专?scatter-back、delta-net ?conv/状更新等徟准没覆盖的东西）?*W2 的丢件事仍是实测这条能保住少?*

## 14. 引擎阶 1：CPU fp32 参实现（2026-11-26 22:15 起?
**里程碑定义（用户指定?*：引擎能**加载 ornith-q4.gguf 并产生可读回?*?**跾选择**：先 CPU fp32 标量参实现，不与 GPU 抢窗口不受生产占卡影响；正确性拍过后再?GPU。理由：这一阶要的?*对拍**，不昢度；?GPU 窗口每叜 90 s 停机 + 70 s 加载，合矵不合迻弢发?
**代码位置（重要）**：开发在盠?`/home/yu/orith-bench/engine/`（迭代快），**里程碑达成后?Router 同回项?`engine/`**。项盾已有 `engine/include/ornith.h`（接口定稿）?`engine/Makefile`?
**鏂囦欢鍒掑垎锛堥伩鍏嶅苟鍙戝啿绐侊級**

| 文件 | 归属 | 内容 |
|---|---|---|
| `include/ornith.h` | Router（已定，只读） | GGUF/dequant/tokenizer/model/state/generate 接口 |
| `src/gguf.c`銆乣dequant.c`銆乣tokenizer.c`銆乣inspect_main.c` | Worker E1 | mmap 瑙ｆ瀽銆丵4_K/Q6_K/F16/F32 鍙嶉噺鍖栥€乥yte-level BPE |
| `src/model.c`、`forward.c`、`sampling.c`、`main.c` | Worker E2 | 40 层前向（30 delta-net + 10 full-attn + MoE + MTP 不用）greedy 生成 |
| `Makefile` | Router | `make` 鈫?`bin/ornith-run`銆乣bin/ornith-inspect` |

**阶判据（可执?*
1. `ornith-inspect` 打印 `n_layer=40 n_embd=2048 n_vocab=248320 n_expert=256`，且 tokenize→detokenize 徢返一?2. 反量化自棢：`token_embd.weight` ?0 ?vs 狫 Python 跾重算，相对?< 1e-5
3. `ornith-run <gguf> "The capital of France is" 8` 鑳藉嚭 鈮? 涓?token
4. 完整 40 ?+ MoE 后，对 prompt 能生成义合理的细（`Paris`），**不是乱码、不昍 token 重**

**已知风险（按严重性）**
1. **delta-net 前向朢?*：k-head→v-head 平铺（v_head j ?k_head j%16）状态更新顺序conv/门控的精硽罢`01-compute-graph.md` ?llama.cpp 行号叠
2. **IMRoPE 叽 64 ?+ NEOX 半劈 + 三交错**：写错会静默降低质量而非崩溃
3. **tokenizer ?byte-level BPE**：`Ġ`/`Ċ` 的字节映射与 GPT-2 预分词则，写错会生?看起来像?的乱?4. **RAM 叜 32 GB 且生产服务占?19 GB**：必?mmap 按需换页?*不可整文?malloc**
5. 反量?Q4_K ?6-bit scale 拆包（`j<4` ?`j>=4` 昸丸同公式）—?W1 已在这上面栽过一?
### 14.1 ?里程碑达成（2026-11-26 22:35）?引擎能加载模型并产生回

**实测（Router 狫复跑，非轿?*

| 椤?| 鍊?|
|---|---|
| 加载 | `mmap` 零拷贝，**0.02 s**?0 层识硼753 张量 |
| 速度 | **671?21 ms/token**（CPU fp32 / 16 线程 / ?248320×2048 Q6_K ?lm_head）；单线程约 900 |
| ?token | `The capital of France is` ?**`The capital of France is Paris`**（义硼 |
| 代码细 | `def fibonacci(n):` ?`    if n <= 1:` / `        return n` / `    else:` —? |
| 交叉验证 | 两**完全狫**的实现（E2 臆 stub 加载?反量?BPE vs E1 ?gguf/dequant/tokenizer）生?token ids **?token 相同** |

### 14.2 三个被实现抓到的问题（都记下来）

**?delta-net 的收缩轴（计文档义，已修?*
`o = Σ_i s[i][j]·q[i]`?*必须?`sk` 沿同丢根轴（ 0 ?/ 索引 i）收?*。E2 按字面理解成沿 1 轴时，形状能对上但数值全废（top-1 = `"nm"`，logit 10.14）；改后立刻变 `" Paris"`?7.14）?*`01-compute-graph.md` §2.3 已补显式索引?* 这是整份设契约里最容易写错的一处?
**鈶?f16 subnormal锛圗1 鎶撳埌锛屼細闈欓粯姣佹帀鍏ㄩ儴鏁板€硷級**
`f16_to_f32` ?subnormal 分支指数?1（`127-15-shift` 应为 `113-shift`）Q4_K/Q6_K ?`d`/`dmin` **经常?subnormal**，修前量化权重整体偏约一半（`blk.3.attn_q` ??.0125，?0.00827）修?16 ?F16 边界 pattern ?Python 位级丢致，反量化?4.8e-9?*这类 bug 不报错只让分布变?*，?必须做独立自棢"的理由?
**?E1 的分词过度切分（待俼**
`The capital of France is` 应切?5 token（`760 6511 314 9338 369`），E1 切成 10 丼`760 220 62865 220 1020 220 47358 220 284`）?*?前空格并入?规则**，空格拆成狫 `220`。已要求?Qwen ?`unicode_regex_split` 正则俼并以 E2 ?stub 分词器做 20 条?oracle?
### 14.3 寰呭姙涓庢湭楠岃瘉椤?
| 椤?| 鐘舵€?|
|---|---|
| **?llama.cpp ?token 对拍（W2 闼** | **朁**。当前只验证?诹合理"，没有证明数值等价?*这是下一步最重的事** |
| greedy 出现 6-token 徎?The capital of France is Paris" 反?| 月明是模型机行为（base model + temp=0 无惩罚）还是状推进有?*对拍才能分辨** |
| BOS | 观察到加 BOS 反更巼?prompt 更好。暂定默认不?BOS、提?`--bos` 弢关，待拍确?|
| chat template | 朮现；模型?`<|im_start|>`/`<|im_end|>`?48068）里程阶先用?prompt |
| 性能 | 671 ms/token ?*参实?*，不追度。GPU 内核与持久化内核昐绘?|

### 14.4 对拍的正确做法（避免伪验证）

若两边分词器不完全一致，**?token id 对拍会测成分词器巼而非前向巼**??**对拍必须直接?token ids**（绕过分词器），先证明前向等价；分词器单狁 20 条照这条写进 W2 的执行约?
### 14.5 ?朢终独立验证（Router 臷重编臷跑，2026-11-26 22:32?
```
鍒嗚瘝锛歯_tokens: 5   ids: 760 6511 314 9338 369
      pieces: [The] [ capital] [ of] [ France] [ is]        <- 与期望位丢?生成?The capital of France is" ?The capital of France is Paris   (14.81 s / 14 tok = 740.6 ms/token)
浠ｇ爜锛?def fibonacci(n):" 鈫?"    if n < 2:" / "        return n"     (13.51 s / 12 tok = 750.7 ms/token)
鍔犺浇锛歮map 0.01 s
```

**里程碑判定：达成?* 引擎能用臠代码加载 21.7 GB ?ornith-q4.gguf（mmap 零拷贝）、跑?40 层（30 delta-net + 10 full-attn + 每层 256 ?8 专）并?prompt 产生回?
**分词?bug 的真实根因（比我朢初的诊断更深?*：不?漏了前空格规则"—分词确?`" capital"` 整片送进?BPE。真 bug ?**BPE ?pair 查表用原始字节，?vocab/merge 表以 byte-level unicode 拼写为键**（空格在表里?`Ġ` = `0xC4 0xA0`，不?`0x20`）凡吩??ASCII 字节?pair 全部查不?rank ?`Ġ` 无法向后合并 ?逢化成 `220` + 后半戢修法是把片内字节先重编码成 byte-level unicode 文本再进 BPE?*俐 20/20 条混合样朸 oracle ?token 丢致；世?39 token 降到 7?*

### 14.6 ⚠️ 达成 ?已验证等价（下一步）

| 已证?| 术?|
|---|---|
| 能加载能出可读回复能细代码 | **?llama.cpp 数等?*（W2 门求的 `temp=0` 512 token 全等?|
| 两狫实现（E1 加载?vs E2 stub）生?ids ?token 相同 | 交叉验证的是两**都可能有同样的义?*—它仅亐丢?`01-compute-graph.md` |
| delta-net 各组件有 A/B 对照（conv 方向、q scale、k→v 映射各自都是唸给出 ` Paris` 的取值） | 这些?经验证?，不?严格证明" |

**遗留现象**：`The capital of France is` ?greedy 下产?` Paris` 后进?6-token 徎（`The capital of France is Paris` 反）未判明?base model + temp=0 无惩罚的固有行为，还昊态推进有细微?*叜?llama.cpp 对拍能分辨?*

**遗留决策**：BOS。实测加 BOS?48044）后徎更早出现；裸 prompt 更好。暂定默认不加提?`--bos` 弢关，待拍确认?
## 15. W2 对拍?026-11-26 22:50，丢轼

契约?`docs/design/06-parity-contract.md`?*对拍必须直接?token ids，绕过分词器**）?oracle 侧：llama-server 0.4.1-dev，`/completion` **接受整数 token id 数组**（`tokens_evaluated == len(prompt_ids)` 硠验），`top_logprobs` 给的就是 log-softmax 臄对数。脚?`bench/w2/golden_{fetch.py,run.sh}`?
### 15.1 结果（n=8，oracle `ngl=0`?
| case | L1 首 top-5 | L2 朢大偏?| **L3 ?token** |
|---|---|---|---|
| c1 閲岀▼纰?prompt | **PASS** | 9.9e-2 | 2/8 |
| c2 代码细 | FAIL（ 5 名换位） | 6.7e-2 | **8/8 ?* |
| c3 随机 16 token | FAIL（ 3 名换位） | 1.5e-1 | **8/8 ?* |
| c4 随机 128 token | FAIL（ 4/5 名） | 6.2e-2 | **8/8 ?*?*状推进?*?|
| c5 BOS+c1 | FAIL | **6.9** | 1/8 |

**判断：前向基札价?* c2/c3/c4 ?token 全等，其?c4 用了 128 token ?prompt，证?**KV / delta-net 状推进是对的**。剩下的?0.02?.15 nats ?*系统?log-softmax 偏差**，它把近似并列翻掉（c1/c5 都在?2? ?token 撞上并列）?
### 15.2 ⚠️ 方法学纠正：「c5 ?6.9 nats ?BOS bug」是我判斔了（笸次）

上一版这里写睢"c5（BOS）是当前朢大的?bug，pos 11 ?6.9 nats"?*这条撤回?*

**原因**：一旦生?token 分，后绽罚 logprob 比较**毗意义**—两边的上下文已经不同了，比的是不同的答案c5 ?gen idx 1 就分歧，pos 11 ?`?.333 vs ?.24` ?*分之后的伪信号**，不?BOS 处理错?
**后的唸有效指标**（已写进 `06-parity-contract.md` 的执行口吻）?
| 指标 | 含义 |
|---|---|
| **首个分歧位置** | 越大越好；≥ n_predict 即该 case 通过 |
| **分前的 max abs(Δ logprob)** | 越小越好；这才是数保真度 |

?**不拿分歧后?logprob 偏差当证?*，它会随分传播放大成任意大的数，只会导?
### 15.3 三"我以为的根因"全部袮现否掉（记录模式?
| 鎴戠殑鍒ゆ柇 | 瀹為檯 | 璋佸彂鐜?|
|---|---|---|
| f16 subnormal bug 传染?E2 ?stub | 没有；E2 穷举 65536 ?half pattern? mismatch | E2 |
| conv 索引 0 昜新样?| 反了；`w[ck-1]` 给最新，A/B 证明（反过来?`,`/`.` 垃圾?| E2 |
| 引擎在重?prompt ?logits | 没有；那?c5（带 BOS）的输出，我?case 记混?| P2 |
| c5 ?BOS bug（差 6.9 nats?| 没有；是分后的无效比较 | 朽臟 |

**共同模式：我?根因"多数昔觉，而子智能体的 A/B 对照、穷举校验独?oracle 每都赢?*
?结?*在这両盇，任?我发现了根因"的断訢，在拿到叉行照实验之前都不算数?*


### 15.3 我这丢轈斔了（笺次）

我断訢"引擎在重?prompt 各位?logits"—?*?*。那?`11751 760 6511 314 9338 369` ?**c5（BOS+c1?* 的输出，不是?c1。裸 c1 实测 `11751 13 198 32 13 198 33 13`，与 oracle 前两位一致?
**根源**：`w2/golden_fetch.py` ?`EXPECT_C1` 常量取自**?BOS 的跑?*，当成?c1 的期望写进脚朼我又照着它推理，于是"发现"了一丸存在?bug?**教**：把某个数字当成"已知期望?之前，必须连同它?*输入条件**（有没有 BOS、哪?case、哪?n_predict）一起住这丢条比 bug 机更钱?
### 15.4 新的廉价探针（已入库，永久生效?
引擎每打印 `pos / top1 / top-5 集合签名 / 全词?logits 指纹`?*相邻位集合或指纹相同?WARN**。c1 实测 `7/7 adjacent positions moved the logits, 0 warnings`? 例全?8 丽罐不相同??这类探针能廉价地臊发现"重放/不推??bug，虽然这次那?bug 不存圼但探针本躢得留?
### 15.5 朮?
- **512 token 全量朷**：?golden 霢?§15.6 的新口径重出（c2/c3 ?512）?- 顺序?*先修 c5 ?再压 0.02 nats 系统偏差 ?朢后开窗取正式 golden ?512 ?*（句已?§15.6 取代?
## 16. P4 判决实验：残巸?bug，是**参照实现的噪声地?*?026-11-26 23:30?
### 16.1 决定性测量：llama.cpp 与自己都不一?
同一?gguf、同丢为进制?*叔 prefill 跾**（默?batch vs `-b 2 -ub 1` ?token），?llama.cpp ?*它自?*对拍?
| case | llama.cpp 批?vs llama.cpp 逐token |
|---|---|
| c1 | first_div=**2**锛?.81e-1 nats / rel 1.32e-1 |
| c2 | 8/8锛?.86e-1 / 7.55e-2 |
| c3 | 8/8锛?.52e-1 / rel 2.89e-1 |
| c4 | first_div=**0?/8?*?.44e-1 / 3.72e-2 |
| c5 | 8/8锛?*2.07e0** / rel **1.03e0** |

**?参照实现跨自己的两条 prefill 跾就能?0.24?.07 nats，first_div 叻?0?*
我方相任一?golden 的残?= **rms 0.12 nats**?*处于该噪声之内且更小**?
配排除项（全部实测/源码核，不明理）?- **Q6_K/Q4_K 反量化位精确**：`tests/q6x.c` 拿同丢?gguf 原字节，?llama.cpp 臷?`to_float`?0 ?× 5 张量（含 lm_head 4 行）?**max_ulp = 0, mismatched = 0**
- **7 项公式全部?*（RMSNorm / `build_gdn_l2_norm` / `1/16` ?`1/sqrt(128)` 朷?/ sk-o 同轴 / `j%16` 平铺 / conv ?bias / post-norm 残差时机 / norm_gated?- **无整体缩?*：`Δlogprob` ?`(logprob−max)` 回归斜率 c1 ?.025 / c2 ?.004 / c3 +0.001 ?0
- **濢?Q8 量化不是残差成因**：`ORNITH_Q8ACT=1` ?c1 ?3.15e-1 变差?7.25e-1
- **prefill 跾不是残差成因**：改?AR golden ?c1 叻 3.15e-1 降到 2.24e-1，c3/c5 反变大，c4 ?8/8 掉到 0/8

### 16.2 因 W2 ?L2 判据**作废**（不昔宽，昸又定）

原判换同 id logprob 相偏差 < 1e-3」连 **llama.cpp 对自?*都做不到?.5e-2 ?1.03e0）保留它叼逼人"调数值上参?—那昼验证??L2 降级?*诊断?*，判捘"我方偏差 ??case ?llama.cpp 臯偏差"?
### 16.3 L3（token 全等）仍是门，但必须带判别力限定

新发现：**c4 ?top-1 logprob = ?.55（分布极平）**?.1 nats 就能?argmax ?在那种位罸"token 相等/不等"没有判别力，通过或失败都參昿气??必须同时?`tie_positions`（oracle ?top1−top2 < 0.05 的数）?- `matched==total` ?`tie_ratio ?2%` ?PASS
- 分**全部**落在 tie 位且 ?% ?`PASS(tie-flip)`，必须显式标泼不静默通过
- 鍏朵綑 鈫?FAIL

### 16.4 姝ｅ紡闂ㄧ敤渚嬭皟鏁?
c1/c5 ?n=8 上就分且分歧点正是近并??降为**诊断用例**，不作门?正式门用 **c2（代码）?c3（随?token）各 512 token**（两?n=8 ?8/8 全等，分布更尖）?
### 16.5 顺带纠正我的两个错误归因

| 我?| 实际 |
|---|---|
| c5 ?6.9 nats ?BOS bug | ?*分之后**的无效比较，上下文已不同 |
| 2.67 s/token ?llama-server ?CPU | ?**Makefile ?`-fopenmp`**，单线程；加上后 635 ms/token 且输出位不变 |

### 16.6 涓€鍙ヨ瘽

**"前向?llama.cpp 等价"若指 token 流在尖峰分布上一致残巐?llama.cpp 臺 ubatch 臯的噪声内?.2?.7 nats）成立若?rel<1e-3 的数值等价不成立，且 llama.cpp 对自己也不成立?* 后不该作为门?
## 17. ?⚠️ W2 对拍：c3 过c2 昐位置同翻轼2026-11-27 00:25?12 token?
> **先纠正我臷**：上丢版这里写"W2 对拍门过?—?*过度声称**。只?c3 过了，c2 没过。下面是完整账?
### 17.1 c3（随?16 token）：**512/512 ?token 全等 ?PASS**

Router 狫复核：`identical 512/512`、prompt_ids 相同?2 丸?token（非逢化循玼、`tie_positions 1/512 = 0.20%`?
### 17.2 c2（代码续写）?59/512，first_div=159 ?按原判据 **FAIL**

首个分位（gen#159 / pos 164），oracle margin 0.1797 nats > 0.05 ??§8.3 字面规则不能?tie-flip?
```
oracle: 697:-2.0312  44456:-2.2109  24663:-2.3122  6406:-2.8258  16833:-2.8680
ours  : 24663:-2.0155 44456:-2.0415  697:-2.1000  52066:-2.6112 16833:-2.9430
```

### 17.3 决定性控制实验：**llama.cpp 对自己也 FAIL，同丢位置同一翻转**

llama.cpp 同一为进制、同丢?gguf，AR golden vs 默 chunking，跑 c2×512?
```
matched=159/512   first_div=159   tie=0   鈫?涓庢垜鏂瑰畬鍏ㄧ浉鍚岀殑鏁板瓧
缈昏浆鍚屾牱鏄?697 -> 24663
```

残差对照：前 8 ?max|Δlogp| 我方 **0.296** vs llama.cpp 臯 **0.386**；全窗口 median 我方 **0.312** vs 臯 **0.330**??**我方在噪声内且更紧?*

### 17.4 我的 tie band 定错了一丕量级（?0 留痕?
| 椤?| 鍊?|
|---|---|
| ?tie band | **0.05 nats**（拍脑定的?|
| 实测残差（我?vs oracle / oracle 臯?| **0.3 ?0.4 nats** |
| 鍊嶆暟 | band 姣斿櫔澹板皬 **6鈥? 鍊?* |
| c2 ?margin 分布?12 位） | min 0.0694 / median 8.46 / `<0.05`: **0** / `<0.18`: 4 / `<0.5`: 12 |
| c3 | min 0.0374 / median 9.23 / `<0.05`: 1 |

**裁决：把"不可判定"的阈值从 0.05 抈实测噣地板 0.5 nats，并把判捔?分昐全部落在不可判定位置"?*

新规则：
- `matched == total` 鈫?**PASS**
- 分**全部**落在 `margin < 0.5 nats` 的位??**PASS(tie-flip)**，必须列出位罸 margin，并附上"参照实现同位罘否也?的控制实?- 任一分落在 `margin ?0.5 nats` 的位??**FAIL**
- 不再?2% 上限—那昐丢下脑产物。改?*必须逐条解释**?
**按新规则重判**：c3 `512/512` ?PASS；c2 唸分?margin **0.1797 < 0.5** ?**PASS(tie-flip)**，且 llama.cpp 臯在同丢位置同样翻转，构成独立佐证?
### 17.5 这道门到底证明了仢么（朢终版?
**证明?*?0 层前向（30 delta-net + 10 full-attn + MoE + 共享专 + IMRoPE + post-norm 双残?+ Q4_K/Q6_K 反量?+ BPE）在**?token 意义上与 llama.cpp 等价**—c3 512 ?token 丢丸巼c2 ?512 ?token 里唯丢分发生在参照实现自己都不可复现的位罢?**没有证明**（也不要求）：`rel<1e-3` 的数值等价参照实现臷都做不到?

**因**：引擎的**正确性阶段到此结?*。继绿 0.02 nats 昿丢丸存在的地板，投入产出比为负?下一步应轐**性能**（GPU 内核 + 持久化内核），能侧的判据?tok/s，不?logit 偏差?
## 18. G 阶：GPU 化（2026-11-27 00:30 起，用户给了 10 小时窗口?
路线与判据见 `docs/design/07-gpu-plan.md`。要点：

**oracle 捺**：GPU 化阶段改?*我们臷?CPU 参实?*?oracle（可 dump 任意丗层本地可改），llama.cpp ?512/512 结作为上游保证保留??因 **G0 = ?CPU 引擎?`--dump-dir`**，按 §1 ?tag 表层?fp32，判捘每层 `<1e-3`?*不允?整体过了但某层错"**?
| 阶 | 内 | 状?|
|---|---|---|
| G0 | CPU `--dump-dir`（验证地基） | 进?|
| G1 | 基内核：反量化+matvec / RMSNorm / IMRoPE / gating?*?W1 ?406 GB/s 内核**?| 进?|
| G2 | 鍏ㄦ敞鎰忓姏 + KV | 寰?G1 |
| G3 | delta-net锛堟渶闅撅級 | 寰?G1 |
| G4 | MoE | 寰?G1 |
| G5 | 鍗曞崱鏁存ā鍨?| 寰?|
| G6 | 鍙屽崱 TP2 + 鎸佷箙鍖栧唴鏍?| 寰?|

**并原则**：G1 昜基；G2/G3/G4 互不依赖司跹行，各自臷?`engine/cuda/*.cu`?
**窗口纾（重要）**：Worker **叼译不?*；`run_selftest.sh` 就绪后回报，?Router 弢窗跑（约 2 分钟）?*Worker 绝不叇己停/?strata**?窗口工具：`tools/svc_stop.sh`（SIGTERM 控制进程，实?3 s 逢完且 systemd 不拉起）+ `tools/svc_restore.sh`（同 argv nohup?0 s 就绪?*三信号校?*）?
**精度策略（已实测确，不要重讼**：累加一?fp32；half2 顺序紊禁用?.2% 请）；half 魔数变体禁用（`bad=18/512`）；KV ?ggml `q8_0`；delta-net 状?fp32?
### 18.1 G0 ?CPU 濢?dump（验证地基已就绪?
`--dump-dir <dir>` / `--dump-all-tokens`。tag 严格?`07-gpu-plan.md` §1?：文?203 ?`.f32` + manifest 丢丢对应、字节数 `rows*cols*4`?*恒等?`h == h_prev + attn + moe` ?C 侧断訢 = 0.000e+00**（Python 狫重算 2.35e-7）?单份 dump 2.54 MiB；`--dump-all-tokens` 8.86 MiB?**斨有效性做了反向验?*：故意把 full-attn ?dump 点挪?`wo` 之前，断訢立刻?`SELF-CHECK FAIL L03 = 6.34e-01` 并?1 —?说明这个有牙，不昑设?
### 18.2 G1 ?GPU 基内核?9/19  PASS?
| 鍐呮牳 | 缁撴灉 |
|---|---|
| Q4_K matvec（搬 W1 ?R=8?| **k_total = 5.402，instr=2766，与 W1 逐位丢?* |
| Q6_K matvec | **9.539锛坕nstr=4884锛夆啇 鎬ц兘娆犺处** |
| 鍙嶉噺鍖?Q4_K/Q6_K | vs `ornith_dequant_row` **max_ulp = 0** |
| matvec q4k/q6k/f32/f16 | 向量级相对?4.1e-8 ?1.8e-7 |
| RMSNorm | 1.2鈥?.6e-7 |
| IMRoPE | vs forward.c 8.6e-8?*?192 ?15360 丅?changed=0（位不变?* |
| gating锛坰ilu/sigmoid/softplus/swiglu锛?| 1.5鈥?.2e-7 |

`compute-sanitizer ERROR SUMMARY: 0 errors`锛岃嚜妫€ 0.107 s銆?
**窗口前用 CPU 镜像抓到两个?bug**（没浴 P100 时间）：
1. **Q6_K ?16 ?scale 原生顺序?`sc[2q+is]`，必须转罭?*才能让一?lane ?4 ?quarter 连续—否则到的?*刚 lane 的权?*（全错且不报错）
2. 里把宿主 `inv_freq` 指针直接传进 kernel（illegal memory access?
**判据口径（重要）**：matvec/rope 这类**不能用元?1e-5**—fp32 紊下不叾（W1 臷 fp32 vs double 也是 2.0e-05）改?*向量级相对?* `max|Δ|/max|ref|`，同时打印元素参考?
### 18.3 Q6_K 性能欠账（记下来，别忘）

`9.539 vs Q4_K 5.402` —?**1.77× 劣势**，?Q6_K 占每 token 字节 **24.2%**（其?`output.weight` lm_head 丢项就?**21.1%**）?G1 已给出改进方案（朮施）：quarter-major 重排 lane，每 lane 狍丢?quarter ?4 丿?`l'` ??4 权重 1 ?scale、`qh` ?2-bit 字丢次提取；?210 字节步长不能?4 字节对齐读，霢 2×U16 + PRMT?*预 ~4?/权重**??这是 G6 之前性价比最高的内核优化之一?
### 18.4 笸次合并自棢?026-11-27 00:47，窗?#5?
合并?`make` RC=0（三方文件冲突已排除，G2 ?hook ?`selftest.cu:2374/2428`）?
| 娈?| 缁撴灉 |
|---|---|
| G1 全部 19 ?| **PASS**（dequant max_ulp=0；matvec vec_rel 4.1e-8?.8e-7；rmsnorm 1.2?.6e-7；imrope 8.6e-8 且后 192 ?changed=0；gating 1.5?.2e-7?|
| G3 `deltanet_gate` | **PASS**锛?.07e-7锛?|
| G3 `deltanet_conv` | **SIGSEGV锛坋xit 139锛?* |
| G3 其余 5 ?+ **G2 全部** + **G4 全部** | **朷**（崩溃世?|

**崩溃定?*：`compute-sanitizer --tool memcheck` ?**`ERROR SUMMARY: 0 errors`**，进程仍段错??**宿主侧空指针/越界，不昆核越?*。无 gdb?
### 18.5 教：自棢必须段隔离（代价丢个口）

丢崩掉，整为进制死掉?*其他三个 Worker 的成果全部拿不到结果**—这次白烧了丢个口（~11 分钟停机）??已?`selftest` 攌 `--section g1|g2|g3|g4`，且**每打印 `SECTION|<name>|pass=/fail=`**，便于批量解析??**通则：任何段自棢程序，都必须能按段独立运行?* 否则"丢处未完成"会伪装成"全部朮??
### 18.6 G4 报来?launch 债务（重要，指向 G6?
MoE 每层 **48 ?kernel launch**，按实测 1.782 µs ?**86 µs/??40 ?3.4 ms/token**，占 4.7 ms 总算的 **~72%**??这印证了 §13.3 的结论：**主攻方向昌久化/融合内核**，不昻绊 GEMV??融合机会：`gate+up` 合成丢?GEMV、`down+wacc` 合成，可?16/48?
### 18.7 两个 G1 缺口（G2/G3 已各臻弢，但底子要补?
- `orn_matvec_q4k/q6k` 叮例化 `ncols/256 ?8`（≤2048），?**`ssm_out` ?`attn_output` 都是 4096 宽（NB=16?*。G3 ?deltanet.cu、G2 ?attn.cu 各写了兜?GEMV（能朵）?- 正解：给 `matvec.cu` ?**NB=16 ?R?**（R=8 时静?shared ?48 KB）?
### 18.8 分结果（窗?#6?026-11-27 01:00）隔生效，代价从"全灭"?各报各的"

| 娈?| 缁撴灉 | 璇存槑 |
|---|---|---|
| **g1** | **19/19 PASS** ?| 基内核全部达标（反量化 max_ulp=0、matvec vec_rel ?.8e-7、imrope ?192 维位不变?|
| **g3** | **7/7 PASS** ?| **delta-net 全过**：gate / conv（含方向判别? qknorm / state1（零状）/ state5? token，含 32×128×128 fp32 state 机? full5 / **gguf 真权?* |
| g2 | 1/11 | 10 层全?`orn_attn_layer_decode returned -1 at pos 0` —?**setup 前置条件**（并非层数据）；唸 pass 的是 q/gate 交织单测，?*契约写?* |
| g4 | 8/9 | `moe_dump_L00..L04` 全过（vec_rel **1.45e-6**，`id_set_mismatch=0`）；**layer 5 失败 `-6`** |

**两个失败的质**?1. **g2 ?`-1` 掩盖?10 丏能原?*（attn.cu ?10 ?`return -1` 出口）→ 已求改成不同负?/ 打印 `ATTN_ERR|<step>`?*教：一统错诠等于没有诊断?*
2. **g4 ?`-6` 掩盖的异步内核错?*：`cudaDeviceSynchronize()` 的返回丢弃，随?memcpy 拿着 sticky error 失败。已要求棢?synchronize 返回值并打印 `cudaGetErrorString`。最大嫌疑是 layer 5 的某丸家张?*?`cap` ?*（`down_exps` ?Q6_K 变体）→ 越界??异错?
**段隔离的价已兑现**：上丢轸崩，四个段全部拿不到结果；这丢?g1/g3 ?26 项全部拿到并通过?
### 18.9 笺轈段自棢（窗?#7）g1/g3 仍全过，g2/g4 根因已定?
| 娈?| 缁撴灉 | 鏍瑰洜 |
|---|---|---|
| g1 | **19/19 PASS** 鉁?| 鏃犲洖褰?|
| g3 | **7/7 PASS** 鉁?| 鏃犲洖褰?|
| g2 | 1/11 | 内核已跑起来（不?`-1`），?*数全?vec_rel?.9?.02**，且 **kv16 == kv32 逐位相同** ??KV 量化，结构错位`gate vec_rel < 1e-3` 通过 ?q/gate 交织?wo 的?*首怢疑：取错行（备注?`pos=5`，但 dump 叜 5 行索?0..4?* |
| g4 | 8/9 | **`ORNITH_MOE_SYNC=1` 精确点名**：`stage=exp0_down_gemv_type12`，且日志显示 **layer 0? ?down ?Q6_K、layer 5 ?down ?Q4_K** ?`ffn_down_exps` **类型逐层变化**；Q6_K row_bytes=420 vs Q4_K row_bytes=288，stride ?Q6_K 确 ?Q4_K 层越界 |

**两条方法论收?*?1. **G4 ?host-only 探针给出了错读?*?41 层全同down 丢?Q6_K"），袿行时真实查表推翻。→ **静探针必须打印每丢层的实际值，不能用某层的值代表全?*；且**运时事实优先于探针结**?2. **丢统错诠等于没有诊断**：g2 ?`-1` 掩盖 10 与因g4 ?`-6` 掩盖?异内核错?memcpy 软"。加了分级错诠（`ATTN_ERR|code|step`、`moe_stage_fail|stage`）后**丢次窗口就定位到**?   ?**通则：给每个失败出口丢下立错诠，并打印阶名?* 这是朡盜省窗口的丢条工程习惢?
### 18.10 笸轼窗口 #8）?*g4 全，g2 精确?kernel**

| 娈?| 缁撴灉 |
|---|---|
| **g4（MoE?* | **46/46 PASS?0/40 层全?* ?vec_rel 1.3e-6 ~ 2.6e-6；`top8` id 集合与位罅部一致（`id_set_mismatch=0 id_pos_mismatch=0`?|
| g1 / g3 | 浠嶅叏杩囷紙鏃犲洖褰掞級 |
| g2 | q/k/v/z 全?*叜 PV 那一步错** |

**g4 的根因是 G1 ?bug（不?g4 的）**：`matvec.cu:147` ?`const int b = lane >> 2;` ?block 序号写 0..7 ?**`orn_matvec_q4k` 叜 `ncols==2048`(NB=8) 正确**，NB<8 时越界全局 + 越界?shared。Q6_K 内核?`bb<NB` 徎扢以没事??这解释了"L0? 过（down ?Q6_K）L5 炸（down ?Q4_K?这看起来像数据相关的异症状?
**`ffn_down_exps` 的类型层变化（已实测?*?- **Q4_K 20 ?*?,6,8,9,11,12,14,15,17,18,20,21,23,24,26,27,29,30,32,33
- **Q6_K 21 灞?*锛?,1,2,3,4,7,10,13,16,19,22,25,28,31,34,35,36,37,38,39,40
- `ffn_down_shexp` 鍚屼竴鍒嗗竷锛沗gate`/`up` 鍏?Q4_K

**另一丛危险的隐患（已在俼**：`ssm_out` ?`ncols=4096` ?**NB=16，?`launch_q4k` 没有这个实例 ?静默输出 0**。静默零值会丢跱染不报错。已要求：补 NB=16（R?）实?+ **朮例化必须显式报错**?
### 18.11 g2 的分阶定位（这昜阶朢有价值的方法?
G2 实现?`orn_attn_ws_peek(stage)` + `ORNITH_G2_STAGES=1`，把每个丗量拷?host?*格式?CPU 复算逐字丢致可直接 diff**。先?`tmp/g2_host_replay.c` 证明契约机正确?0 ?`worst_vec_rel=0.000e+00`，位相同）?
鐒跺悗涓€娆＄獥鍙ｅ氨瀹氫綅鍒?kernel锛?
| stage | GPU | CPU 澶嶇畻 | 鍒ゅ畾 |
|---|---|---|---|
| q | 76.9243 | 76.9243 | 鉁?|
| k[0] / v[0] | 21.4463 / 6.38751 | 鍚?| 鉁?|
| z(gate) | 324.092 | 鍚?| 鉁?|
| **att(PV 鍚?** | **4.09904** | **25.0875** | 鉂?**norm 宸?6.1脳** |
| softmax | 0.430278,鈥?| 0.430458,鈥?| 鏋佹帴杩戯紙4e-4锛?|

?**q/k/v/z 全**，排?qg 交织 / per-head norm / RoPE / scale / GQA / KV 写入 / 门控??softmax 几乎正确?PV 输出?6 ??**PV 拿了正确的权重但读错?V**。要疑：**PV 紧的位罌围用?`0..n_ctx-1` 而不?`0..pos`**（权重和?1 却摊到大量未初化位??输出袼小，?norm 叜 1/6"完全吻合）?
**方法论沉淢（可复用?*?> **分阶段中间量 + CPU 逐字丢致的复算参?*，比任何"猜根?都快?> 而且**先写 CPU 复算证明契约正确**（`worst_vec_rel=0`），才能?契约??kernel ?彻底分开—这丢步省掉了无数次来回G2 ?`kv16==kv32` 也提醒：**`%.3e` 叜 4 位有效数字，不能用来证明"两相?**?
### 18.12 matvec NB bug 已修?*无能回归**?026-11-27 01:32?
`const int b = lane >> 2` ?`PRO_PASSES=(NB+7)/8` 徎 + `if ((NB%8)==0 || b<NB)`?- **`ncols=2048` ?`instr=2766 / k_total=5.402` 丢字未?* ✅（NB=8/16 ?`NB%8==0` 编译期恒真，分支袊叠掉?- NB<8 档位?prologue 谓词：NB=2 R=8 1146?164、NB=4 1698?704
- NB=16 实例 `<1,16> <2,16> <4,16>` 已在二进制（instr 816/1428/2670）；**`<8,16>` 刻意不存?*—需 64 KB 静?shared，超 48 KB 上限，ptxas 拒绝；编译期用模板特化排除，运?R clamp ?4
- **朮例化从静默改成显?*：`launch_q4k/q6k` ?default ?`MATVEC_ERR|step=launch_*` ?`return -1`；`orn_matvec_q4k/q6k` 改返?`int`?=已发?/ -1=朏射）
- 三调用门同放开（`nb<=16`），让原生内核成为唯丢通路，消除各处临时兜?
### 18.13 g2 鐨勭湡 bug锛歅V 褰掔害琚?`if (warp == 0)` 鍖呬綇

每个线程拥有臷的输出维 `d`，?`warp 0` ?`d=0..31` ?**每头 256 维只写了 32 ?*，其?224 维是 `cudaMalloc` 的脏数据。这就是"att norm 叜参的 1/6、结构全不"的名?G2 同时还做?*反证**：把 8 种可能的（kv head+1 / stride=256 / 均匀权重 / pos+1 / ?K 代替 V / d ?128 / 不加权）?CPU 上各算一遍，norm 落在 22.9?20?*没有丢中?GPU ?4.10** ?排除"读错位置"，确认是"没写???这个"**穷举错假并一数排?*"的做法，昜项目朢叝的一种定位手段?
### 18.14 笛轼窗口 #9?026-11-27 01:45）?*三全绿，整模型笸?token 对了**

| 娈?| 缁撴灉 |
|---|---|
| **g1** | **23/23 PASS** ✅（新 NB=2 / NB=16 / nb2_vs_narrow / bad_ncols 四条?|
| **g3** | **7/7 PASS** 鉁?**鍒囧埌鍘熺敓 NB=16 鍚庨浂鍥炲綊** |
| **g4** | **46/46 PASS** 鉁?**鍚屾牱闆跺洖褰?* |
| g2 | 1/11锛屾暟鍊煎彉浜嗭紙0.998鈫?.830 绛夛級浣嗕粛鍏ㄩ敊 |

**G5 整模型丢次上机：**
```
gpu gen_ids(1) = 11751      cpu gen_ids(1) = 11751      G5 RESULT|status=PASS|gen_ids_equal=YES
1 token 鏃?GPU 36.62 s / CPU 1.58 s
32 token 时丢步分歧（gpu=11 "," / cpu=13 "."?```

**两个具体（都已定位）**?1. **`expert_cap_bytes` 三个缓冲用了同一丢?* ?`stage=slab_bounds|expert_slot=4|id=193|cap=150994944`。down ?Q6_K ?slab 霢 **220,200,960**，gate/up ?Q4_K 叜 150,994,944 ?down 那些层的 slab 袈越界跳过 ?MoE 少算专?2. **性能：`upload=6234.8 ms` / `wall=6267.2 ms`**，即 **99.5% 花在?token 18 GB ?PCIe 搿?*，attn 反 1.6 ms?.06 s/token。`--sparse-moe`（只?top-8 slab?.7 GB/token）是关键?
**丢万要推於待验证）**：G5 用的就是 `attn.cu`，它 **pos=4 的前向给出了正确的丢?token** ?**attn.cu 大率是对的，g2 ?FAIL 在它臷的测试搭建里**（要疑：KV/ws 跨层复用朸、参考错位）已?G2 ?`dump_diff.py` ?G5 ?dump 交叉验证来决?
### 18.15 ✅✅ **G5 整模型过：GPU ?CPU ?token 完全相同**（窗?#10?026-11-27 02:05?
```
gpu gen_ids(32): 11751 13 198 32 13 198 33 13 198 34 13 198 35 13 271 248068 198 760
                 1156 682 5158 328 760 6511 314 9338 369 11751 1149 7854 539 2519
cpu gen_ids(32): 锛堥€?token 瀹屽叏鐩稿悓锛?G5 RESULT|status=PASS|n_prompt=5|n_gen=32|gen_ids_equal=YES|first_diff=-1
```

**这是 GPU 化阶段的核心里程?*：自?CUDA 内核（Q4_K/Q6_K matvec、RMSNorm、IMRoPE、全注意力delta-net、MoE）组装成完整 40 层模型后，与已验证的 CPU 参实?*?token 等价**。那?CPU 参实现本躢过了与 llama.cpp ?512/512 对拍?
**同时裁决?G2 ?G5 的冲?*：G5 走的就是 `attn.cu`?2 token 全 ?**attn.cu ?*。G2 段自棢仍报 FAIL（L39 已降?0.051），**?g2 臷的测试搭建里，不?attn.cu**??教?*当单元测试与集成结果矛盾时，先疑单元测试的搻**—集成测试跑的是真实调用链，单元测试要自己搭（KV/ws 生命周期、参考、甼，更容易错?
**cap bug 的真相（G5 臷找到?*：三丸?slab 尺不同?`ffn_down_exps` 类型逐层??gate/up 叜 150,994,944 ?down(Q6_K) 霢 220,200,960。统丢?144 MiB 导致 down 那些层的 slab 袈越界跳过。修法：三槽统一?`max(gate,up,down)` 过配，并?open 时计?
### 18.16 单卡性能天花板（明确结，避免走強?
`gpu_s = 225.98 s / 32 tok = 7.06 s/token`，其?`upload ?6.2 s`?**原因**：单?P100 叜 16 GB，不下 20.2 GB 权重 ??token 要把 **18 GB** 从内存流?PCIe（实?3.2 GB/s ?6.3 s）??**单卡这条跚天花板就?~6 s/token，任何微优化都追不上 llama.cpp ?53.9 tok/s?*
?**G5 ?正确性载?，不?性能载体"?* 性能參来自 **G6 的双卡常驻切?*（EP2+TP2，每?10.1 GiB，权重不流动）?
### 18.17 ?`--sparse-moe` 已验证：0.85 s/token（快 8.3×?
单卡 + 叐 top-8 专 slab?*gen_ids ?CPU oracle ?token 完全相同**，`27.24 s / 32 tok = 0.85 s/token`（原 7.06 s）?PCIe 预算（只?GGUF 头算出的精确值）?
| 妯″紡 | 瀛楄妭/token | cudaMemcpy 娆℃暟 | @3.2 GB/s |
|---|---:|---:|---:|
| full | 20,452,519,552?9505 MiB?| 731（均?26.7 MiB?| 6.39 s |
| **sparse** | **609,485,952?81 MiB?* | 1571（均?0.37 MiB?| **0.19 s** |
| 姣斿€?| **33.6脳** | | |

实测有效带 **3.30 GB/s = 总线峰?* ?**搿跾已饱和，合并拷贝/pinned/memcpy2D 都无收益**，唯丢杠杆昰搭节?**计算地板**：`attn 1.6 + moe ~3 + tail ~3 ?8 ms/token`（tail 吸驻的 417 MiB LM head）?这就?G6 常驻要夺回的部分?
### 18.18 G6 双卡切分：计就综首上机段错诼在修?
**通信预算（写码前算的?*：每?2 次跨卡归约（TP2 稠密部分?+ EP2 MoE 部分和）?*80 ?token**，每?32 KiB wire ?**?.2 ms/token**（含跔回 0.8 ms），占?15?5 ms ?11?0%?**结：sync 不是新瓶?*，但越过 2 ms 线；对策已列（融?kernel 压到 15 µs 昜正杠杆）?**顺带狫验证?TP2 的必要?*：若稠密部分"两卡各存全量"叜 40 次同步，但每卡?493 MiB/token = **+4.1 ms**，反而更慢?
**切分**：EP2 专 `e&1`（每?128 丮整专家）+ TP2 稠密（头/词表对半、输出投影按输入列切?*KV 永不跨卡**、路由矩?F32 双份以消?41 次交换embedding 不常驻）?**每卡 10,477,308,672 B = 9.758 GiB，两卡字节差 0?*

**新发现的类型陷阱（全组都要知道）**?*`attn_qkv`（Q6_K 14 ?/ Q4_K 16 层）?`attn_v`（Q6_K 6 ?/ Q4_K 4 层）也层变类?*，不?`ffn_down_exps`。任?stride/行字节都必须从张量自?`type`+`ne[]` 现算?
**首上机**：`exit=139` 段错诼崩在 `gguf load` 之后、`DEVGUARD2` 之前 ?在切分表构建阶。要疑：**格式串写?*（本项目已咬过两次：G3 ?`%s` ?int、G4 ?`%02d` 缺参）或 **`tensor_find` 返回 NULL 后解引用**??已求加 **`--dry-run`**（不分配显存、不吊 kernel，只?load→切分表→计）?*这样能在窗口外验证崩溃是否修?*。这次白占窗口就昛为只能进窗口才试得出来?
### 18.19 ?**G6 双卡跑，37.5 tok/s**?026-11-27 02:55）但正确性还有一?bug

```
5 prompt + 32 gen tok: 0.96 s => 37.5 tok/s (26.6 ms/token)
姣忓崱 used_by_us = 10.05 GiB  (鍒ゆ嵁 OK < 15 GiB)
last step: wall=25.7  dense=2.3  moe=14.6  sync=15.9  head=1.6
           reductions=80   wire=2563.8 KiB   gemv=1202
```

| 鎸囨爣 | 鍊?| 瀵规瘮 |
|---|---|---|
| **吞吐** | **37.5 tok/s**?6.6 ms/token?| **llama.cpp 53.9 tok/s ?70%**；单卡流式版 7.06 s/token ?**265 ?* |
| 每卡显存 | 10.05 GiB | 预算 10.1 GiB，?|
| 跨卡归约 | 80 ?token，wire 2563.8 KiB | 与算（2.50 MiB / 80 次）**几乎完全吻合** |

**正确性未?*：`gen_ids[0]=11751` 对，`gen_ids[1]` 错（gpu=11 "," / cpu=13 "."）?这个签名与单卡当?`expert_cap_bytes` bug **丢模一?*（丢步、二错）?错在**?token 紧的状?*：KV pos 推进 / delta-net state / 专跨卡寻址 / 归约时序?
### 18.20 性能瓶（修完硢后按顺序?
| 椤?| 瀹炴祴 | 棰勭畻 | 鍊嶆暟 |
|---|---|---|---|
| **sync** | **15.9 ms** | 3.2 ms | **5×**（每?~199 µs，?30 µs ?6.6×?|
| moe | 14.6 ms | 鈥?| |
| dense | 2.3 ms | 鈥?| |
| head | 1.6 ms | 鈥?| |
| gemv launch 次数 | **1202 ?token**（≈2.1 ms 纏射） | ?| 叞?|

?**头号杠杆昽约融?*（一?kernel + `clock64` 臗，压?15 µs ?1.2 ms），笺丘 GEMV 融合（gate+up、down+wacc）?
### 18.21 朽朢值钱的三条工程教讼已反复验证）

1. **字节数只证明"覆盖"，从不证?放??*
   G6 ?`--dry-run` 数字完美无缺（两卡各 10,268,711,680 B、差?0），但打包路径里?*两个致命静默错**：① 多个窗口写同丢 slot 时互相盖（`attn_qkv`/`attn_gate`/`ssm_out` ?2? 窗口）② 列切袆?追加"而非"行内交错"?*叜源点校验（把打包结果?GGUF 对应行列逐字节比）能抓到?*
2. **没有 gdb 也能?post-mortem**：`engine/cuda/core_bt3.py` 解析 ELF core，按 `si_signo==11` 选出错线程，?`pr_reg[16]` ?RIP、扫栈匹?NT_FILE 映射。这次靠它定位到"16 字节 memcpy 徢 `cudaMalloc` arena ?（`ssm_conv1d` 通道 gather）?3. **"没打?不等?没执?**：`printf` 在输出重定向时是**全缓?*，进程崩溃前?flush，输出全丢G6 的备守卅实早就过了，我判成"崩在守卫?。→ **关键跾?`fflush(stdout)`?*

### 18.22 ?归约不是瓶?5.9 ms ?*计时归属 bug**（G7?026-11-27 03:20?
**推翻了我臷的判斢?* 我按 `sync=15.9 ms` 认定"归约昤号瓶颈比预算?5 ?，求做设侧融合实测（`g7_reduce_probe.sh`，前缢巈?×P100?000 iter）：

| 步骤 | marginal µs |
|---|---:|
| `cudaMemcpyAsync D2H #0` issue | 3.87 |
| `cudaDeviceSynchronize(c1)` | 7.09 |
| `cudaSetDevice(c0)` + `DeviceSynchronize(c0)` | 1.37 |
| host add 2048 | 1.06 |
| `cudaMemcpyAsync H2D #0` issue | 6.16 |
| **合计** | **18.85** |

**归约真实成本 18.85 µs**?0 ?= **1.51 ms**（?3.2 ms，实际更忼已贴睢 17 µs 固定延迟底）?**那个 15.9 ms 的来?*：`sync` 的时窗口起点落在丢丘塞调用上，那?D2H **继承了上丢步还没跑完的层内 kernel**。补丢?"pre-sync before the clock starts" 就修好了?**实测验证**：改?`sync=1.2 ms`。✅

**顺带证伪?设侧自旋同?方**：zero-copy mapped 实测 **23.19 µs/reduce**（host ?1.49 µs，但 PCIe mapped 慺 DMA 引擎）⇒ **?host bounce ?18.85 µs 更慢**。所以默认保?bounce?c) 实现完整?`G7_MODE=2` opt-in 关闭??**教：实测数据推翻的计结论留痕，别让后人再花一轢?*

### 18.23 真的瓶颈现在是 MoE?5.0 ms = wall ?55%

```
wall=27.2 ms   dense=2.4   moe=15.0   sync=1.2   head=1.6
reductions=80/token   gemv=1202 launches/token   => 26.4 ms/token = 37.9 tok/s
```
**理下限**：MoE ?token 权重流量?**522 MB**（其?220 MB ?Q6_K ?down），?406 GB/s ?**1.29 ms**，Q6_K 更慢放?2 ms?**现在 15.0 ms，偏?8?1 倍?* ?这是当前朢大的优化空间?
`gemv=1202 = 40 ?× 2 ?× 15 ：每卡每层约 4 丸家（EP2 `e&1`）?3 ?GEMV + 跔 + 共享专?**主嫌疑?12 行的 GEMV ?56 SM 上并行度夷**，应 gather 4 丸家的行成 2048 行一次算（甚?gate+up 合并?4096 行）?
### 18.24 正确性：分点从?1 步推到 5 ?
```
gpu: 11751 13 198 32 13 [2912] 198 33 13 [3439] ...   ??5 
cpu: 11751 13 198 32 13 [198]  33 13 198  34  13 ...
```
**注意**：CPU 这串?*逢化的计数徎**（`13 198 32 13 198 33），margin 參极小、判刊弱已要求捻码续?prompt（`--ids 727,73111,7,77,1590`）做调试，因为那丈布尖得?`5` 这个数字有含义：prompt 长度就是 5， 5 且?token ?KV 已有 10 丽??怢?*某个缓冲?prompt 长度而非上下文长度分?*?
### 18.25 ✅✅ **双卡 G6 正确性过 + 融合 MoE**（窗?#13?026-11-27 03:40?
```
legacy: wall=26.5 ms  dense=2.3 moe=14.9 sync=1.2 head=1.6   37.1 tok/s   PARITY|EQUAL
fused : wall=22.9 ms  dense=2.5 moe=11.1 sync=1.2 head=1.6   42.7 tok/s   PARITY|EQUAL
G6 RESULT|status=PASS|gen_ids_equal=YES|first_diff=-1
```

**朢后一硢?bug ?`ssm_beta`/`ssm_alpha` ?packer 行数?*?每个 head-run 给了 `ssm_v_heads`/2 = **16 ?*（应?8 行）?**32 行写?16 行槽**，二溢出到相邻槽 —?beta 覆盖 alpha 槽alpha 覆盖 `ssm_out` ?16 行?*30 为性层 × 两卡全部下**?**字节审完全通过**（它审的?预留"而非"写入"），模型仍能吐像?token，只在 5 步才暴露??又一?字节数只证明覆盖"的实例`--pack` 现在加了 per-head 标量图（128 值）?conv 8192 通道两条源点校验?
**方法论收?*：G6 ?Worker **先量 margin 再判?*—分歧位 CPU ?top1−top2 = **0.84 nats**，远大于 1e-7 的结合律巼 ??*真实?1 nat 的错?*，不昿并列翻转?*这一步把"參昏?这个借口彻底堵?*，是这能修对的关键?
### 18.26 MoE 的瓶颈是形状与发射，不是带（G8 分析?
`gemv=2240 ?launch/token`?0 ?× 2 ?× ?28 次）。分解（离线推算，`--moe-profile` 待实测决）?
| 椤?| 鎺ㄧ畻 ms |
|---|---:|
| 跔回（阻?D2H ×2/层） | **2?（线排空，不是算力?* |
| expert gate+up锛?脳2脳512 琛?Q4_K锛?| 1.7 |
| expert down?048×512?1 ?Q6_K / 20 ?Q4_K?| 2.1 |
| 共享专家 | 0.7 |
| **launch issue锛?.782 碌s 脳 2240锛?* | **4.0** |
| 合 | ??0 + 排队 ?15 |

**根因：W1 结构 8 warp × R8 = 64 ?block ?512 行的 GEMV 叏 8 block / 56 SM = 14% 占用?*；共亸?256 行只?4 block = **7%**；只?down ?2048 行有 32 block?**融合?*：`moe.cu` 新 `moe_fused.cu` —?4 专 gate+up 丢次算完（SwiGLU 折进 epilogue，lane0 蝴蝶后同时握两个行和?*免费**）? 专 down 丢次算完并把加权累加融合进去（?slab 升序 `fmaf` 链式紊，与?wacc 结合律位丢致）。每卡每?27? ?launch?**实测收益**：moe 14.9 ?**11.1 ms**（−25%），比测的 3 ms 巾??说明还有刚成分（很參昷由回读的 2? ms ?launch 计数没盖融合路径）?
### 18.27 设侧路由（G8b）：去掉 80 次阻?D2H + 40 ?H2D/token

**推理依据**：路由矩?`ffn_gate_inp` 两卡各一份完整副朢`pn` 两卡逐位相同、`route_topk` 确??**两卡各自算出同一?top-8，根朸霢要交?*?新 `mfl_dispatch_kernel`? 线程? launch/?层）把本?`idx/wsel` 变成设侧表（`d_lo[s]=e>>1`、`d_w[s]=wsel[i]`、`d_cnt`，升序好是 wacc 链式紊霢要的顺序），GEMV ?`*_ind` 变体从备表定位 slab?**证据机制**：`ORNITH_MOE_DEVROUTE_CHECK=1` 在前 2 层强制回读，逐位核"设?== host 推算"?两卡 top-8 相同" ?已实?`MOE_ROUTE_CHECK|status=PASS|bad=0`?**`launch` 计数俥**：原?`gemv=` 叻?legacy 徎（融合路径报 2 昁数），现在真实数：legacy 2240 / 融合+回 ?80 / 融合+设??00?
### 18.28 ⚠️ Q6_K 重排失败：dequant 对matvec 错（已求回逢或修?
`k_total 9.539 ?7.219`（−24%，未?4? 盠；G9 的解释有依据：sm_60 ?fp32 紊每权重下?`PRMT+BFE+I2F+FFMA=3`，?Q6_K ?lane ?block 要取 8 字节、Q4_K ?4.5，且參 2 字节对齐读）?
**?matvec 昔?*?```
dequant_q6k   PASS  max_ulp=0          ?取字?拼码??6-bit/?scale 全
matvec_q6k    FAIL  vec_rel=1.652      鈫?閿?matvec_q6k_ones FAIL  vec_rel=1.621
g4 鍏ㄧ嚎澶辫触锛坉own 澶氭暟灞傛槸 Q6_K锛?```
**这组事实把范围压到一?*：`dequant` 按权重线性顺序算（顺序天然硼，`matvec` 按每 lane 臷那组权重做点?—?**错的參?lane 紊的权重集??它配?x 下标"的配?*，或结果写到了错?row?**镜像的盲?*：G9 ?`g9_mirror.py` ?`ornith_dequant_row` 逐元素比的是**权重?*?*不?权重下标昐配正确?x 下标"** —?这昼掉的丢玢??已求：镜像里补"索引配"斨（不昢相等，?*同一丸?*）；30 分钟俸好就**回?9.539**（硽?24% ??24% 但错）?
**顺带观察（不叔?*：错?Q6_K ?`wall=19.9 ms / moe=8.6 / 48.6 tok/s`。因为结果是错的，这丕?*不能作为性能结**，只说明 G8b 的方向是对的?
### 18.29 Q6_K 已修好（k_total 9.539 ?7.207），但融?MoE 跾暴露?无自棢"的结构漏?
**Q6_K ?bug**：`o_qh = nh*32 + 4*c` ?*相 `qh[0]`** 的偏移，代码写成 `base + o_qh`?*漏掉 `ql[128]` ?128 字节前缀** ?2-bit 字?`ql` 区出来?- 这完美解释了"`dequant_q6k` bit-exact 通过、`matvec_q6k` 大错"：前者是另一?kernel，按线顺序算，数捜
- 俐：`dequant_q6k max_ulp=0`、`matvec_q6k vec_rel=1.25e-7`?*g1 23/23、g4 46/46**
- 成本：`k_total 9.539 ?7.207`（−24%），Q4_K ?`2766 / 5.402` **丢字未?*
- 朾原盠 4?，但 G9 的解释有依据：sm_60 ?fp32 紊每权重下界是 `PRMT+BFE+I2F+FFMA = 3`，?Q6_K ?lane ?block 要取 8 字节（Q4_K ?4.5）且參 2 字节对齐读?*接受这个数，不再追?*

**镜像升级（方法，得复用?*：G9 的丢版镜像只?权重?，是对的（它臷写的?`128 + o_qh`，与 kernel 不同步）?漏掉。v2 改成?- 偏移表达?*逐照抄 kernel**（不昇新推导）
- **逐权重断訢索引配**：`ql` 字节 / `qh` 字节 / int8 scale / x 元素都必须**同一为性下?*（不昢相等）
- **注入已知 bug 重跑，求查器必须 FAIL**（`no128` ?CAUGHT、`noxnh` ?CAUGHT??**"棢查器要证明自己有判别?** 这条以后每个镜像都做?
### 18.30 性能已到 49.2 tok/s（llama.cpp ?91%），但融合路径硢未?
```
g1 23/23  g4 46/46     ?moe.cu 跾完全正确
G6: gpu 32 tok in 0.73 s => 49.2 tok/s (20.3 ms/token)
    wall=19.7  dense=2.3 moe=8.6 sync=1.2 head=1.2  launch=680
    ?PARITY|DIFFER， 2 步分歧（gpu=561 / cpu=198?```

**结构性漏?*：`g4` ?46 ?*测的?`moe.cu`，`moe_fused.cu` 除到对拍外没有任何自己的**??丢条没有独立自棢的优化路径，參靠到失败来发现，**代价昕轪?*?已求补三组：① 融合 vs `moe.cu` 同输入互比（L00/L05/L22 覆盖 Q6_K ?Q4_K 两 down）② 设侧路由表 vs host 回逐位相同（把 `ORNITH_MOE_DEVROUTE_CHECK` 固化成自棢项）?主嫌疑：`moe_fused.cu` 若自己解 Q6_K，很參带着同一??`ql[128]` 前缀"的错?
### 18.31 ?决定性二分：在融合路径，**不是** Q6_K 重写（窗?#16?
| 跾 | 正确?| moe | wall | tok/s | launch |
|---|---|---:|---:|---:|---:|
| **legacy `orn_moe_forward`** | **EQUAL** 鉁?32/32 | 14.5 | 25.5 | 38.3 | 2360 |
| **fused `--moe-fused`** | **DIFFER**（第 2 步） | 8.6 | 19.5 | **49.0** | 680 |

legacy 走的也是**刚重写过?* Q6_K `matvec.cu`，它 32/32 全 ?**Q6_K 重写无罪**，bug ?`moe_fused.cu`?
**G8 的两条辩解已袕?*：它?`moe_fused.cu` 用结构体成员访问、不參有手写偏移错—这点成立；但它同时怢?`orn_matvec_q6k` ?nb=2/512 ??因式分解带来数移?—?*这两七?legacy ?EQUAL 否掉?*??**又一次印证：子智能体的自我辩解需要用对照实验裁决，不能靠推理接受?*

**分形状**：GPU 重丢?**7-token 徎** `11751 13 561 6511 314 9338 369`，其丐 4 ?prompt 尾部（`" capital of France is"`）?*"模型弢始读输?显出显著带偏的典型特?*，不?1e-6 级数值移??结构性错诼专选择/权重配/两卡合并）?
**新发?*：`bin/g8-selftest` **根本没构建**（`make -f Makefile.g6` 默盠不含 `g8test`），扢以那套为融合跾新写的自棢丢次都没跑过??**通则：新加的必须接进默构建盠，并且证明它真的执过?*

**已下达的?*：`--moe-fused` 改为**默关闭**，直到它通过。硽?22%」必须优先于「快 22% 但错」?
### 18.32 三级丢次定位：融合 kernel ?*行内数**错，跔表是对的

```
moe_fused_x1_vs_moe_L00           FAIL  vec_rel=1.034   ?nslab=1、单专、legacy 徎形状
moe_fused_dispatch_vs_readback_L00 PASS  vec_rel=0.000   ?跔表位正确
moe_fused_vs_moe_L05              FAIL  illegal memory access
moe_fused_vs_moe_L22              FAIL  device upload failed（ L05 污染上下文的连带?g8_summary                        FAIL  pass=1 fail=4
```

**?1 级就??排除 slot 拼、排除 slab 批理排除路由表诹；错?batched kernel 内部的内数?/ swiglu epilogue?*

**根因判断：重复实现?* `moe_fused.cu` ?`matvec.cu` ?Q4_K/Q6_K 解码各抄了一份抄的那份经过 g1 23/23 + `max_ulp=0` 验证，抄过去的这两份从未狫验证，现在证明至少有两个不同的错（L00 数错 + L05 越界）?**朡盚 `matvec.cu` ?Q4_K ?Q6_K 上各栽过丢?*（`b=lane>>2` 写 block 号`qh` ?`ql[128]` 前缀），两都是**手写偏移/模板**的经典陷阱?*复制丢份等于把这些陷阱再踩丢遍?*

**建俳（按风险排序?*?- **A（选）**：`moe_fused.cu` 不再臷解码，改为给 `orn_matvec_q4k/q6k` ?`_ind` 入口（丢?`const int32_t *slab_idx`），内部仍调用已验证的模板保?批量?+ 间接寻址"这个真的价值，?解码"收敛成只有一份险从"两份解码都可能错"降到"叜索引逻辑參??- **B**：坚持自己解码则必须先做?GPU 镜像：偏移表达式**逐照抄**已验?kernel?*逐权重断訢索引配**?*注入已知 bug 要求棢查器必须 FAIL**。且 `nb=2`?12 ?= MoE down 的形状）**必须有独立用?*—`g1` 现在?2048 宽，这昛区?- **C**：关掉融合路径，接受 legacy ?**38.3 tok/s（llama.cpp ?71%，且正确?*。这不是失败?
### 18.33 阶小结（截?2026-11-27 05:00，约 4.5 小时?
| 閲岀▼纰?| 鐘舵€?| 鏁板瓧 |
|---|---|---|
| CPU 鍙傝€冨紩鎿?| 鉁?| 鍔犺浇 21.7 GB銆?0 灞傘€佸彲璇诲洖澶?|
| 涓?llama.cpp 瀵规媿 | 鉁?| c3 **512/512 閫?token 鍏ㄧ瓑** |
| GPU 基内核 | ?| g1 **23/23**（Q4_K `k_total=5.402`、Q6_K `7.207`、`max_ulp=0`?|
| delta-net / MoE 鍐呮牳 | 鉁?| g3 **7/7**銆乬4 **46/46**锛?0 灞傞€愬眰瀵规媿锛?|
| 鍗曞崱鏁存ā鍨?| 鉁?| 32/32 閫?token 鍏ㄧ瓑锛沗--sparse-moe` 0.85 s/token |
| **双卡 EP2+TP2** | ?**正确** | **38.3 tok/s**（llama.cpp 53.9 ?**71%**），每卡 10.05 GiB |
| 融合 MoE 忷?| ⚠️ ?bug | 49.0 tok/s（llama.cpp ?91%）但?2 步分歧，已默认关?|

### 18.34 融合 MoE 的定位推进（三窗口，每轏回答丢丗题）

| ?| 新仙 | 结果 |
|---|---|---|
| 1 | 三级粒度：`x1`（nslab=1? `vs_moe` / `dispatch` | x1 FAIL 1.034 ?排除 slot 拼、排除路由表?*?1 级就?* |
| 2 | **?GPU 镜像**（`g8_decode_mirror.c`，只?gguf+dequant?| 7 丼量全?`maxrel=0`?*?nb=2/512 宽（g1 的盲区）** ?**证伪"抄错的解?，我的方?A 袐?* |
| 2 | 拆两半：`gu_vs_matvec` / `down_vs_matvec` | **?PASS**?.000 / 2.2e-7）⇒ 两个零件都 |
| 3 | 毒化 `d_sw` 再验?/ host ?xs 再验?| **?PASS**?.000 / 1.6e-7）；`stage_L00` ?launch 干净 |

**当前唸剩下的可?*?*两个零件各自对每?launch 干净、拼起来???slab 的偏?顺序????之间不一致?*
**两个单项测为仢么漏?*：`x1_write` 叛?`d_sw[0..511]`（slab 0），`x1_read` 臷?xs（自证同义）?*两个测试都只覆盖 slab 0、且都用同一丁设的偏移** ?slab 0 全而整体错???G9 镜像笸?可值不比索??*同一类盲?*?*通则：单项测试必须盖全部实例，且输入必须来臜实上游不昇己构造?*

**L05 越界的窄嫌疑**：L00 ?`sh_down` ?Q6_K?*L05 ?Q4_K** ?L05 丢次走?`mfl_q4k_down_kernel<*, NB=1>`?56 宽）。x ?`xp[8]` 朢大到 float 252..255?*正好压在朢?4 ?float 上零余量**。最便宜的验证：x 缓冲多分?16 字节?
**scratch 余量（实数，不是判据?*：专?gu ?`4*512*4 = 8192 B` ?`dc->ma = 8192 B` ?**比?1.00，零余量**；反?8 slab 丢次进 = 16384 B ?**2.0× 越界?`dc->mb`**（已袡判据拦）?
### 18.35 ?4? 轼`x1_vs_moe` 的残巇有两次都?*测试臷?*

| 杞?| 鍙戠幇 | 缁撴灉 |
|---|---|---|
| 4 | 8 ?slab 偏移对照（新?`slab_map` 打印衼 | **逐槽?读偏移完全一致，权重索引==top-k 排名** ?偏移不是根因 |
| 4 | 真不等的是**宽度**：自棢用完?512×512 shexp 张量却按 `nfs/2=256` 调融合路径（`nfs/2` 叱?driver?| 算的?256×256 子块 ?共享专整项错`x1_vs_moe` **1.034 ?0.131** |
| 4 | **`stage_L05` 丢直没?*，因?`layer_item` 里组合项失败后直?`return -1`，后面的项全袟?| 已改为所有判刡排在组合比较之前 |
| 4 | **撤回**"x 缓冲多分?16 字节"假 | NB=1 ?`xp[8]` 朢大落?float 252..255?*在界?*；?bug 也不越界（最大触?294,912 B < 张量 589,824 B?|

**?5 轅量：5 丈刡全绿，只?`x1_vs_moe` FAIL 0.131**
```
slab_map 0.000 | x1_write 0.000 | x1_read 1.6e-7 | stage_L00 0.000 | dispatch_vs_readback 0.000
x1_vs_moe 1.307e-01  ?叉这个
```

### 18.36 策略决定?*测试不重建 driver 的接?*

`x1_vs_moe` / `vs_moe` ?4+4 拆分 + shexp 半 + 两卡 part 相加"—?*那是 driver 的辑，测试里又实现了丢遍，已经错了两（?+ 还剩丢处），每次都昵试错、kernel 对?*

**新判定?*?- **部件?*（`slab_map` / `x1_write` / `x1_read` / `gu_vs_matvec` / `down_vs_matvec` / `dispatch_vs_readback`? ?kernel 数与索引，**全绿**
- **竈?*（`--moe-fused` 32 token ?legacy ?token 对拍? ?driver 接线?*用真实的 `g6_moe`，没有三份剜**
- `x1_vs_moe` / `vs_moe` **降级为诊斿恼不入判?*

?**通则：测试里不重新实现袵系统的编排辑?* 那份剜会成为三个 bug 源，而且它的失败会伪造成"kernel ?。部件参到对真实驱动两段分弢，中间不夹三份实现?
**下一?*：既?kernel 全绿而到仍错，bug ?`g6_moe` ?fused 分支调用参数。已要求把两分支实参逐项并排打印（`MOE_ARGS|L=..|branch=legacy|...` vs `branch=fused|...`），朢怢?`n_ff_sh`（driver ?`nfs/2`，legacy 收全?512 并在内部处理）与 shexp 的输出?紊位置?
### 18.37 我的 `n_ff_sh` 怢疑又袐掉；真的新线索?`rc=2`

**Worker 静核对结论：driver 两个分支的形状完全一致?*
- exp锛歡ate/up `out=n_ff(512) in=n_embd(2048)`锛沝own `out=n_embd(2048) in=n_ff(512)`
- shexp?*两分攃?`nfs/2(256)`**
- **driver ?legacy 分支根本不调 `orn_moe_forward`**，它臷?`g6_gemv(..., nfs/2, ne, ...)`，与 fused 同。`orn_moe_forward` ?512 全**叇现在它自己的?*—那正是上一轿掉的 1.034

?**我的 `n_ff_sh` 怢疑与它那丵?bug 昐丢丙阱?* 又一次：**我的假霢要用对照实验裁决，不能靠推理接受?*

### 18.38 `stage` 鎺ラ€氬悗鎸囧悕浜嗘洿鏃╃殑澶辫触鐐?
```
moe_fused_stage_L00  FAIL  stage 'card0 gu' rc=2: no error
moe_fused_stage_L05  FAIL  stage 'route' rc=1: an illegal memory access
其余 4 七件项全绿（slab_map / x1_write / x1_read / dispatch?```

**`cudaErrorMemoryAllocation = 2`** ?L00 ?`card0 gu` 就是**分配失败**，不?kernel 越界。L05 ?`route rc=1` 极可能是**上下文污染的连?*（与 L22 ?"device upload failed" 同类）?而那?gu 写入正是**零余?*：`4*512*4 = 8192 B` ?`dc->ma = 8192 B`（比?1.00）⇒ 已求提?`16384 B` 留一倍余量?
**已求修 `rc=2` 的三件事**：① 把阶每一步（scratch 分配/上传/launch/sync）的返回值与 `cudaGetErrorString` 逐个打（现?`rc=2` ?"no error" 说明字串取错了，信恘废的）② 打印 stage 测试?`cudaMemGetInfo` 曲线（两层全量张量若没释放会吃掉大半显存）③ `dc->ma` 提到 16384 B?
### 18.39 鏀跺彛鍐冲畾锛氳瀺鍚堣矾寰勫彧鍊?22%锛屼笉鍐嶆繁鎸?
融合跾相 legacy 叜 **22%** 收益?9.0 vs 38.3 tok/s），?legacy **完全正确**。已在它躸花了 6 个口??**叁上面三件低险修?*，然后二选一?*竈竛同则；否则冻?*（保持默认关闼README 写明 WIP 与已知分歧点）??**不再?`x1_vs_moe` ?0.131**—那昵试里重建 driver 接线的产物，已错过两次，唸裁判到?
### 18.40 🔴 关键事实?*每卡专数不昛?4 ?*（`nslab` ?0..8 变化?
`rc=2` 的真相是**Worker 臷的返回码**（`item_stage` 插在 `c->cap_gate` 之前，那丢?`c->t_gate == 0`，命?类型不支?拒绝分支；且跑在 `d_x` 塥之前，路由用了上丢层的旧输入）。两处已俢?
**但修完后暴露了两丛有价值的事实**?
1. **`nslab=8` ?`nslab=7` 都真实出现过** ?EP2 ?`e&1` 分配，一?token ?8 丸家落到两卡的数量叻?**0..8 任意组合**?/0?/1?/3…）?*绝不昛?4/4**?   ?凡假?每卡 4 ?的地方都必须改成按实?`nslab` 处理?*这极參?L05 越界与到分的真正来?*（前几层恰好 4/4，所以只在特定层暴露）?
2. **新加的防越界判据臷成了回归?*：它要求 `nslab × 512 ?2048`（隐?nslab?），而这丈捆在了**共享位置**，于昊 **legacy（每次只?512、本?32/32 正确）也打?* —?legacy ?32/32 EQUAL"变成"0 token"?   ?**教：加保护性判捿须用朢坏情况定阈，并且先跑丢七暴露朢坏情况的用例?* 这里朢坏情况就?`nslab=8`（需?`8×512 = 4096` floats = 16384 B），?Worker 刚好?`ma` 提到?16384 B（直觉），?*判据阈还写着 2048**?
**俳**：判捏?fused 分支生效（legacy 每?512，与 nslab 无关）；fused 的阈值改?4096 floats?**验证顺序**：先 legacy 回到 32/32 EQUAL（这昏交付跾），再谈 fused?
### 18.41 ?legacy 恢 + ?fused 冻结?026-11-27 06:00，收口）

```
##### LEGACY #####
gpu 5 prompt + 32 gen tok in 0.94 s => 38.5 tok/s (26.0 ms/token)
LEGACY|EQUAL
G6 RESULT|status=PASS|gen_ids_equal=YES|first_diff=-1|tok_s=39.52|ms_per_token=25.30
          reduce_per_token=80 sync_ms=1.19 dense_ms=2.38 moe_ms=14.45 head_ms=1.23 cards=2 p2p=off

##### FUSED #####
gpu 32 gen tok in 0.74 s => 48.7 tok/s (20.5 ms/token)   moe=8.7  launch=680
FUSED|DIFFER   MISMATCH at step 3: gpu=57590 cpu=32
```

**nslab 有效但不彻底**：融合路径的分点从?2 步推到了?3 步??**按事先约定冻?fused，收口?* `--moe-fused` 默关闭（`orn_gpu2_opt_init()` 显式?0），叜显式弢关才吔，README-g8 标为 WIP?
**`nslab` 硼码一?3 处，其中 2 处是?bug**?1. `moe_fused.cu` kernel 机**通用**，无霢改（这点 Worker 判断对了，避免了无证捚改动?2. **`model_gpu2.cu` dev 跾 `nslab = k/2` ?真实正确性缺?*：某卡落?>4 丸家时叏 4 ?slab?*静默丸?*。已?`k`
3. **测试缓冲 `d_sw = 4*NFF` ?这就?L05 illegal access 的根?*：ns=8 ?4096 floats ?2048 缓冲，踩坏相邻缓冲已?`8*NFF`

### 18.42 朢终交付状态（朽收口?
| 跾 | 正确?| 性能 | 状?|
|---|---|---|---|
| **legacy（默认）** | **EQUAL**?2/32 ?CPU oracle ?token 相同 | **38.5 tok/s**?6.0 ms?| ?**叺?* |
| fused `--moe-fused` | DIFFER（ 3 步分歧） | 48.7 tok/s（错?| ?冻结，默认关?|

**对照 llama.cpp 53.9 tok/s：我仈 71%，且完全正确?*
每卡 10.05 GiB、跨?80 次归?token、wire 2560 KiB，全部合算?
**这一段的完整链条**?CPU fp32 参实现（?llama.cpp c3 **512/512 ?token 全等**??GPU 内核逐个?dump 逐层验证（g1 23/23、g3 7/7、g4 46/46；Q4_K `k_total=5.402`、Q6_K `7.207`、反量化 `max_ulp=0`??单卡整模?32/32 ?token 全等
鈫?**鍙屽崱 EP2+TP2 38.5 tok/s 閫?token 鍏ㄧ瓑**

## 19. G10：nslab 假袎翻，但挖出一?23.4% 的负载不平衡 + 丢?6.75 ms 的账盪?
### 19.1 决定性数据：40 层里只有 7 层是 4/4

用新加的 `--moe-nslab-log` 打出**每层每卡实际要理的专?*（`nslab` ?0..8 变化）：

```
L00:4/4  L01:7/1  L02:2/6  L03:3/5  L04:5/3  L05:3/5  L06:6/2  L07:4/4  L08:2/6 鈥?L19:4/4  L27:4/4  L39:7/1
```
`nslab_stats.py` 统（token 0?0 层）?| ?| ?|
|---|---|
| card0 / card1 骞冲潎 | **4.08 / 3.92**锛堝钩鍧囦笂鍑犱箮瀹岀編骞宠　锛?|
| `max(ns0,ns1)` 骞冲潎 | **5.22**锛堢悊鎯?4.00锛?|
| **4/4 鐨勫眰** | **7 / 40** |
| **浪费比例** | **23.4%** |
| 每之和 | 恒为 8（自棢通过?|

**?我的"多数层是 4/4、只在少数层暴露"假袎?*?3/40 层都不平衡，而融合路径在这些层上近似正确 ?**它理变?nslab ?*，nslab 不是融合跾的根因?
### 19.2 更重要：EP2 的负载不平衡机昢能

两卡 MoE 并发?*token ?MoE 耗时?`max(nslab0, nslab1)` 决定**—?/1 的层里一张卡?7 份另丢张空?6/7 的时间??`moe=14.45 ms` 里约 **23.4%（≈3.4 ms）是纵?*；完美平衡下应为 ?1.1 ms?**根因**：专家物理分布固定（`e&1`），?top-8 选择昕捛关的二项分布 ?均恰?4/4、但 max 平均 5.22?**唸能真正平衡的做法**?*把每丸家按行切到两卡（MoE 内部?TP2?*—每卡持有一半，于是层每卡都恰好处理"8 丸家的丢? = 4 丸家的量，完美均衡。代价是每个专的部分和要跨卡相加（8 专 × 2048 floats ?64 KB/?方向 ?40 ??5 MB/token ?1.6 ms），
**凢收益?1.8 ms**?6.0 ?24.2 ms，≈41 tok/s）不昤赼但它昹凢的?（替代方?两卡各存全部 256 专"不可能：每层三张量共 498 MiB × 40 ?= 19.5 GiB > 16 GB。）

### 19.3 下一丼先项?*6.75 ms 的账盪?*

`wall = 26.0 ms`锛岃€?`dense 2.38 + moe 14.45 + sync 1.19 + head 1.23 = 19.25 ms`
?**6.75 ms（wall ?26%）没有任何归?*（embedding gather？采样？launch 间隙？最后的 logits 传输？）??**在不知道?26% 昻么之前优?MoE 昜动一块只?55% 的蛋糕?* 下一轅做完整时间账：每丢都有归属，不允?其余"?
**这是朡盏复出现的同一类问?*：`sync` ?15.9 ms（时归?bug）`moe` 计入 upload、`gemv=2`（数器没盖融合路径）?*计时段自躚正确性，和测代码一样需要验证?*

## 20. 馃敶 G11 瀹屾暣鏃堕棿璐︼細**鐪熺摱棰堟槸璺ㄥ崱褰掔害鐨?host 寰€杩旓紝涓嶆槸 MoE**

### 20.1 账做平了（这是前提）
`--time-account=2`?6 ?× 2 卡全?cudaEvent 实测，时间线?running-max 合并（`Σ?== busy` 恒等），`idle = span ?busy`，`starv = max(0, host−dev)` 抓内空轢?**`resid_pct = 0.02%`，`check=OK`，`drop=0`?* 时间线合并数学 2000 条随机时间线 fuzz 过（?重叠/零长度），三条恒等式全过?
### 20.2 实测?6 token 平均，带埋点弢锢?```
wall=33.305 ms   launch=2360
card0: busy=29.497  idle= 3.587 (10.8%)
card1: busy=23.836  idle= 9.291 (28.0%)   鈫?鍗? 鏈?28% 鍦ㄧ瓑鍗?
```

| 娈?| dev0 ms | host0 ms | starv0 ms | 璇勪环 |
|---|---:|---:|---:|---|
| **reduce锛?60 娆★級** | **5.921** | **20.773** | **14.852** | **馃敶 鐪熺摱棰?* |
| attn锛?0 灞傦級 | 7.536 | 1.362 | 0.000 | delta-net 鍗犲ぇ澶?|
| moe_route?0 次） | 4.082 | 4.992 | 0.910 | 跔 51 µs/次，远高于应有?|
| moe_gu | 4.359 | 0.404 | 0 | |
| moe_shexp | 2.009 | 0.219 | 0 | 共享专 2 ms，偏?|
| moe_down | 1.941 | 0.281 | 0 | |
| moe_act / wacc / zero | 0.915 / 0.831 / 0.240 | 鈥?| 0 | |
| lm_head | 0.847 | 0.002 | 0 | 姣旀棫鎶ョ殑 1.23 鏇村ソ |
| norm_post?0 层） | 0.429 | 0.068 | 0 | ?~240 丰 kernel **不是**窟 |
| 朢?gap | `norm_post→moe_route` **4.59 ms/token**（n=1920?| | | |

### 20.3 结与方向反?
**`reduce` ?host 时间?20.77 ms/token，其?14.85 ms ?GPU 在内空轭 host?* 这才昂 6.75 ms 窟的真躼而且更大）?
**?G7 的结论必须重?*：G7 徟准测出单次归?**18.85 µs**，据此判?设侧自旋更慼23.19 µs）保?host bounce"?**但真实引擎里每归约 130 µs**?0.77 ms ÷ 160）?因为徟准里**没有待排空的 kernel**，真实每次归约都要等整层算完?*流水线排?+ host 徢?= 130 µs**??**设侧屏障（持久 kernel / 臗）在真引擎里參赢很?*，因为排空成朸昽约本躚属?*徟准的"隔测量"低估了真实成?7 倍?*

**两个杠杆**?1. **减?*：现?**160 ?token = 4 ??*（期是 2? 次密部分和 + 1 ?MoE 部分和）。先查为仢么是 4?2. **消往?*：备侧屏障?host 从关锷径上拿掉，host 就能跑到 GPU 前面（`starv` 应归零）?3. **顺带**：`moe_route` 51 µs/次也偏高（一?256×2048 F32 GEMV 应接近 0），它在做回?同?
### 20.4 方法论沉淢（本轜有价值的丢条）

> **徟准测出的原成本，不能直接推到引擎里?*
> 归约原 18.85 µs，真引擎?130 µs —??7 倍，巚全是**流水线排?*，排空在徟准里袶掉了?> ?**任何基于徟准的架构决策?A ?B ?）都必须在引擎内复核丢?*，否则会押错方向。G7 就押错了，代价是整整丢轲有去动真正的瓶?
### 20.5 G12：备侧归约成功了，**?host 停顿?*

`G7_MODE=2`（备侧 spin + float4 + 双缓冲）实测?```
seg=reduce   host0: 20.628 -> 0.269 ms   锛?7脳锛?  starv0: 14.882 -> 0.000
seg=moe_route host0: 4.992 -> 20.730 ms   starv0:  0.910 -> 16.861   ?原地
wall(甯﹀煁鐐? 33.305 -> 31.981 ms        浠呮敼鍠?1.3 ms
鍏冲煁鐐?G7_MODE=1: 38.8 tok/s GEN_IDS|EQUAL
```

**同一为 20 ms ?host 停顿，从 `reduce` 原地挈?`moe_route`?*

**原因**：`moe_route` 每层要做丢?**32 B 的阻?D2H**（把 top-8 id/权重回?host，因?legacy 跾要靠 host 决定发哪些专家）。这丢次阻塞会把卡0 的整条队列排空之?`reduce` 阻时它躲在后面，`reduce` 变异步后 host 跑到?GPU 前面，于昸丢?`route` 回撞上全部秎?kernel?
?**每层丢次阻塞回?= ?token 40 次流水线排空 ?20 ms。不能靠搊消除，只能靠删掉?*

### 20.6 战略重排?*设侧路由从"22% 优化"升级?唸关键跾"**

- **legacy 跾无法消除这回**：它必须知道 top-8 才能?GEMV?- **`--moe-fused` ?`devroute` 正是设侧路?*（两卡各臻复制的路由矩阵独立算 top-8，不回）它实测 `launch=680`、`wall 19.5?0.5 ms`?*48.7 tok/s**?- ?**融合跾不是"?22% 的可选优?，它昊 20 ms 停顿拿掉的唯丢手?* 26 ?20 ms 的收益主要不?MoE 计算，在**消除 40 次流水线排空**?
**因：修融合跾的硢?= 当前朢高优先级?* 之前我按"22% 不得再投?冻结它，那个判断建立?MoE 计算易?的错诉提上；时间账显示真的收益是 20 ms 的停顿，**结反转**?
### 20.7 顺带：G12 还修掉一个真 race
单缓冲下对会在服读取?slice 期间发布下一?seq ?**撕?*。今天 route 回偶然掩盖（因为它每都会排空流水线），一旦开设跔就会炸已改双缓冲??**这也说明：一?性能 bug"（余的同）可能一直在掩盖丢?正确?bug"（缺同）去掉余同步时必须同时补上真需要的那个?*

### 20.8 批量回读被证明不可行（依赖在层内，不在层间）

Worker 的证成立，我撤?批量回"这条建?```
route(L) 鈫?[闇€瑕?ids] 鈫?experts(L) 鈫?reduce 鈫?x 鈫?route(L+1)
```
`route(L)` ?ids 必须?*?L 臷?GEMV 发出之前**消费，?`route(L)` 的输入来?*?L-1 的完整输?* ?**?L+1 ?ids 在层 L ?MoE 算完前根朸存在**，host 不可能一次拿到?ids?- 层内合并?2 B + 128 B ?160 B）零收益?*笸笔阻?D2H 已排空卡0 队列**，二笔搾?- 跨层攒批參?*投机猜专?*、事后校??猜错就静默出?token，唸正确的路径不収?
?**40 次排空不能靠批量消除，只能 host 不再霢?ids?*

### 20.9 已批准的解法：`_ind` 入口（方?A 恢?
**?legacy 的每专 GEMV 也由设侧表驱动**，不昝融合跾?- `orn_matvec_q4k/q6k` 加一与?`slab_idx` 的重载，**内部照旧调用同一?`q4k_matvec_r / q6k_matvec_r` 模板**
- **解码与内数学仍?g1 23/23 验证过的那一?* ?数零风险
- 停顿照样消失（host 不再霢?ids?
**执顺序（不能换?*：① 及参数不改内核??三条硌标一字不许变（Q4_K `instr=2766 / k_total=5.402`、Q6_K `7.207`、g1 23/23 + g4 46/46）③ 才把 legacy 切到 `_ind` 并立即验 32/32 EQUAL ?验收益（`moe_route host` 20.7 ?<1 ms、`wall` 33.3 ?<27、关埋点 >45 tok/s）?
**附加要求**：把 `instr=2766 / 5.402 / 7.207` 做成 `cuobjdump -sass` ?*回归守卫**；保?`G7_MODE=1`(bounce) ?A/B 回?
**为什么这次同意两轉反**：两轉反??`k_total` 硌标冒?；现在收益变成确定的 20 ms（wall 26?0），而险可以用三条硌标钉死?*风险/收益变了，结论就该变—但要看住指标?*

### 20.10 `_ind` 设驱动跾?*性能成功、数值失?*（窗?#22?
```
SASS guard            PASS（q4k 2766/5.402、q6k 3690/7.207 朏；_ind 增量 +48..+60 全在 prologue?g1 23/23  g4 46/46    PASS
leg_ind=1  : wall=20.0 ms  launch=1280  gemv=242   鈫?48.6 tok/s   鉂?DIFFER
fallback=0 : wall=24.3 ms  launch=2360  gemv=1202  鈫?40.1 tok/s   鉁?EQUAL
```

**性能完全兑现**：wall **24.3 ?20.0 ms**、launch **2360 ?1280**、tok/s **40.1 ?48.6**?21%）`moe` ?18.3 ms 降到 1.0 ms（只?issue）?*?40 次流水线排空确袶除了**，证?设侧驱?这条跘对的?
**但数值错?*。按事先约定?*已回逢，不改数值辑**，只记录事实?
### 20.11 ⚠️ 丢丿须住的操作教

这轮我两次测到假结果，原因都?*测试**而非代码?1. **脚本里漏?`make`**，测的是 06:53 的旧二进制（`INFO` 里没?`legacy_ind=`、`launch` 仍是 2360），巂把这丽?改动无效"?2. **上一次超时的运轈后台作业后仍在占显存**（`free=5721 MiB` ?`cudaMalloc(9793 MiB) failed`），把新二进制判成"崩了"?
?**弢窗前必须做三件事：① 显式 `make` ?`rm -f` 旧二进制后重??`pkill -9 -f ornith-gpu2` 并确?`nvidia-smi` 回到基线（~24/4/4 MiB）?*
?**丢?失败"的测量，先疑测量环境，再疑测代码?* 这和 `sync=15.9 ms`（时归属）、`gemv=2`（数器没盖）昐丢类?
### 20.12 顺带：G12 的备侧归约?fallback 跾里也生效?`fallback` ?**38.8 ?40.1 tok/s**（wall 25.8 ?24.3 ms）?*这是纔益零数?*—回逢跾（host 驱动 + 设侧归约）昽前最好的叺付版朢?






































### 20.13 ?设驱动跾?8.3 tok/s?20%）且 32/32 EQUAL（窗?#24?
```
gpu 5 prompt + 32 gen tok in 0.75 s => 48.3 tok/s (20.7 ms/token)
INFO|g8_moe|fused=0|devroute=0|legacy_ind=1|...
last step  wall=20.8  dense=17.2 moe=1.0 sync=0.1 head=1.5 | launch=1280 gemv=242
LEG_IND|EQUAL       <- 32/32 涓?CPU oracle 閫?token 鐩稿悓
g1 23/23    _ind  9 项全 PASS（vec_rel ?0.000e+00?```

根因（Worker 读代码出，不是靠测量）?*_ind 从来没有按槽偏移 x?*
它只改了 W（按 d_lo[slot]）和 y（按 slot*nrows），**x 丢直指向数组开?*。gate/up 共享同一?pn 扢以无恙；**down 的每丧读它臷?swiglu 向量，实?8 丧全在?slot 0 ?x**?
这一条同时解释了全部四个观测现象：每 kernel 单独逐位正确、组装后错?*请随槽数恶?*?.21@nslab4 -> 0.98@nslab7）号会翻first_bad=0?**而它逃过?9 条自棢，因为那 9 条都在喂丢份共?x** —?"共享输入"这个隐式假正是盲区。修法：?x_stride? = 共享，down ?n_ff），并补 per_slot_x 四项把维度单独覆盖?
### 20.14 停顿笸次搬家：现在?attn

```
seg=attn      dev0=7.864  host0=17.839  starv0=9.975  n0=40    <- 新的第一目标
seg=moe_route dev0=3.228  host0= 0.108  starv0=0.000  <- 已解决（?20.7 ms?seg=reduce    dev0=2.319  host0= 0.265  starv0=0.000  <- 已解决（?20.6 ms?card0 idle 21.0%   card1 idle 23.4%
```
attn（delta-net/full-attn）里有 host 同?0 ms ?GPU 段内空转。消掉后 wall 20.7 -> ?12-13 ms => ?75-80 tok/s?
**规律**：同丢?每层丢次阻?host 徢?=> 排空整条队列 ~250 us => x40 ?~10-20 ms"的机制，?reduce -> moe_route -> attn 上一次出现一处?*每消掉丢处，它就搈下一处?* 这是丢丿须个清完的清单?

### 20.15 ?停顿笸处清掉：50.9 tok/s，默认路径，32/32 EQUAL（窗?#26?
```
SASS_GUARD  PASS（tracked 2766/5.402?690/7.207 朏；_ind +60 <= IND_TOL 96?g1 23/23     g4 46/46（?ORNITH_DUMP_DIR 后回?46，证?46=6+40 ?SKIP 解释?BARE run（无变量，默?legacy_ind=1?
   gpu 5 prompt + 32 gen tok in 0.71 s => 50.9 tok/s (19.6 ms/token)
   INFO|g8_moe|...|legacy_ind=1|...        BARE|EQUAL     <- 32/32 閫?token 鐩稿悓
attn 娈? host0 17.839 -> 2.771 ms   starv0 9.975 -> 0.000   锛坵all 22.9 -> 22.1 甯﹀煁鐐癸級
```

**根因比双方期都箢?*：`attn.cu:645` ?`pos4[4] = {pos,pos,pos,pos}` —?**就是 pos 的四份拷贝，根本没有"?**?改法：单线程 kernel 写这 4 ?int?*`pos` ?kernel 参数** ?驱动把它拷进 launch packet?*没有任何下一 token 覆写的主机缓??race 不存?*，也不需?event 同。代?+1 launch/token(~2us) 换掉丢次队列排空?
**我的过度设**：我提了"丢次上?4096x3 整张 pos 衼48 KB?，因为我想当然地认为那里有个表索引。Worker 读了 3 行源码就否掉了?*先代码，再设**?
### 20.16 `g4` 46->6 的真相：设上的 SKIP，不昹发编?`test_moe_dump` 笸?`if (!getenv("ORNITH_DUMP_DIR")) { SKIP; return; }` ?**46 = 6（两?test_moe_layer? 40（层?G0 dump?*?我上丢轊 `selftest.cu` ?mtime?7:59:48，窗口期间）当成"并发编辑"的证捼**结错了**?-> ?项数骤降必须解释清"这条规矩的，变这的解释是 SKIP?*证据不足时不要用相关性代替因果?*

### 20.17 三停顿清单的完整账（这昜轜用的东西?| ?| 原 host | 现在 | 机制 | 俳 |
|---|---:|---:|---|---|
| reduce | 20.63 ms | 0.27 ms | 每层 2 次阻塞归约往?| 设?spin（G7_MODE=2?|
| moe_route | 20.73 ms | 0.11 ms | 每层 1 ?32 B 阻 D2H 回 top-8 | `_ind` 设驱动 GEMV（host 不再霢?ids?|
| attn | 17.84 ms | 2.77 ms | 姣忓眰 1 娆￠樆濉?H2D 涓婁紶 pos4 | pos 璧?kernel 鍙傛暟 |
| **合计** | **~59 ms** | **~3.2 ms** | | |

**规律**：同丢东制（每层丢次阻?host 徢?=> 排空整条队列 ~250us => x40 ?=> 10-20 ms）在三个地方各出现一次?*每清掉丢处它并不消失，是暴露下一处?* 扢以这类优化必?逐个清每清一处重新做时间?，不能指望一次解决?

### 20.18 G14：我?占用?根因袮测推翻；真凶昍 warp ?top-k

**我又错了丢次?* 我按"256 ?GEMV 叏 4 ?block / 56 SM = 7% 占用?推断 `moe_route` 81 us ?`moe_shexp` 48 us 昍用率。Worker 用真权重 + 100 次背靠背 cudaEvent 实测?
| 娈?| 瀹炴祴 |
|---|---:|
| router F32 GEMV 256x2048 | **6.61 us** |
| **route_topk_kernel锛? block x 1 warp锛?* | **61.34 us** |
| shexp Q4_K gate 256x2048 | **4.73 us** |

**形状反证**：Q4_K `R=8(4 blk) 4.73 us` vs `R=1(32 blk) 4.70 us`；F32 `32 blk 6.61 us` vs `256 blk split-K 6.16 us`?*4->32 block 无收?*—这些权重都?4 MB L2 内，朝就不受占用率约束?
**真凶**：`route_topk_kernel` ?**1 ?block? ?warp** 串?256 ?`expf` + top-8 选择。TA 细分证实：`moe_route_mv = 0.524 ms`（GEMV 忼?*`moe_route_topk = 2.905 ms`**?
**教（ N 次同类）**：我??kernel + ?grid"直接等同?占用率不??*没有先量**。这台机器的 4 MB L2 ?数据??kernel 根本不吃占用率?*roofline 直不能替代测量，尤其当工作集落?L2 里的时?*

### 20.19 现状?2.8 tok/s，默认路径?
```
BARE（无变量? gpu 5 prompt + 32 gen tok in 0.68 s => 52.8 tok/s (18.9 ms/token)
INFO|g8_moe|...|legacy_ind=1|...      BARE|EQUAL
SASS_GUARD PASS   g1 23/23   g4 46/46（ dump 盽?```

**剩余叉的两块（TA 实测，单?device?*?| ?| ms | 说明 |
|---|---:|---|
| `moe_route_topk` | **2.905** | ?warp 串 expf+top8?*位不变优化空间大** |
| `moe_shexp` ?`starv` | **1.672** | 又一?host 停顿（ 4 处） |
| `attn` dev | 7.41 | 真实计算?0 ?delta-net），算法?|
| `moe_route_mv` | 0.524 | 宸插悎鐞?|

top-k 的位不变优化跾（Worker 提的）：256 ?`expf` ?warp 并算进 shared?*lane0 仍按 e 升序双精度累?* ?wsum/sinv/wsel 逐位不变。这条险低、收?2.9 -> ?0.3 ms?

### 20.20 ?56.9 tok/s —?已超?llama.cpp?3.9?
```
SELFTEST|topk_fast_bitexact_L00/05/22|PASS|metric=0.000e+00
   note: memcmp(idx)=0 memcmp(wsel)=0 —?两都?0 才算过（硗，不?1e-5?g14-selftest: 26 项全 PASS
BARE（无变量? gpu 5 prompt + 32 gen tok in 0.63 s => 56.9 tok/s (17.6 ms/token)
INFO|g8_moe|...|legacy_ind=1|...      BARE|EQUAL
moe_route_topk dev0: 2.905 -> 1.402 ms锛?52%锛?```

**位不变的实现方式（得记，因为这是"优化但不改数?的范式）**?1. `pe[e] = expf(l[e]-mx)` **叮丢?*并?shared（expf 确性实参不??就是旧代码每轇算的那个 float）；64 expf/lane -> 8
2. `p = pe[e]*sinv` ?`expf(l[e]-mx)*sinv`；路用的分母仍按 lane 同序紊 + 同一?XOR 蝶形 ?排位?tie-break 全不?3. lane0 ?`stot` 仍是 **double、仍?e 升序**；`wsum`/`inv`/clamp 丢字未?4. `sel[]` ?local memory -> shared 字节标 `taken[e]`?*叔 lane0 ?+ `__syncwarp()`**
SASS 旁证：`fast instr=1428 LDL=0 STL=0` vs `ref instr=1146 LDL=11 STL=1` —?local memory 真清零了?另用离线镜像? 抗用例：normal/all_equal/8-way ties/ulp 级平屢/±1e30）证?idx+wsel 逐位相同，并**注入 2 ?bug 验证镜像会失?*?
### 20.21 里程碑?| 版本 | tok/s | 相 llama.cpp(53.9) |
|---|---:|---:|
| CPU fp32 鍙傝€?| 1.4 | 2.6% |
| 鍗曞崱娴佸紡锛圙5锛?| 0.14 | 0.3% |
| 鍙屽崱棣栫増 | 37.5 | 70% |
| + 设侧归?| 40.1 | 74% |
| + 设驱动 GEMV（leg_ind?| 50.9 | 94% |
| + pos4 璧?kernel 鍙傛暟 | 52.8 | 98% |
| **+ top-k 浣嶄笉鍙樹紭鍖?* | **56.9** | **106%** |

**盠 110 tok/s 还差 1.93 倍?* 剩下的都昜实算，不是停顿?`attn` dev 7.5 ms?0 ?delta-net）| `topk` 1.4 | `moe_gu` 4.2 | `route_mv` 0.5 | shexp 1.3

### 20.22 G15 未交付到目标机（流程失败，不是技术失败）

鏌ヨ瘉缁撴灉锛堢獥鍙?#32锛夛細
```
dn_state_kernel_p2 / orn_dn_state_var in deltanet.cu : 0 ?ORNITH_ATTN_PROF in attn.cu                          : 0 ?model_gpu2.cu md5 = 2f2f7338（仍昗版；Worker 报的?2F2F->70D4?g15_selftest.cu / attn_prof.cu                       : 不存?make -f Makefile.g6 g15test => "没有规则又作目?
```
?**Worker 叜它的 WSL scratch 里编译验证，没有把改动推?box?* 实测 57.2 tok/s 变同一份代码的噣（上丢?56.9）?
?**新纪律：任何"完成"都必须附上目标机上的 `md5sum` 与产?`ls`，且与我狫查到的一致?* 这已三同类?cuh 陈旧、selftest.cu 并发改这次根朲掼—?*"我在朜编过?不等?盠机能编能??*

### 20.23 G15 的分析结论仍然有效（这是本轮真正的产出）

**`attn` 昏射受限，不是带受限?*
- roofline（按 TP2 每卡真实字节）：dn 权重 286 MB + fn 权重 77 MB + dn state 3 ?157 MB = **520 MB/token/??@406 GB/s  1.32 ms**
- 实测 **7.49 ms** ?有效权重带 **50.7 GB/s = 406 ?12.5%**? 社区 GEMV 参?165.8 ?30.6%），隐含 k?0 SASS/权重（社?9.25?- **?token 每卡?560 次内核启?*（dn 13x30 + fn 17x10），实测 **13.4 us/吊 => 560 x 13.4 us = 7.5 ms = attn 的全部时**

?**`attn` 的下丢步不昼化某?kernel，是把启动数?560 砍下?*：beta+alpha 合一、qkv 四路 GEMV 合批、ngate ?kernel 合一、小 kernel（rmsnorm/silu/mul/qknorm/gate 叜 8?5 KB?6?2 block）合并或移进相邻 kernel ?epilogue?
**注意 `attn_state` 袎?*：单?state 1 MB x 3 ?@406  12 us；它虽是 16 block x 128 线程 = 2% 占用率，?*访问昐并的**（warp ?512 B/行）。实?>60 us/层才值得动我原本怢疑它，又昔的?

### 20.24 ?`attn` 子实测?—?同时推翻两个人的判断

BARE: **57.6 tok/s (17.4 ms/token), EQUAL**（`dn_state` 两遍版已默生效，`ORNITH_DN_STATE2=1`?
```
ATTN_PROF_AVG锛坈ard0, ms/token, 40 灞傦級
dn_state  2.683  (89 us/?  <- 32% of attn，丢大项
dn_qkv    1.334  (44 us/灞?
dn_gate_z 1.189  (40 us/灞?
dn_ssmout 0.469   dn_ngate 0.433   dn_norm 0.344   dn_conv 0.339   dn_qknrm 0.227
fn_*(10? 合 ~1.29
--------------------------------------
segs_dev = 8.363   锛堜笌 TIME_ACCT seg=attn dev0 瀵硅处涓€鑷达級
```

**两个判断同时袎?*?1. **Worker ?发射数模?**?60 ?x 13.4 us = 7.5 ms）算不出这个分布：`dn_state` 每层叜 1-2 ?launch 却占 89 us?2. **Worker 否定?dn_state 有问?的理?*?单层 1 MB x 3 ?@406  12 us"）实测否掉?*实测 89 us/?= roofline ?6 ?*?
?**`attn` 不是单纯发射受限，`dn_state` 臷?70+ us 的真实问题?*

**方法?*：这次的正确答不是?谁更有道?得出的，?*靠埋点表裁定?*。两人各错一半，而表丢出来就清楚了??**争超过丢轗，不要再辩，去加埋点?*

**`dn_state` ?89 us 三个候?*（待测）：① rank-1 更新?o 归约之间?128 步串行依赖；?**32 ?bank conflict**（`s[128][128][32]` fp32，一为程一?j、 i 徎时，warp ?32 线程访问同一 i 的不?j 昿绚 512 B，但?i 的跳?128 floats = 512 B ?128 banks 的整数）；③ 每线?128 次非向量化闚指令弢锢?
**下一步顺?*：`dn_state`(2.683) -> `dn_qkv`(1.334) + `dn_gate_z`(1.189) ?GEMV roofline 对比 -> 才谈吊数?
**遗留**：`bin/g15-selftest` 在目标机?**exit=2、零输出**（二进制存在）位不变改动盉叜"BARE 32 token EQUAL"这一间接证据?*狫证明缺失，必须修?*?

## 21. 3050 的定位决策（2026-11-27，用户提出重新评估）

### 21.1 实测硻状?```
index  name                 total     used    free   PCIe        cc   mem clock
0  RTX 3050               8192 MiB  7058   782    x8 Gen1     8.6   7001 MHz
1  Tesla P100-PCIE-16GB  16384 MiB 15406   864    x4 Gen3     6.0    715 MHz
2  Tesla P100-PCIE-16GB  16384 MiB 15308   962    x4 Gen3     6.0    715 MHz
```
**3050 现在袔产模型整不睢**（`strata` PID 1307652?972 MiB）开窗时 `svc_stop.sh` 丢起停掉，7 GB 才空出来 ?**"用上 3050" 意味睢三卡全实验狐，生产完全停止?*

### 21.2 关键前提：我仏用到了约 8% 的带??token 权重流量?**1.98 GB**（?+ MoE 濢活切片，两卡合）@732 GB/s?```
纝重带?roofline ?1.35 ms/token ?740 tok/s
瀹為檯                = 17.4 ms/token = 57.6 tok/s
鈬?绾?8% 宄板€煎甫瀹?```
`attn` 段独立印证：有效带 **50.7 GB/s = 406 ?12.5%**?
?**瓶昕率（吊弢锢、小 kernel 尾部延迟、低占用率），不昸宽也不是 FLOPS?*

### 21.3 扢以：笸张专家分片的天花板很?按带宽比例分专?050 ?13.3%，两?P100 ?43.4%）三卡同时算完：
- MoE 部分?1.15x，到 **+6~8%?7.6 -> ?61-62 tok/s?*
- 代价?*笺?arch**（sm_60+sm_86 fatbin）?*三路设屏障**?0 -> 120 次归约）?*专→卡映射异构**、W1 那 `k_total=5.402/7.207` ?sm_86 上重新调参
- 更关锼**两卡同构的称一直在救我?*（`nslab` bug、跨卡拍位等价验证全依?两张卡完全一??
**给一丏?8% 带的系统加 15% 的子，收益基本为零?*

### 21.4 决策?050 的选用途是 **KV 缓存?*，不三张算力?128K 上下文时 int8 KV ?5.4 GB?0 ?× 2 KV head × 256 dim × K/V）放?3050 上：
- **不参与权重驻?* ?不需?EP3、不改专家映射不霢要二 `_ind` slab 布局
- **不参与每 token 的权?GEMV** ?它带宽差这件事不进关锷径（KV 访问量比权重小一丕量级?- **对称性保?* ?两张 P100 仍同构，全部验证手继续叔
- 16 GB × 2 全给权重，长上下文反而更宽裕

| 鐢ㄩ€?| 澶╄姳鏉?| 鍓嶇疆鏉′欢 | 瑙﹀彂鏉′欢 |
|---|---|---|---|
| **KV 缓存?*（选） | 长上下文显存余量 + 不破对称?| sm_86 kernel 狫验证 | **?128K 上下文测试时吊** |
| 笸张专家分?| 竈?+6~8% | fatbin + 三路屏障 + 异构映射 | **仅在有效带 > 30% 之后** |

**触发条件写?有效带 >30%"**：在那之前加带捸?tok/s；现在是 8%?

### 20.25 ?`dn_state` mode3 ?1.9 tok/s（llama.cpp ?115%?
```
G15_SELFTEST|BITEXACT  mode=1/2/3/4 鍏ㄩ儴 memcmp_s=0 memcmp_o=0 max_rel=0.000e+00锛? 姝ワ級
dn_state dev0:  mode1 2.729  |  mode3 1.490  |  mode4 1.571   (ms/token)
attn 鎬?dev0:   mode1 8.284  |  mode3 6.919
BARE 32-token:  mode1 57.7   |  mode3 61.9  (16.1 ms/token)   ?mode3 已为默?INFO|g15_dn_state|mode=3|smem_jc32        BARE|EQUAL
SASS_GUARD PASS
```

**我关?bank conflict 的猜测又错了**（Worker 纠）：`s` ?**global** memory，没?bank；`s[i][j0..j0+31]` ?32 丿?float = 128 B = **丢次合并事?*?真因?**1.8% 占用?*（每?64 warp / 容量 3584? 每线?128 ?x 5 ?global 访存的低 MLP，盖不住 400-600 cycle 延迟?**bit-exact 的并行度天花板就?2048 ?= 64 warp**（i 轴一弢就改求和顺序）⇒ 扢以解法只能是**减少 global 遍数 + ?128 步延迟从 DRAM 搈 shared**，?mode3 做的：global 5 ?>2 遍grid 16->64 block、smem 17408 B?
### 20.26 又一?测量假阴?（ 4 次）
把默认改?mode3 后丢次跑 BARE 得到 `DIFFER`、且没打 tok/s。查日志?```
cudaMalloc(9793.0 MiB) failed (out of memory), free=5719.5 MiB
```
**昐台稳定循玜抢显?*（`pgrep` 显示?9 秒起丢世?ornith-gpu2），不是数问题?> 杢掉后立刻 `BARE|EQUAL 61.9 tok/s`?**教（已?4 次）：`DIFFER` / 崩溃先查显存与残留进程?* 而且 `pkill -f ornith-gpu2` ?*臌配杀掉执行它?ssh shell**（命令里含该字符串）⇒ 必须?PID 杢或用不自匹配的模式这条写进操作纪律?
### 20.27 `dn_gate_z` ?roofline 拆账（下丢块肉?`dn_gate_z` 39.6 us/层里叜 ~15.6 us ?GEMV（gate [2048x2048] Q4_K ?`ssm_out` 同形状，后实?15.6 us = 151 GB/s），**其余 ~24 us ?beta(16 ? + alpha(16 ? + dn_gate 三个從 launch** ?**0.72 ms/token 的纯发射弢锢**?俳：beta+alpha 合成单波 1 block 内核、g/beta 元素运算并入?epilogue? launch -> 1，位不变）?`dn_qkv` ?106-118 GB/s（实践参?165.8 ?64-71%?096 行占?SM）⇒ **形状健康，不昢分的肉**?

## 22. G16 发射清单：又丢次推翻双方?
### 22.1 `launch=1280` 从来不是总发射数
Worker 的关锺正：`launch=` **叻?MoE 核心?8 数点**，完全不?deltanet/attn/norm/rope ?launch（`dn_gate_z` ?4 次`dn_state`、`qknrm` 丢次都没进）??**真实总发射数?2400/token**（MoE 1280 + attn ~1120）我之前丢直拿 1280 当全量，昔的?
### 22.2 实测排序（`--launch-inventory`，host_us 归给"结束于?的窗口）
```
pos=10|total=1280|counter=1280|host_total_us=3340.4|status=PASS
rank=1  orn_gpu2_eval_token:3935  n=160  host=5794.8 us  avg=36.2 us   <- 5.79 ms
rank=2  g6_moe:3566               n=80   host=2241.5 us  avg=28.0 us   <- 2.24 ms
rank=3  g6_moe:3743 (shexp)       n=480  host= 470.1 us  avg= 1.0 us
rank=4  g6_moe:3584 (GU)          n=240  host= 260.8 us  avg= 1.1 us
rank=5  g6_moe:3600               n=80   host= 108.8 us  avg= 1.4 us
```
同一 site 3935 笺次采?avg=14.6 us ?**方差大，??GPU 追上"而非固定弢锢**?
### 22.3 三个结论
1. **shexp ?480 ?launch 叢?0.47 ms**（avg 1.0 us）⇒ 我和 Worker 都以为它朢肥，**都错?*?6? ?160"的收益上限只?0.16 ms?*不得?*?2. **真的钱?240 次里**?935(160, 5.79 ms) + 3566(80, 2.24 ms) = **8 ms = token 的一?*?3. **avg 36.2 / 28.0 us 远高于?launch?? us?* ?这两处几乎肯定是**?5、 6 处阻?排空**，不昏射开锢?
### 22.4 又一次方法论印证
> **"哸段最?这个，只能由埋点回答，不能由 launch 次数推断?*
> shexp ?480 ?launch 却最便宜?935 叜 160 次却朢?—?**次数与成朚相关性在这里昮全反的?*

### 22.5 `head=12.1 ms` 鐨勫惈涔?`last step wall=15.9 ms dense=1.3 moe=1.7 sync=0.1 head=12.1`
扢有都变异之后?*残余异时间全堆?`head` 兜底**。所以旧?dense/moe/sync 分解已经失效?*必须?per-site `dev_us` 才能知道 GPU 时间真花在?*。已要求补上?

## 23. 借鉴 Strata（用户建讼：CUDA Graph 昸丢两?
### 23.1 Strata 里可用的与不叔?源码?`/home/yu/src/Strata-0.2.18/`（就?:8080 生产模型，跑在同丢套三卡硬件上）?
| 鍙戠幇 | 鍒ゅ畾 |
|---|---|
| **`src/qwen35/q36_engine.cu`** —?和我仚模型**同为 qwen35 架构家族**，已?**CUDA graph** | ?**直接借鉴** |
| `graph_run` 模板?4 行）：?`StreamBeginCapture`->body->`EndCapture`->`Instantiate`，之后只 `cudaGraphLaunch` | ?照抄结构 |
| `include/strata/kernels/pdl.hpp` —?Programmatic Dependent Launch | ?**sm_90+ only，P100 ?sm_60，用不上**（省得走強?|
| `src/kernels/cuda/native_mmvq.cu`?013 行，llama.cpp mmvq 移?| ?不能搼我们?`matvec.cu` ?`SASS_GUARD` 钉?766/5.402?690/7.207），?kernel 就破?|
| `src/prefill/moe_fused.cu`?94 行） | 参，但融?MoE 我们已经冻结 |
| `core/dispatch_stats.hpp`（运行时变体选择?| 理念叔，暂不?|

### 23.2 涓轰粈涔?CUDA Graph 姝ｅソ瀵逛笂鎴戜滑鐨勭梾
- 鐪熷疄鎬诲彂灏勭害 **2400 娆?token**
- `--launch-inventory` 实测?40 ?launch 吃掉 **8 ms**（token 16.3 ms 的一半），avg **36.2 / 28.0 µs**，远超?launch ?1? µs
- **Graph 鎶婅繖 2400 娆″帇鎴?1 娆?`cudaGraphLaunch`**锛屼竴娆℃€у共鎺夊叏閮?per-launch host 寮€閿€

### 23.3 性前提（正在审，未通过不写代码?capture ?body 里不能有：阻?memcpy/memset、`cudaMalloc/Free`、任?synchronize、host 写备内存host 回?**两个已知风险?*?1. **`G7_MODE=2` 设?spin ?`seq`**：若?kernel 参数（host 值）则每 token 袃??必须改成设侧?2. **KV 写入?`pos` 游标**：`pos4` 已是 kernel 参数（好），但每 token 变化 ??`cudaGraphExecKernelNodeSetParams` 更新那一两个 node，或改备侧计数?
**这两丘 graph 能否成立的全部关锢计不过就停，不硬做?*

## 24. 共享树被并发编辑改坏（已修）+ G17 审计结论

### 24.1 事故：`model_gpu2.cu` 被推入多余大括号，全树编不动
```
make -f Makefile.g6 all  ->  RC=2
model_gpu2.cu(2972): error: expected a declaration   ? errors 级联?远 mtime 10:53，?10:40 ?obj 还是好的
文件?CRLF —??Windows 竎?```
根因：`g8_lin_report()` 的收?`}` 之后**多了丢?`}`**?971 ?2972 都是 `}`）?****：`sed -i '2972d'`。修?`build_rc=0`? error、`SASS_GUARD PASS`、二进制 10:59 重建?**验证**：BARE **61.6 tok/s EQUAL**、`mode=3`、`legacy_ind=1`、g1 **23/23**、g4 **46/46**?
?**纾升级（这三并发共写事故?*：任何人?`model_gpu2.cu` / `model_gpu2.cuh` / `selftest.cu` 前必?①目标机 md5 三方对比 ?*在目标机?`make` 并贴 RC** ③推后立刻?md5?*及"朜编过"丢律不算?* 另：**不?Windows ?CRLF 覆盖远 LF 文件**（会制全文件 diff，掩盖真实改劼?
### 24.2 G17 审：CUDA graph ，但**不是零改?*
Worker 结：body 抢朏 capture，两両阻—?1. **引擎没有显式?*?*71 丏射点全在 legacy default stream ?*，?`cudaStreamBeginCapture` **拒绝** legacy/per-thread 默流修法：`inline cudaStream_t g_orn_st = 0;` + 71 ?`<<<g,b>>>` -> `<<<g,b,0,g_orn_st>>>`（默?0 与今天位等价，且不影?kernel SASS）?2. **`pos`/`nt` 是 token 变化?kernel 参数**，散?**5 ?attention kernel x 10 ??50 上?*。推?`cudaGraphExecKernelNodeSetParams`（句柄用 `cudaStreamGetCaptureInfo` ?capture 上），不动 attention kernel 体?
**朢危险的一?*：`seq` ?**host 计数**（`++g->rseq`）capture ?peer ?flag 已等于同丢 seq ?**臗屏障静默失效、peer 切片袒裂**—是**错答案，不是?*。解法：`int *dseq` + 内核 `atomicAdd(dseq,1)+1`?
鍙︽湁 2 澶勯樆濉炴嫹璐濓紙embed H2D :2553/2558銆乴ogits D2H :4234锛夐渶鎷嗗埌 capture 澶栥€?
Worker **没有硁**，因?pos 丢旦错就是"静默?logits"，它?GPU 无法?BARE EQUAL?*这个停手硚?*

### 24.3 ⚠️ 我上丢轚结错了：那 8 ms 不是阻
Worker 指出：`--launch-inventory` ?`eval_token:3935 5.79 ms` ?**G16b 已知的归因错?*—?*deltanet/attn 块没有自己的 mark**，它仚 GPU 时间落在"朢近数点"?host 窗口里??**"240 ?launch 吃掉 8 ms 阻"这个结昔?*：那 8 ms 里大部分?attn/deltanet 的真?GPU 工作袔归因??我又犺同一类错?*用一东已知缺陷的测量去下结论?* 记住：`--launch-inventory` ?host_us 叜**?mark 的之间**才有意义?
### 24.4 判据自相矛盾（Worker 指出，接受）
我原来的判据 5"graph 弢?3935/3566 ?host 时间大幅下降"在图下无意义—graph 里没?per-site 发射，inventory 叼?`total=1`?*A/B 參?关图 vs 弢??*

## 25. G16b 决定性数捼dense ?*计算受限**，不昏射受?—?融合计划取消

`--launch-inventory` 加了两个 `G8_MARK`（数中立，dense 结束 / resid 结束? `dev_us`。判读则：`host >> dev` = 发射受限（融合有甼；`host ?dev` = 卡在忙（融合无用）?
```
rank=1  mark eval_token:4045 (dense_end)  n=0    host=6504.3 avg=162.6  dev=202.5  dev_n=39
rank=2  g6_moe:3715                       n=80   host=2598.2 avg= 32.5  dev= 40.7  dev_n=80
rank=3  g6_moe:3892 (shexp)               n=480  host= 934.9 avg=  1.9  dev= 41.0  dev_n=80
rank=4  eval_token:4085                   n=160  host= 739.8 avg=  4.6  dev=146.9  dev_n=79
rank=5  g6_moe:3733 (GU)                  n=240  host= 568.2 avg=  2.4  dev= 49.4  dev_n=80
```

### 25.1 两个相反的结?- **dense：`dev 202.5 µs/?> host 162.6 µs/层`** ?**GPU 在忙，host 反跑在前?* ?**计算受限**?  40 ??dense 真实设时间 **8.1 ms = token(16.1 ms) 的一?*?  ?**融合 dn_gate_z / conv / qknrm 丢点用都没有G16 的融合划取消?*
- **`g6_moe:3715`：host 32.5 µs vs dev 0.5 µs?0.7/80）⇒ 64 ?* ?**教书级的发射受?*?  80 ?= 2.6 ms host ?0.04 ms 设 ?**这里做融合能直接赚回?2.6 ms?*

### 25.2 我连三判断错，但这次错?默假融合有用"
G16 我准备去融合 dense 里的從 launch。`dev > host` 说明那些 launch **不是瓶**，dense ?8.1 ms 全是真实计算?**教：`dev` ?`host` 必须丢起看。只?host 时间排序，会?GPU ??发射??*
（前两：占用率假?L2 推翻? ms 阻袽因错位推翻三次都?*没有把两主度放在一起看**。）

### 25.3 后的优先?| 盠 | 量级 | 性质 |
|---|---:|---|
| **dense 设时间** 8.1 ms | token 的一?| 计算受限，需优化 kernel 效率（现实参?165.8 GB/s，我?520 MB/8.1 ms = 64 GB/s = 39%?|
| **`g6_moe:3715` 鐨?2.6 ms** | 16% | 鍙戝皠鍙楅檺锛岃瀺鍚堟湁鏁?|
| shexp 480 娆?| 0.93 ms host / 0.04 ms dev | 杞诲井鍙戝皠鍙楅檺锛屾敹鐩婁笂闄?0.9 ms |

## 26. G18：dense roofline ?—?用同卡兄?kernel 证明"?kernel 不是硻"

### 26.1 鎴戝張閿欎簡涓€娆★紙棰勭儹琛屽綋绋虫€侊級
`g6_moe:3715` ?2.6 ms / 64x ?`pos=0` ?*预热?*。稳态（pos=1..7）只?**318-368 us/token**?.0-4.6 us/launch），dev 11.7 us??整个 token ?launch host span 叜 **3.2-3.3 ms**，?token 16.2 ms、dense 设 **7.35 ms** ?**device 才是关键跾，发射不昢?*
?我上丢轚"2.6 ms 发射受限大礼?**不存?*。Worker 在花窗口**之前**就拦住了?
### 26.2 dense roofline（真 GGUF 索引 + TP2 每卡字节，per token card0；`bench/G18-dense-roofline.md`?```
seg        MB/tok  dev_ms  GB/s   ratio  gain_ms  kind
dn_state    63.41  1.490   42.6   0.26   1.108   reduction/scan
dn_gate_z   72.39  1.189   60.9   0.37   0.752   GEMV x3 + gate scalar
dn_ngate     0.75  0.433    1.7   0.01   0.428   elementwise
dn_norm      0.74  0.344    2.1   0.01   0.340   elementwise
dn_conv      5.90  0.339   17.4   0.10   0.303   depthwise conv
dn_qkv     172.57  1.334  129.4   0.78   0.293   GEMV（最大搬运量，已健康?dn_qknrm     0.49  0.227    2.2   0.01   0.224   elementwise
fn_qkv      54.02  0.542   99.7   0.60   0.216   GEMV x3
dn_ssmout   71.27  0.469  152.0   0.92   0.039   GEMV  <- 瀛樺湪鎬ц瘉鏄?fn_wo       23.76  0.157  151.3   0.91   0.014   GEMV
TOTAL      474.64  7.172   66.2   0.40   4.310
```

### 26.3 论证的价值在?同卡兄弟"，不?对峰?
`dn_gate_z` ?**72.39 MB @ 60.9 GB/s**，`dn_ssmout` ?**71.27 MB @ 152 GB/s** —?**同字节量、同丢张卡、同丢种量化类型，?2.5 ?*?`dn_state` 更强：每?2.11 MB ?49.7 us，?`dn_ssmout` 每层 2.38 MB 叔 15.6 us?**这是"kernel 有问?的存在证明比拿峰?406 GB/s 说事有力得**，因为所有硬件条件都相同，唯丢的差到?kernel 代码?
### 26.4 排序方法：`gain_ms`（字节量 x 比率），不是比率
- 叔比率会去优化 `dn_ngate`（ratio 0.01）但它只?**0.75 MB**，GB/s 在那?*没有意义**，实际只能回?0.428 ms 且是 elementwise
- 叔字节量会去优?`dn_qkv`?72 MB）但它已?129 GB/s?*风险朢高收益最?*
- **`gain_ms = dev - bytes/165.8`** 鎵嶆槸姝ｇ‘鐨勬帓搴忛敭
**这是朡四"单一指标排序会指错方??*

### 26.5 修正后的路线
`dn_gate_z`?.75 ms? launch -> 1?6 ?beta/alpha 昵费）?`dn_state`?.11 ms，kernel 效率）→ 合 -1.5..-1.8 ms => **61.6 -> 68-70 tok/s**?`dn_state` ?bit-exact 硺束：i 轴一弢就改求和顺序；只能在"固定形状加法?+ 离线镜像证明"?容 1e-5 + 32 token EQUAL、单狼号默认关"之间选?

## 27. ?G19 收成?6.2 tok/s（llama.cpp ?123%?
```
G15_SELFTEST|BITEXACT  7 涓?mode 鍏ㄩ儴 memcmp_s=0 memcmp_o=0 max_rel=0.000e+00锛? 姝ワ級
鍙樹綋 micro-bench锛坢s/call, GB/s锛夛細
  mode0(orig3pass)  0.0660   79.4
  mode3(smem_jc32)  0.0291   72.1
  mode5(slab1p_s16) 0.0140  149.6
  mode6(slab1p_s4)  0.0160  131.1
  mode7(slab1p_w4)  0.0101  207.7   <- 朢忼甚至超过兄弟 kernel ?152
寮曟搸鍐咃紙ATTN_PROF, card0, ms/token锛夛細
  STATE3 dn_state=1.584 attn=7.137
  STATE5 dn_state=0.851 attn=6.406
  STATE7 dn_state=0.556 attn=6.037   <- dn_state -65%
BARE 32-token（mode7 + DN_BA1 默弢）：
  RUN1 66.1 tok/s EQUAL / RUN2 66.2 tok/s EQUAL / (15.1 ms/token)
  INFO|g15_dn_state|mode=7|slab1pass_w4
```

### 27.1 `dn_state` 42.6 GB/s 的真相：MLP 上限，不昮法上?Worker ?SASS 静账算清 49.7 us 的构成：**1408 ?warp 指令 + 两条 128 ?FMA ?+ 叜 1 ?BAR**?根因：算朏允 **2048 狫?= 64 warp**（i 轴一弢就改求和顺序）⇒ 56 SM 卡上?**1 warp/SM**，在飞字节不足?Little 定律：L=8 -> 107 GB/s，L=4 -> 53 GB/s，实?42.6 ?**有效 L?**??**这是"?warp 搿"?MLP 上限?* 破法不是?i 轴，而是**增加在字节**：slab 存原值（pass1 不写回）、pass2 直写 global、STAGE 深取mode7 再 **4 ?warp 分摊纋?*（warp0 专做紊）结果是 **207.7 GB/s，反而超过兄?kernel ?152**?
### 27.2 这是朡盜干净的一?kernel 优化
- 七个变体?BITEXACT（不?1e-5，是 memcmp=0?- 提升来自**及搿、不动算?*：i 轴终未切，求和顺序丢字未?- `dn_gate_z` 4 launch -> 2：`dn_ba_gate_kernel` ?block0 ?16 ?beta、block1 ?16 ?alpha，各?epilogue 里合?gate 标量（两半自洽，无跨 block 通信）；行体**逐字复刻 `q4k_matvec_r<1,NB>`** ?lane 几何
- 双证：g15-selftest ?Q4_K 形状 3 seeds memcmp + 真机 `ORNITH_DN_BA1_SELFCHECK=1` 每层重跑原路?memcmp?*不一致时把原值写?*（失败不污染模型?
### 27.3 我自己踩的一丰??python 全文替换 `m = (e && e[0] == '1') ? 1 : 0;` ?*斨拦住?*（ pattern 出现 2 次，`dn_ba1_on` ?`dn_ba1_check_on` 各一次）?文件没改DN_BA1 仍是关的，我又跑了两?BARE?2.6/65.8 EQUAL）差点以?改好??**昖訢救的?* 教?*全局文本替换必须有唯丢性断訢；失败时必须看断訢，不要看后续?build=0?* 朢终按行号?096）精硔，才拿到 66.1/66.2?
### 27.4 里程?| 版本 | tok/s | 相 llama.cpp(53.9) |
|---|---:|---:|
| 鍙屽崱棣栫増 | 37.5 | 70% |
| + 设侧归?| 40.1 | 74% |
| + 设备驱动 GEMV | 50.9 | 94% |
| + top-k 浣嶄笉鍙?| 56.9 | 106% |
| + dn_state mode3 | 61.9 | 115% |
| **+ dn_state mode7 + dn_gate_z 4->2** | **66.2** | **123%** |

盠 110 tok/s 还差 **1.66 ?*?

## 28. 外部 P100 专用优化资料（用户建讟阅）—?关键硻事实与可借的?
### 28.1 GP100 的独特不对称（这是最重要的一条）
> **GP100 ?Pascal 里唯丢"没有 DP4A、但有全速率 HFMA2"的芯?* —?扢?llama.cpp 的量化矩阵路径在它上面回软件模拟，而这卡真正擅长的指令（half2）反而闲罢?（来源：[llama-cpp-p100-patches](https://github.com/shinbunbun/llama-cpp-p100-patches)??我们?Q4_K/Q6_K unpack 昕数运算（?GP100 上属"模拟"跾），?fp16x2 算术?2x fp32 全??**潜在空间**：dequant 后的乘加若能?half2，理?2x。但**我们?parity 要求 fp32 紊**，所以只能做"位不?的部分，不能随便换?
### 28.2 硻参数（`[GP100 设笔](https://huggingface.co/fallentree/Qwen3.8-27B-Uncensored-GP100-GGUF/blob/main/DESIGN.md)`?- **16 LD/ST units / SM** ?56 SM = **896 ?LD/ST 通道**。这直接解释?`dn_state` ?MLP 上限（有?L?，需?4-8 才?- L1 64 KB 叅?*有用切分?48 KB L1 + 16 KB shared**（超?16 KB shared 会伤 L1?- L2 **4 MB**（这就是为什?G14 ??GEMV ?grid 无收?—数捜来就?L2?
### 28.3 叛接的招（都有 P100 实测?| 补丁 | 实测收益 | 对我仚对应 |
|---|---|---|
| **`mmvq-rows-per-block-sm60`** | **+23.0%** (tg32) | **就是我们丢直在猜的 R/rpw 维度**；且 R 不参与内层算??位不变有保证（`rpw 8->1` ?memcmp 恰好 0?|
| `mmvq-f16-sm60` | +9.5% decode | ?GP100 狜全率 HFMA2 |
| `occupancy=1`（[llama.cpp #26264](https://github.com/ggml-org/llama.cpp/pull/26264)?| K-quant 改善 | `__launch_bounds__(T,1)`，位不变 |
| `fuse-rms-norm-scale` | 鈥?| 瀵瑰簲鎴戜滑 `dn_norm` 0.344 + `dn_qknrm` 0.227 ms |
| `top-k-partial`（避免整行排序） | ?| 我们已做（位不变 top-k 2.905->1.402?|
| "涓や釜鏌ユ壘琛ㄦ斁杩?shared" | 鈥?| dequant LUT |

**总账**：这 43 両丁在 P100 上 Qwen3.6 35B-A3B MoE ?67.01 -> **120.57 t/s?79.9%?*。?*相 stock 还有很大空间**，我?66.2 朿接近这硬件的极限?
### 28.4 丢丿须解释的内部矛盾
`dn_state` **单 micro-bench 已到 207.7 GB/s**，但**?token 平均叜 66.2 GB/s**??**巷不在单个 kernel 效率，在段与段之间的空隙/序列化?* 这是 4.3 ms 理空间里最參的大头??这和 CUDA graph 正好接上：graph 消间空隙但**先量 gap 的成?*（host 发射？依赖链串？两卡负载不?23.4%？），不要直接上 graph?

## 29. G20 扏台实跑：三个假叉丢丼且指向明硚 4 倍空?
`bin/g20-scan`（`G20_SUM|variants=6|bitexact=6|mismatch=0|status=PASS`），生产配置 `r=8 wpb=8`?```
S1 q4k gate/up    512x2048  nb=8  0.011034 ms   53.45 GB/s   8 blocks   <- 14% 瑕嗙洊
S2 q4k attn_qkv  4096x2048  nb=8  0.021548 ms  218.98 GB/s  64 blocks   <- 婊?S3 q6k down      1024x512   nb=2  0.006650 ms   64.67 GB/s  16 blocks   <- 29% 瑕嗙洊
S4 q6k attn_qkv  4096x2048  nb=8  0.046420 ms  148.24 GB/s  64 blocks   <- 婊?S5 f32 router     256x2048  nb=8  0.006095 ms  344.09 GB/s  (2 MB锛孡2 鍐咃紝鍙︿竴 regime)
```

### 29.1 三个假的?| 假 | 结果 | 证据 |
|---|---|---|
| **H1 鎴戝師鏉ョ殑 16-LSU 楗卞拰** | **姝?* | `lsu_pct` 宄板€煎彧鏈?**4.54%** |
| **H3 延迟隐藏不足** | **?* | `little_gbs=1613` 而实?53.45 —??**30 ?*，不昜飞字节不够，?*根本没发出去** |
| **H2 波覆盖** | **活，且唯丢** | 512 ?/64 行每 block = **8 blocks ?56 SM = 14%**?024 ?= 29% |

**S2/S4 昜好的证明**：同?r=8/wpb=8?096 行有 64 blocks 就跑?**219 / 148 GB/s**，?512 行只?8 blocks 就掉?**53**?*同一?kernel、同丢张卡、唯丢巈?block ??覆盖?*

### 29.2 扫描台自己的盲区
它只试了 **r=16**（结果更巼S1 32.50、S3 43.76），**从来没试 r=1/2/4**。?H2 预测的?r 变小 -> block 变"?- S1 512 行：r=8->8 blocks?*r=1->64 blocks（≥56 SM?*
- S3 1024 琛岋細r=8->16锛?*r=2->64**
- S2/S4 已经 64 blocks 饱和 ?**?r 应平坦，好是模型的自棢对照?*

### 29.3 空间有??S1/S3 能从 53/65 GB/s 提到 S2 ?219（同 r、只盖不同），那?**4x**?`gain_ms` 意义上：`dn_qkv`(S2 ? 已健康，?**`S1`(gate/up) ?`S3`(down) ?MoE 里，`dn_gate_z` ?z 也是 S2 ?*... 霢按形状一对号，不能一律?
### 29.4 又一?micro-bench vs in-engine"的已知差异（不?G21 里当?kernel ?S2 micro-bench **218.98 GB/s**，同形状?`dn_qkv` 在引擎内叜 **129 GB/s**。约 40% 损失?*段间**，不昇何已明确要求 Worker 分开报两丕，不许因 micro-bench 变快就称到等比例?

## 30. ⚠️ 重更?20 tok/s 的带宽账我算错了，结论反?
### 30.1 正确的算??token 权重流量?**1.84 GB（两卡合计）?每卡 0.92 GB**。P100 HBM 峰?**732 GB/s/?*?```
120 tok/s => 8.33 ms/token
每卡霢?  0.92 GB / 8.33 ms = 110 GB/s      (两卡合 221 GB/s)
鍗犲嘲鍊?    110 / 732 = 15%
```

| 鍦烘櫙 | 姣忓崱 GB/s | 鍗犲嘲鍊?|
|---|---:|---:|
| **璺?120 tok/s 鎵€闇€** | **110** | **15%** |
| `dn_state` mode7锛堝崟 kernel锛?| **207.7** | 28% |
| S2 q4k 4096x2048锛堟壂鎻忓彴锛?| **218.98** | 30% |
| `dn_qkv`（引擎内，含全部弢锢?| **129** | 18% |
| **鏁?token 鐜板湪骞冲潎** | **61** | **8.3%** |

### 30.2 鎴戦敊鍦ㄥ摢
我?240 GB/s、是已知朢好引擎的 1.8 倍物理上??**240 GB/s 昸卡合计，折每?120 GB/s = 峰的 16%，不昞竜求?* 我把"两卡合"?每卡"混用，把 16% 讲成?1.8 倍?**?撤回"~94 昤花板""120 超出已知朢优调?这两主?*—它任立在这个算错的账上?
### 30.3 反转后的结?20 tok/s 物理上得着
```
闇€瑕?     110 GB/s/鍗? (15% 宄板€?
?kernel 207-219      (28-30% 峰?   <- 能力没问题，已证??token   61          ( 8.3% 峰?   <- ?1.8 ?```
**巷不在"硻搸搾?，在"为什么整 token 平均叜?kernel 的三分之丢"?*
这两条已经在追：①小形状波覆盖（G20?12 ?8 blocks/56 SM=14%?3 GB/s）②段间空隙（S2 micro 219 vs 同形?dn_qkv 引擎?129?0% 丢在段间）?*两条加起来就昂 1.8 倍?*

### 30.4 判据口径改为"带"而不?tok/s"
**新口径：?token 平均每卡带 61 -> 110 GB/s?*
理由：带宽可以直接归因到某一段或某个形状?这一段只跑到 X GB/s"），?tok/s 昁合结果，归因不了?*tok/s 叼告诉我差多少，带宽会告诉我差在哪?*

### 30.5 仍未解决的不确?"我们相已知朢?P100 引擎的效?**仍然缺数?*：那台机器上?llama.cpp?.22.0?026-10-31?*加载不了我们?qwen35moe 模型**，测得先拉新版 + rebase 43 両丁?但这**不影?30.3 那条纉理结?*?

## 31. G21 全网格实跑：不存?丢丅屢 R"，且我的 H2 模型央?
`G20_SUM|variants=25|bitexact=25|mismatch=0|status=PASS`

```
S2 q4k attn_qkv 4096x2048 nb=8 : PROD r8w8 203.26 | BEST r16w2 217.10 (+7%)   [r1w8 163.62 鏇村樊]
S4 q6k attn_qkv 4096x2048 nb=8 : PROD r8w8 139.03 | BEST r16w1 191.43 (+38%)  <- 鏈€澶ф敹鐩?S3 q6k down     1024x512  nb=2 : PROD r8w8  57.81 | BEST r1w2   84.32 (+46%)
                                 引擎实际 r=1：r1w8=77.98，r1w2=84.32 (+8%，但 wpb 不可?
S1 q4k gate/up   512x2048 nb=8 : PROD r8w8  48.80 | r16 鍏ㄦ洿宸?23.6-29.1) => r 瑕佹洿灏?S5 f32 router    256x2048 nb=8 : PROD r8w8 307.25 | BEST r1w1 365.18 (+19%)
```

### 31.1 真实的律：覆盖 x 在字节的平衡，?*每个形状不同**
- **S3（nb=2、smem 极小）盖主?* ?r=1?024 blocks, wave 18.3, `little_gbs=437`）胜?r=16?4 blocks, `little_gbs=1579`，只?34 GB/s?- **S2/S4（nb=8、smem 32 KB）在飞字节主?* ?r=16+wpb=1/2（`little_gbs=1659`）胜?r=1（`little_gbs=199`?63 GB/s??**"r 越小 block 越越好"昔的；"r 越大越好在字节越"也是错的?* 两乘起来才是吞吐，最优在丗，且位置?`nb`（每行字节数）移动??**不存在全屢 R。R 必须按形状?*

### 31.2 三结构性阻塞（决定朢优能不能落地?1. **R=16 全工程无实例** —??S2/S4 的最优点都在 r=16?*这是朢大的丢块（S4 +38%）卡在这里?*
2. **`q6k_ind` 叮例化 NB∈{1,2,4}，NB=8 完全没有** ?**4096 ?Q6_K（S4）连 `_ind` 都用不了**?3. **`WARPS_PER_BLOCK=8` ?`matvec.cu` 编译期常?*，不昗钢S3 朢优 wpb=2?4.32）引擎只?wpb=8?7.98）⇒ **+8% 拿不?*，除非新弢 kernel 实例?
### 31.3 又一?前提袛?
Worker 指出?*MoE 腿在引擎里根朸?r=8**（`mfl_gu_r=2`、`mfl_down_r=1`，`_ind` 还乘 `nslab`）??**G20 那轮"S3 64.67 GB/s @ 16 blocks"不是引擎配置**；我巂又拿丢丝代表性去?512 行有 4 倍空??**教（ N 次）：micro-bench ?PROD ??引擎实际配置。推前必须先核?引擎到底跑的易丢??*

## 32. 🔴 G23 空隙量测：找到了 token 里最大的丢块，它之前完全没?
### 32.1 两卡级数捼叿?```
G23_CARD|card=0|span=19.352|busy=13.955|idle=5.397|busy_frac=0.721|idle_pct=27.9
G23_CARD|card=1|span=19.052|busy=13.384|idle=5.668|busy_frac=0.702|idle_pct=29.8
G23_SUM|segs_dev_sum=27.338|busy0+busy1=27.339|delta=-0.001   <- 鎭掔瓑寮忔垚绔?G23_CLASS|class=A|1.538|class=B|11.567|class=C|0.000          <- class C=0 => 涓ゅ崱骞宠　锛岃礋杞戒笉鍧囨帓闄?G23_IDENTITY|gap_sum=13.105|idle0+idle1=11.065|delta=2.040|status=OVER
G23|WARN|printed gaps exceed idle: the rank table is inconsistent, do not trust the split
```
**工具发现 gap 明细之和超过?idle 2.04 ms 并明"不可?** —?这个昮臷写的，做得?
### 32.2 交叉读表发现：MoE 专家 GEMV 根本没被计时
`G23_SEG` 又?15 段，**`moe_gu` / `moe_down` / `moe_wacc` / `moe_act` 都不?*??`segs_dev_sum == busy0+busy1` 精确成立 ?**`busy` 叔?15 段构成，MoE 专 GEMV 完全漏掉了?*
浜庢槸 `idle = span - busy` 鎶婄湡瀹炲伐浣滈敊绠楁垚"绌洪棽"锛?```
G23_GAP|1|10.834|2400|moe_zero -> moe_shexp|class=B   <- host 跑在前面、卡在忙 => 卡在工作，不昩?```
?**?27.9% ?"idle" 里，10.8 ms 昜埋点?MoE 专 GEMV?*

### 32.3 这块有?/ 为什么慢
MoE 专流量?**260 MB/?*?0.8 ms/token ?叜 **~24 GB/s**?对照 micro-bench：S1 形状 49-118 GB/s、S3 形状 59-95 GB/s ?**?2-5 ?*?**?MoE 专 GEMV ?10.8 ms / 19.4 ms = token ?55%，是朢大的丢块，而它之前丢时器都没有?*

候原因（?G25 裁决?*不预**）：
1. `nslab=8` 空跑（实测每卡平均只?4.08 丸家）—但废块 `s >= d_cnt[0]` 早昐昂贵**必须实测**，不能假?2. `_ind` 跾?WPB 仍是编译期常?8，?S1 朢?r2w2、S3 朢?r4w1
3. 专 GEMV 的串行链（swiglu 依赖 gate+up、down 依赖 swiglu、wacc 依赖 down）?2400 ?launch

### 32.4 闄勫甫缂哄彛
`G23_INV|sites=7|total_per_token=1200|counter=1280|status=FAIL` 鈥斺€?鍙戝皠娓呭崟灏戠畻 80 娆★紙6%锛夈€傚凡瑕佹眰鏌ユ竻銆?
### 32.5 Home Assistant 接上了（第三个独立仪表）
```
https://ha.yuunas.asia:11451/api/states  (Bearer token)
sensor.cuco_cn_942611509_v3_electric_power_p_11_2  = 317 W   <- 米智能插座3 功?```
**用户提供的关锗?*：llama.cpp 满载 **600-700 W**，我仚引擎满载 **?50 W 且更?*?两块 P100 TDP ?250 W（合?500 W）⇒ 650 W 时接?TDP?50 W 时约 **50-60% TDP**?**这与 CUDA 侧测到的"带 8.3%、LSU 4.5%?12 行形?8 blocks/56 SM"完全吻合—功率是从上插座得到的狫交叉验证?*
能效账：llama.cpp 650W/52.2 = 12.5 J/token；我?350W/66.2 = **5.3 J/token?.4× 更省?*；若 650W 跑到 110 tok/s = 5.9 J/token?*仍优?llama.cpp**?**?功率低是 SM 空转的结果，不是手?增加功率"不可直接操作—只能加并行度，功率自己会跟上来?*

## 33. ?G25 实测：那 10.8 ms 里的 MoE 专叜 **4.0 ms**；GPU 其实 **89% busy**

装上 6 ?`moe_x_*` 段后（`TIME_ACCT_AVG`，per token，card0，带埋点 wall 22.56 ms）：
```
moe_x_gate      1.196
moe_x_down      1.076
moe_x_up        0.629
moe_x_dispatch  0.564   (40 ?<<<1,32>>>，avg 14 us —?1 为程写 16 ?int ?14 us)
moe_x_wacc      0.281   (starv 0.463)
moe_x_act       0.247
鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
MoE 专合  ? 3.99 ms     <- 之前袔算成 10.8 ms "空闲"
```
**gap rank1 ?`10.834 ms (moe_zero->moe_shexp)` 变成 `0.655 ms (reduce->resid)`** ?仡把它正确吸收了?
### 33.1 两个数因此被修正
| 指标 | 之前（G23，缺埋点?| 现在（G25，补兼 |
|---|---|---|
| card0 `idle_pct` | **27.9%** | **10.8%** |
| card1 `idle_pct` | 29.8% | 12.7% |
| MoE 专 | "10.8 ms?4 GB/s" | **3.99 ms，~65 GB/s** |

**?引擎?GPU 上是 89% busy 的，不存在大?空隙"?* 我连绸轊"期点的工作"?空闲"，这次终于把仡补齐了??**CUDA graph 的收益上限因此只?~2.4 ms（idle），不是 8 ms?* 我之前那丈斟于缺仡的数捼作废?
### 33.2 真的分布（card0，per token?```
attn            5.03   <- 朢大单块（dn_state mode7 已优化过?MoE 专         3.99   <- 其中 ~0.8 显?kernel 延迟（dispatch 14us/?× 40?reduce          2.11   <- 80 次跨卡归约；2.5 MB ?2.11 ms = 1.2 GB/s，远低于 PCIe 3.2 GB/s
moe_route_topk  1.45
lm_head         0.86
moe_shexp       0.80
鍏朵綑锛坢v/norm/resid/...锛?~2
```
**平均 ~65 GB/s，单 kernel micro-bench ?100-284 GB/s ?in-engine 叜 micro ?~40%?*

### 33.3 丢世的干凢?20% 盠
`moe_x_dispatch` = **0.564 ms / 40 ?= 14 µs**，它变 `<<<1,32>>>` 丢为程写 `d_lo/d_w/d_cnt`?6 ?int）?**?~12 µs × 40 = 0.48 ms 昺 launch 延迟?* 加上 `wacc` ?starv 0.463，微?kernel 合?**0.9-1.0 ms/token**，可以在不改任何数的前提下用融合吃掉?
### 33.4 仪表自身的缺口也补了
`G23_INV|total=1200 vs counter=1280` ?80 次差?= **`LIN_MAX=4200` < 文件 4378 ?*，`g6_moe:4259` ?reduce 计数点静默丢弃?×40=80）已提到 8192 并加 `lin_drop` 臊?**这是朡 N ?仡静默丢数?**（前?`rsel[16]` 越界、`cudaMemcpyAsync` 栈上传`.cuh` 陈旧、CRLF 覆盖）?*共同点：工具?PASS 但漏了东西?*

## 34. ?G26 收成?2.5 tok/s?9.5%），两融合默弢且位相同

A/B（BARE 32-token，全?EQUAL）：
```
ZDIP=0 LEGF1=0 | EQU | 64.9   鍩虹嚎
ZDIP=1 LEGF1=0 | EQU | 66.5   (+2.5%)  memset 鎶樿繘 dispatch launch
ZDIP=0 LEGF1=1 | EQU | 71.2   (+9.7%)  gate+up+swiglu 3->1, down+wacc 2->1
ZDIP=1 LEGF1=1 | EQU | 72.5   (+11.7%)
```
轻认后复核?*RUN1 72.3 / RUN2 72.6，均 EQUAL**、`SASS_GUARD PASS`、build 0 error?
**关键**：Worker 没有新写融合内核—?*引擎里已?`orn_moe_fused_swiglu_ind`（gate+up+SwiGLU 丢发）?`orn_moe_fused_down_ind`（down+升序 slab wacc 丢发）**，只?`leg_ind` 分支没在用所?`matvec.cu` / `moe_fused.cu` **丢中节都没动**，只昔调已发布函数??**"冗余?launch"徢徢不是缺内核实，是已有内核没接进那条跾?*

### 34.1 丢世假，可能推翻我的整丏照系
Worker 指出?*micro-bench 的数字可能是 L2 烚**。P100 L2 叜 4 MB，?`dn_qkv` 每层每卡 **4.31 MB**；micro-bench 反跑同丢张矩???L2；引擎每层只流一?HBM??若成立，**284 GB/s 昙高参?*，真实的 HBM 上限更接近引擎内 `dn_ssmout` ?**152 GB/s**??**这干凢地解释了"为什么几何调优在引擎里完全不?**（因为参照本躘假的）?裁决法：micro-bench 改成每迻捸??4 MB 的矩阵重测；若掉?~130 GB/s 即定案?
### 34.2 ZDIP 单独不可能达到判据的原因（有据）
`devsel` ?`leg_ind` 取真 ?`!devsel` ?host 回块不执 ?**host ?`pin_idx/pin_wsel` ?leg_ind 跾昙旧的**。?host 建表就得恢那阻 D2H（~20 ms drain），**绝不能?*??dispatch 參折进**同样?`midx/mwsel` 的另丢?device kernel**。唯丢候：`moe_route_topk`（`moe.cu`）尾部单块`__syncthreads` ?thread 0 用与 `mfl_dispatch_kernel` 逐句相同的循玆 `d_lo/d_w/d_cnt` ?**及 40 ?launch 归零**。下丢轁?
### 34.3 閲岀▼纰?| 鐗堟湰 | tok/s |
|---|---:|
| 鍙屽崱棣栫増 | 37.5 |
| + 设备驱动 GEMV | 50.9 |
| + top-k 浣嶄笉鍙?| 56.9 |
| + dn_state mode3 | 61.9 |
| + dn_state mode7 + dn_gate_z 4->2 | 66.2 |
| **+ memset/dispatch 铻嶅悎 + gate/up/act + down/wacc 铻嶅悎** | **72.5** |

## 35. ?G26b?6.5 tok/s?5.5%）L2 烁设推翻，几?*成**才有?
### 35.1 L2 热假设死亡（零成本，用已有数据算出来的）
`lm_head` 引擎?**0.857 ms**，它?`output.weight` Q6_K [2048,248320] TP2 后每?**199 MB**—?*?4 MB ?L2 ?50 倍，不可能?*?```
199 MB / 0.857 ms = 243 GB/s    <- 引擎内已证明叾?HBM 上限
dn_qkv           = 129 GB/s     <- 浠?53%
鏁?token 骞冲潎      =  65 GB/s
```
?**引擎内的 kernel 能跑 243 GB/s，所?micro-bench 不是虚高参照，`dn_qkv` ?129 昜的有 2 倍空间?*
?`lm_head` 忚原因?**124160 ??1940 ?block**；`dn_qkv` 叜 **64 blocks / 56 SM = 1.14 ?*，二波叜 8 ??尾效应吃掉一半?
### 35.2 关键教：几何参数必?*成**调，单独调一丗?上一轈?`ORNITH_DN_WPB` 等单狉，结?65-66 完全不动，我判定"几何无用"—?*错了**?G22 报告写的昈对（`dnWPB=4` **+** `dnQKV_R=4`）成对测?```
dnqkvR=8 dnWPB=8 attnWPB=8 | EQU | 70.2   鍩虹嚎
dnqkvR=4 dnWPB=4 attnWPB=2 | EQU | 71.6
dnqkvR=4 dnWPB=4 attnWPB=4 | EQU | 71.3
dnqkvR=2 dnWPB=2 attnWPB=2 | EQU | 76.4   <- 鏈€浼樼偣
dnqkvR=4 dnWPB=4 attnWPB=2 attnR=4 | EQU | 69.3   (鍔?attnR 鍙嶈€屾洿宸?
```
?**R ?WPB 昸对合参数（每 block 行数 = R×WPB），台丢中于在错的方向上移?*
这解释了为什么我前两??WPB 无效"—我把它和固?R=8 组合，那不是朢优点附近?
### 35.3 与?`g21_rsel.cuh`： 85 ?`ORNITH_DN_R` 默 8?、 163 ?wpb 兜底 8?（同时作用于 dn ?attn）?**干净复核：`=> 76.5 tok/s`、`CLEAN|EQUAL`**，日志确?`G21_RSEL|dn_qkv|r=2|from=default`、`G22_WPB|dn_qkv|wpb=2|from=default`。`SASS_GUARD PASS`、build 0 error?
### 35.4 里程?| 版本 | tok/s | 相 llama.cpp(53.9) |
|---|---:|---:|
| 鍙屽崱棣栫増 | 37.5 | 70% |
| + 设备驱动 GEMV | 50.9 | 94% |
| + top-k 浣嶄笉鍙?| 56.9 | 106% |
| + dn_state mode3 | 61.9 | 115% |
| + dn_state mode7 + dn_gate_z 4->2 | 66.2 | 123% |
| + 三处 launch 融合 | 72.5 | 135% |
| **+ dn_qkv r2/wpb2** | **76.5** | **142%** |

## 36. G26c：成对律继终立，~77 tok/s（attn_r=2 再可?79.5?
扏（BARE 32-token，全?EQUAL，基?= 上一轚 dn_r=2/wpb=2）：
```
BASE                73.4
+GATE_R=2           73.6
+OUT_R=2            74.3
+GATE_R+OUT_R=2      77.8   <- 成才有效（单独 +0.2/+0.9，成?+4.4?+ATTN_R=2           75.3
+ATTN_WPB=1         72.9   <- 鏇村樊
+ALL(涓夎€?          79.5   <- 鏈€濂?```
**成规律笸次?*：`gate_r` ?`out_r` 单独调几乎不劼+0.2/+0.9），**丢起调 +4.4**。与 `R×WPB`、`r2/w2` 昐丢东制?
**已转默**：`g21_rsel.cuh` ?94 行（gate） 103 行（out）的 `ORNITH_DN_R` 兜底 8 -> 2?**复核：RUN1 76.9 / RUN2 77.6，均 EQUAL**、`SASS_GUARD PASS`、build 0 error?
**朽默**：`ORNITH_ATTN_R=2`（ALL ?79.5 霢要它）原因：`g21_attn_r(caller_rpw)` 在无 env ?*返回 caller ?rpw**，若把默认改?2 ?*覆盖 caller 參传入的更小?*（ r=1）需要改?`min(2, caller_rpw)` 之类的安全形式，下一轁?
### 36.1 噪声边界（必须记住）
朽同一配置三测量?*73.4 / 76.5 / 77.6**，跨?**±2.1 tok/s（?.8%?*??**小于 3% 的差异在朜上不又辨?* 之前几轮我把 63.7 ?66.7 当成"+4.7%"汇报过，那是在噪声内—?*应改成次测量取丽?*?

## 37. G26d?8.6 tok/s（三次测?78.6/78.4/78.7，一致）

`g21_attn_r` 的默认改?**`min(2, caller_rpw)`** 而不昸?2?```c
return (v > 0) ? v : (caller_rpw > 2 ? 2 : caller_rpw);
```
理由：caller 若已传更小的 r（ r=1），常数 2 ?*覆盖并压?*那个形状。用 min ?默 2 但绝不超?caller 的??**复核?8.6 / 78.4 / 78.7（三次一致，跨度 0.3）均 EQUAL**、`SASS_GUARD PASS`、build 0 error?
### 37.1 ⚠️ 发现仡在?日志?`G21_RSEL|attn|r=8|from=caller`，但实际返回值已经是 `min(2,8)=2`?原因：打印句仍在用旧表达式 `v > 0 ? v : caller_rpw`，?return 已经改成 min 形式?*?打印值和实际生效值不丢致?*
这属于本项目?N ?仡与实际不?（前?`status=PASS` 但漏变体、`LIN_MAX` 或、`rsel[16]` 越界）?*已为待?*：任何决定为的表达式，其日志必须打?*朢终返回本?*，不能打印重算的近似?
### 37.2 閲岀▼纰?| 鐗堟湰 | tok/s |
|---|---:|
| 鍙屽崱棣栫増 | 37.5 |
| + 设备驱动 GEMV | 50.9 |
| + dn_state mode7 | 66.2 |
| + 三处 launch 融合 | 72.5 |
| + dn/gate/out r=2 + wpb=2 | 77.6 |
| **+ attn_r = min(2, caller)** | **78.6** |

### 37.3 ：从 goal 起点?38.5 -> 78.6?.04x?

## 38. ?G27?9.5 tok/s（成对律四复现，且这分布不重叠）

### 38.1 三测量（每?3 次，丽数比）
```
baseline                         75.7 / 77.5 / 77.4  -> 中位 77.4
R_DOWN=4 only (wpb ?8)         77.4 / 77.8 / 77.1  -> 丽 77.4   (无收?
WPB=2 + R_DOWN=4 (成对)          79.7 / 79.8 / 79.5  -> 中位 79.7   (+3.0%)
```
**成配置三全部高于基线三的上限（77.5），分布不重?* ?这是真收益，不是噣?**单独?R_DOWN 完全无效，必须和 WPB 丢起改** —??`R×WPB`、`r2/w2`、`gate_r+out_r` 昐丢东制，**笛次?*?
### 38.2 与?`model_gpu2.cu`：`mfl_down_r` 1 -> 4、`g27_moe_x_wpb()` 默 8 -> 2?**RUN1 79.4 / RUN2 79.7 / RUN3 79.4（跨?0.3）均 EQUAL**、`G27_WPB|moe_x|wpb=2|from=default`、`SASS_GUARD PASS`、build 0 error?
### 38.3 ⚠️ 我的 patch 工具?CRLF 上失败了丢次（代价：一次假阴）
笸次改 `cached = 8;` 时用 python 匹配 `"...8;\n        if..."` —?**文件?CRLF，匹配数 0，断訢拦住了，文件朔**?但随后我**跑了丢?BARE 得到 77.5/77.1**，差点把这当?改动无效"?**判据：`AssertionError: 0` ?没打上补?，不?补丁无效"?* 正确做法昌行号 + 保留 `\r` 来改??**凡是徢 CRLF 文件里做文本替换，必须按字节/行理，并核?`md5` 变了?* 这是 CRLF 笺次咬人（上余大拏袎上去）?
### 38.4 里程?/ 
| 版本 | tok/s | 相对 llama.cpp(53.9) |
|---|---:|---:|
| goal 璧风偣 | 38.5 | 71% |
| + 设备驱动 GEMV | 50.9 | 94% |
| + top-k 浣嶄笉鍙?| 56.9 | 106% |
| + dn_state mode7 | 66.2 | 123% |
| + 三处 launch 融合 | 72.5 | 135% |
| + dn/gate/out/attn r=2, wpb=2 | 78.6 | 146% |
| **+ MoE down_r=4 + moe_x_wpb=2** | **79.5** | **147%** |

**38.5 -> 79.5 = 2.06x銆?* 璺?110 宸?1.38 鍊嶃€?

## 39. Round 12：重做时间账失败两，没有拿到任何可用数捼如实记录?
### 39.1 两尝试都失?1. **`nohup ... &` 起后台基?+ 朜采功?*：ssh 会话结束时进程杢（`ta12.log` 又 `gguf load`? ?`TIME_ACCT`）?   ?那采到?**348 W 不可?*—没有证捽时引擎在解码?*不当数捼用?*
2. **朜 `Start-Job` 采功?+ 前台跑基?*：功?job 在后?runspace ?TLS 上下文没建起来，返回 0 丠朼且基?`ta13.log` 也是 **0 ?`TIME_ACCT`**（未查明原因，疑?OOM 或上丢次残留进程占显存）?
### 39.2 教训
- **?ssh 边界?后台 GPU 任务 + 前台采样"昸叝组合**。可靠做法：**基准在前台跑（阻塞），采样由另一丕期存活的会话?*，或干脆接受两式（先跑基准出日志，再单狇空载/满载功率并分删泼?- **功率?CUDA 计时必须同一时间?*，否?348W"这数字会诽成引擎功耗我巂就这么报了?
### 39.3 朽状未?**79.5 tok/s（三?79.4/79.7/79.4）?2/32 EQUAL、生产已恢（http=200）?*
朽**没有产生任何性能改动，也没拿到新测量**。诚实?空轮"?
### 39.4 已知的功率基线（唸叔的一条，来自用户?- llama.cpp 满载?*600-700 W**
- 我们满载?*?50 W 且更?*（用户察）
- 两块 P100 TDP ?250 W（合?500 W）⇒ llama.cpp 接近 TDP；我仺丢?- 能效：llama.cpp 650/52.2 = 12.5 J/token；我?350/79.5 = **4.4 J/token**?.8x 更省?**这条仍是有效的旁证，但它昔户的观察，不昈测的?*

## 40. ?时间账重做（前台阻跑，112 ?TA，rc=0?
带埋?wall 19.751 ms（真实约 12.6 ms）；**launch 960**（原 1280，融合生效）?```
card0: busy 17.444  idle 2.084 (10.7%)     card1: busy 15.835  idle 3.023 (16.0%)
TIME_ACCT_SUM|card=0|segs_host=41.807|issue_us_per_launch=43.55
TIME_ACCT_SUM|card=1|segs_host= 4.337|issue_us_per_launch= 4.52

attn            5.963   <- 34%锛屾渶澶?reduce          2.088
moe_x_gate      1.631
moe_route_topk  1.146
moe_x_down      0.985
emb_gather      0.885   <- 姣?token 鍙?1 娆¤皟鐢?lm_head         0.860
moe_shexp       0.811  (+ sh_down 0.479 + sh_gate 0.315 + sh_up 0.306 = 1.911)
moe_route_mv    0.468  norm_post 0.435  resid 0.405
moe_x_dispatch  0.339  sample 0.208  moe_zero 0.107  final_norm 0.011
gaps: topk->zero 1.007 | reduce->resid 0.657 | shexp->reduce 0.388 | attn->reduce 0.384
```

### 40.1 两个新发?1. **`emb_gather` = 0.885 ms，每 token ?1 次调用?* 丢?embedding 取?048 float）不该 0.885 ms?   G17 ?CUDA-graph 审早已点名根因：`model_gpu2.cu:2553/2558` 各一?*阻 `cudaMemcpy` H2D**?   ?**4.5% ?token 花在丢丘塞拷贝上，零数险可俢?*
2. **?/? 发射不?10 ?*：`issue_us_per_launch` 43.55 vs 4.52，`segs_host` 41.807 vs 4.337?   两卡跑同样的 kernel，host 发射巸丕量级 ?有东西藏在卡0 ?host 跾里（期）?
### 40.2 分布变化（比三轉?`launch 1280 -> 960`；MoE 专?期?10.8 ms"变成又解的 3.06 ms（gate 1.631 + down 0.985 + dispatch 0.339 + zero 0.107）；`dn_state` 1.584 -> 0.556?**?每三四轮必须重做丢次时间账，否则在拿旧地图找新跢?*

### 40.3 本节的方法论修正（这条救了一次）
上一轈?`nohup ... &` 的后台运行采到的 348 W 准当数捔，查日志才发?*引擎根本没在?*? ?TIME_ACCT）?**叝做法：基准前台阻塞跑完（硿出日志），功率单狇并标注时间窗与空/满载?*

## 41. 🔴 G28：异步化 emb 拷贝 ?双卡死锁?*那道阻拷贝昉重的**

### 41.1 事故与机?按标准优化（pinned + `cudaMemcpyAsync` + 2 玼?+ event 守卫）改 `emb_gather`?*三道静门禁全?*（SASS_GUARD PASS、g1 23/23、g4 46/46、build rc=0），**丢上机直接死锁**?```
宿主 CPU 单核 98.9%（卡?cudaEventSynchronize）| ? 0% | ? 33% 臗
```
**根因（本轜有价值的发现?*?> **那个阻 `cudaMemcpy` ?承重"?* —?它是?token **唸丢?*把两卡流水线对齐的全屢同。去掉它，两卡流叻意漂移，G7 零拷贝双缓冲 `rseq` 臗屏障序号错位 ?双卡互等?
?**它不昢能 bug，它昚式的跨卡屏障?* ?明显的浪?去掉，等于拆承重墙?已干凢回（`model_gpu2.cu` md5 ?`70a993e0`、二进制重编 rc=0、生?HTTP=200）异步版?`model_gpu2.cu.g28-async`?
### 41.2 鈿狅笍 鎴戜滑鐨勪笁閬撻棬閮戒笉楠岃瘉"鏃跺簭"
SASS 指令?= 数结构；memcmp = 数位相等?2-token EQUAL = 数等价?**三道门全绿，并发结构仍可能在运时掉?* 这是方法论的丢东实缺口：
> **通过全部静门禁的改动，仍參昸丿行时死锁?*

?凡涉?去掉/移动同?的改劼**必须?能不能跑?作为狫的丢道门**（`timeout` + 30 秒内必须?tok/s ?+ 观察宿主 CPU），而不昅看数值不?
### 41.3 ?/? 那个"10 倍发射不对称"的答?不是隐藏的建?fprintf 工作。card0 ?17.3 ms host/token 里：
- **`sample`（阻?logits D2H，`starv=6.098`? 6.31 ms**
- **`emb_gather`锛堥樆濉炲彇琛岋級= 0.889 ms**
两项?**42%**；余?480 ?launch ?10.5 µs/次（card1 ?4.52 µs）?那是**? 袇备率反向节流**（发射队列背压），?card0 朝就是慢卡（busy 17.444 vs 15.835）`pre 0.004 vs 0.887` 昍1 落后丢拍的等待，不昍0 多干活?
### 41.4 下一步的两条?1. **保留阻诹，只?pinned ?*（G29，低风险，先做）—?屏障保住，去?bounce staging?2. **`sample` ?6.31 ms 昛大的盠**，但改它必须**同时把隐性屏障显式化**（async D2H + 下一?token 弢始时用显式备侧屏障重齐），否则重?41.1?

## 42. G30：pinned 默翻回 0 + 正版 G0 dump 建成（丢次有叿溟准）

### 42.1 pinned 默认关，逐字节等价已验证
`model_gpu2.cu` `b98d12cc` -> `5906ed96`。默认下 `g6_emb_h2d()` 执的是 pre-G29 原?`cudaMemcpy(dst,src,nb,cudaMemcpyHostToDevice)`?*参数丢字不巼且默认不?`cudaHostAlloc`**（cap=0）?A/B 全日?raw diff ?8 行（G29_EMB ?+ 两盽?+ load 241.7/241.6s），其余逐字节相同?> **原则：不保留丢主么都不做的改动?* pinned 零收益（dev 0.560 vs 0.533，反而慢 5.1%）却改变发货跾 ?默必须回到已验证那条?
### 42.2 正版 G0 dump（这是本轮最重要的产出）
- 位置?*`/home/yu/ornith-dumps/g0`**（持久，不用 `/tmp`?- 来源?*CPU fp32 oracle**（`ornith-run --dump-all-tokens`），RC=0
- 内?*204 文件 = 203 f32 + manifest.jsonl**，?**9,286,428 B**，每 tag **5 ?*，`identity_err=0.000e+00`
- 指纹：`bench/G0-dump-manifest.txt`?1 行头 + 204 md5），与独?oracle 盽 `/tmp/dump-c1all` **`md5sum -c` 逐文件全?*
- **?`/tmp/dump-g2` 的真相：?tag 叜 1 行无 manifest** ?之前?10 ?attn FAIL ?*形状**

### 42.3 ?真实结果（以后一律用这个口径?```
g1 23/23   g2 9/11   g3 7/7   g4 46/46 (moe_dump checked=40/40)
```
**`g2` 的两?FAIL 昜的，不是 dump 、不昛?*（`gpu-selftest` 不链 `model_gpu2.cu`）：

| 椤?| kv16 瀹炴祴 | 闃堝€?| 鍚?kernel fp32-KV 鑷?|
|---|---:|---:|---:|
| `attn_L07` | **1.268e-3** | 1e-3 | 2.498e-6 |
| `attn_L11` | **1.065e-3** | 1e-3 | 1.718e-6 |

?**fp16 KV 舍入?5 丽罸的真实阈值突破（+27% / +7%）?*

**Router 裁定**?*不放?1e-3**（charter 红线?不允许质量下?，?fp32-KV 臂能?2.5e-6 说明实现上还有空间）；但**不阻?*?2-token EQUAL 全过 ??1.3e-3 没改变任?token）?**?`g2` 丢律 9/11，不许写?11/11，直?fp16-KV 舍入真的改好?*

### 42.4 馃敶 鏂板彂鐜帮細`engine/cuda/Makefile` 鐨?`all` 閾炬帴澶辫触
`undefined reference to orn_ap_begin_/orn_ap_end_` —?**`attn_prof.cu` 不在 `CUFILES` ?*??任何人跑 `make all` 都会得到丢丝掉的 `gpu-selftest`。既有缺口，但属?**仡坏了却不?*"那一类，必须补?
### 42.5 閲岀▼纰?**79.8 tok/s锛堜笁娆?78.3/79.8/80.0锛夛紝32/32 EQUAL銆?*

## 43. G31：Makefile 缺口已补（仪表修好）

`engine/cuda/Makefile` ?`CUFILES` ?`attn_prof.cu` ?`make all` 链接失败（`orn_ap_begin_/orn_ap_end_` 朮义）?**任何?`make all` 都会得到丢丝掉的 `gpu-selftest`**?：`CUFILES += attn_prof.cu`（ 23 行，按字节改、CRLF 保持）?**验证：`make -j4 all` RC=0、`undefined reference` 计数 0、`bin/gpu-selftest` 19:44 正常产出?1,504,104 B）`SASS_GUARD PASS`?*

?这是"**仡坏了却不?*"的五例（前?`rsel[16]` 越界、`LIN_MAX` 或、`status=PASS` 假绿、`G21_RSEL` 打印与实际不符）?*共同点：构建/工具链无声降级，没人棢查产出物昐存在且可运?*
?新纾?*`make all` 的产出物清单要核（不昏?RC?*—RC=0 但漏链一丛标时，RC 仍是 0?
### 43.1 下一块：`sample` 6.31 ms，但必须两?`sample`（阻?logits D2H，`starv=4.007`）是当前朢大单?host 时间?*?G28 证明了不能直接异步化**—那道阻塞拷贝是承重的隐式跨卡屏障??**G31 拆成两**?- **A**：先?两卡对齐"做成**显式的可命名?*同?*保留阻 sample 不动**，验证为等价（EQUAL ×3、无死锁、sample 时间 ±5%）?*A 若已变慢就停，不?B?*
- **B**：A 通过后才?sample ?async + pinned + event，齐由 A 的显式屏障负责?**铁律：不许把 A ?B 合成丢次改?*—G28 的教记?看起来等?的修改在运时会塌?

## 44. G31：显式屏障几乎免费（0.012 ms），?6 ms ?等两?drain"不是拷贝

### 44.1 步骤 A 通过，且证明了一件可复用的事
`g6_token_align`（显式两卡齐）臺及 **0.012 ms/token = 0.06%**。BARE ×3 EQUAL?9.4/79.6/79.7，中?79.6）无死锁?> **"把隐性屏障显式化"几乎免费?* 这条以后用到任何"想去?host 同"的地方：**先显式化，再优化，别直接删?* 这是 G28 死锁给出的解荢?
### 44.2 ⚠️ 我用丢群当了固定目?我前给 Worker ?`sample host0=4.218` ?*低侧离群?*。同二进?A/B 实测：今?**6.24（starv 6.03?*，`ORNITH_TOKEN_ALIGN=0` ?**6.318**，与 G28 记的 6.31/6.098 几乎逐位吻合??**`sample` 跨运行在 4.2?.3 之间双峰抖动?*
> **纾：双峰抖动的指标必须报中位数 + 范围，不许报单点，更不拿单点当优化盠?*

### 44.3 步 B 友?+1.5%
async+pinned+event 上机?*80.8/81.0/81.2，中?81.0**，EQUAL ×3，无死锁。相?A ?+1.8%，未?85?**Worker 的假设（我为硼**：那 6 ms **不是拷贝耗时，是?token 尾巴?等两卡把流水线走?的真等待**；async 变把它?`sample` 搈 `token_align`??**真解法是?token 流水 / 减少尾部跨卡依赖，不昊某拷贝改成 async?*

### 44.4 涓嬩竴姝ワ細鎶?993 KB 鐨?D2H 鍙樻垚 16 瀛楄妭
logits ?TP2 切分的（每卡持一半词衼?*?每卡叜设侧臷那一半算 argmax（?索引），叛 2 float + 2 int，host 在两半间取最大?*
收益不省拷贝：**尾部的跨卡依赖从"全量合并 logits"降到"两个标量"**?**前提必须先确?*：① decode 跾?greedy/argmax；② lm_head ?TP2 昌词表行切?**tie-break 位不?*：`sampling.c` ?首个朢大?，card0 持低索引 ?**tie 时取 card0**，比较必须写 `b_val > a_val`（不?`>=`）??greedy 跾（temperature/top-p）不许动，用 `if (greedy)` 隔开?
### 44.5 閲岀▼纰?**A/B 鍚?81.0 tok/s锛堜笁娆?80.8/81.0/81.2锛夛紝32/32 EQUAL銆?*

## 45. 馃敶 G31 鍐冲畾鎬х殑鍐呴儴瀵圭収锛氶偅 6.2 ms **涓庡瓧鑺傛暟鏃犲叧**

### 45.1 `ORNITH_HOST_TAIL` 把它定位到了丢次调??`clock_gettime`、零 CUDA 调用、默认关?6 ?token 逐条丢致：
```
setdev0 0.0 | drain0 6.1-6.4 ms | setdev1 0.0 | drain1 0.0
copy_issue 0.0 | event_query 0.0 | pad_gather 0.0-0.3 us | d2h_wait 6.1-6.4 ms
```
?**全部 6.25 ms 昸?`cudaDeviceSynchronize()`（card0?*；`cudaSetDevice`、拷贝发射`cudaEventQuery`、host 汇全 0?顺带纠：`argmax_f32` 扚就是 D2H 落进去的 host 缓冲（`main_gpu2.cu:196 malloc`），**没有笺?993 KB pageable 拷贝**；?host argmax 叜 **0.203 ms = 3.2%**（`TIME_ACCT_HOST|sample_ms`）?
### 45.2 ?内部对照否掉了两丁设（我和 Worker 各一丼
**两张卡拷的是同样 496 KB**，：
- card0 ?*首** D2H 等待 = **6.24 ms**
- card1 ?*笺?* D2H 等待 = **0.214 ms**
?**同样的字节数?0 倍时间差，唯丢变量?笇次等"?*

**??6.2 ms 与字节数无关**，是**首个 D2H 完成通知的唤?驱动延迟**，每 token 叻丢次?**?`993 KB -> 16 字节` 也救不了?*?6 字节丢样付这 6 ms）我那个 argmax-on-device 方，连?Worker 刚才的推测，丢起这个对照否掉?
### 45.3 真的解法：把驱动从关键跾上挪??6.2 ms 昩动知延迟，则要去的不?传输"，是"驱动在关锷径上"?**设?argmax ?2 float + 2 int 写进 `cudaHostAlloc(Mapped)` ?host `volatile` 臗读（?CUDA 调用?*?这?**G7 已在用的机制**（mapped host + `__threadfence_system` + host 臗），不是新发明；设?argmax 昮的必要前罢?*收益来源?去掉驱动"，不?少搬字节"?*

### 45.4 批准条件（硬?**臗必须有界**：超限（?200 ms）就逢回阻?`cudaDeviceSynchronize()` 并打 WARN?*回后结果必须?*，不许超时后拿半成品数据?tie-break 必须严格复刻 `main_gpu2.cu:52` ?`if (v[i] > bv)`（严格大于东大胜）；跨卡合并 **card0 持低索引 ?tie ?card0**，比较写 `b_val > a_val`?*不 `>=`**?**判据吸条更强的**：同丢 prompt 新旧两条跾**?token 比 argmax 索引 ?2 ?*?**?`drain0` 不降 ?说明 6.2 ms ?card0 残留工作而非驱动延迟，假设证伪，也昜效结果?*

### 45.5 閲忕骇鍒ゆ柇
6.2 ms / 12.3 ms/token ?**丢?*。成了直接进 130+ 量级；不成也终于知道?6.2 ms 昻么?*两头都有价?*

## 46. ?假证伪?.2 ms 与等待方式字节数**都无?*，是 card0 上真实存在的占用

### 46.1 三种等待方式付同样的 6.2 ms
| 绛夊緟鏂瑰紡 | card0 | card1锛堝悓鏍?496 KB锛?|
|---|---:|---:|
| 阻塞 `cudaMemcpy`（A，原始） | 6.24 ms | 0.21 ms |
| `cudaDeviceSynchronize`锛圔锛?| 6.10-6.40 | 0.0 |
| **mapped volatile 臗（D，等待路径上?CUDA 调用?* | **6.10-6.30** | **0.0** |
`spin_warn=0`（自旋全部成功，没走回）`cudaEventQuery` 立即完成（拷贝已逢役）、`wall 19.023 -> 18.789`?1.2%，噪声内）?
**?不是驱动通知延迟?* 等待方式不是变量、字节数不是变量?*唸变量?哼?/ 笇??*
?**?6.2 ms ?card0 上真实存在的占用，不昻?API 的副作用?*（昺先写好的?6 条判捉预言的）

### 46.2 ?ta ?card0 没有?6.2 ms 的空?—?这是更重要的矛盾
`idle0=2.08 / busy0=16.64 / span=18.72 / resid=0.008` 全部致??**card0 有约 6.2 ms/token 的占甼昻?ta 窗口都看不的?*
**这是"仡看不见的地方"的 N ?*，且这它藏得很深不?没埋?，是**埋了点也看不?*（因为时间线致）?
### 46.3 三个候（下一轢一排除?1. **有工作在 ta 没括起来?stream ?*（最值得查）：`G7` 的零拷贝屏障、mapped 内存发布 kernel 都可能跑在别的流上?*判据：打印每 token 用到的所?stream 句柄 + 每流 launch 数?*
2. **?launch 落在扢?ta 窗口之**：列?`g6_token_align` 之前、最后一?ta 窗口之后的全?launch 点?3. **丢次开锢**（我现在朢押这条）：`6.24 ms 首 / 0.21 ms 笺?/ 与字节数无关 / 三等待方式都一样` —?这个组合很像 **page-lock / 懒初始化 / buffer 首 touch**?   `main_gpu2.cu:196 malloc(nv*4)` 昙?pageable?*若它每 token 都释?重分配，首 touch 就会落在同之内**?   **俳（若成立）：改成 `cudaHostAlloc` 丢次分配并复用，不是?malloc?*

### 46.4 Worker 的正确拒绝（值得记）
?*拒绝**做我提的 argmax-on-device，理由是：字节数已它自己的内部对照排除，我的 6 条判捊"昸昩动延?排在 argmax 之前 —?**先做 argmax 等于在一丷知不相关的变量上改代码，还?tie-break 与采样约?*
> **这是朼话丢次，Worker 用我臷写的判据挡回我自己的方。判捆对了丢次，就真的拦住了丢次浪费?*

### 46.5 当前状?臗默**?*（`ORNITH_HOST_SPIN=1` 才开），`HOST_TAIL` 默??**出厂行为 = B?1.0 tok/s?*?md5 链：pre `5906ed96` -> A `c7286dab` -> B `592e962f` -> C(计时) `3b7a1690` -> D(臗) `1828959801`?

## 47. 6.2 ms：五种解释全部排除，?`idle0` 与之矛盾 ?先核口径再决定是否收?
### 47.1 五解释袢一排除（硬证据?| 候?| 排除依据 |
|---|---|
| API 剽?| 三等待方式（阻?memcpy 6.24 / `cudaDeviceSynchronize` 6.10-6.40 / **mapped volatile 臗?CUDA 调用 6.10-6.30**）付同样代价 |
| 字节?| 同样 496 KB?*笺?* 0.21 ms |
| card0 特有 | `ORNITH_ALIGN_REV=1` 顺序反转 ?**`spin1_us=6.1-6.4`、`spin0_us=0.0`** ?时间跟着"笸等的?走，与卡无关 |
| 隐藏 stream | `cudaStreamCreate`/`cudaStream_t` ?`model_gpu2.cu`+`main_gpu2.cu` ?*出现 0 ?*，只?legacy default stream |
| 丢次开锢 / page-lock / 拷贝引擎冷启?| `pos=1..15` **每个** token 6.1-6.3 ms（一次开锢叼出现?pos=0）；`orn_gpu2_eval_token` 函数体内 malloc/cudaMalloc/cudaHostAlloc = 0；`ORNITH_PING`? 字节 D2H 预热）无?|

**归类：每 token 笸次等待必然付 6.2 ms，停顿在 host->device 提交/性路径上，由"笸等待?付账?*

### 47.2 ⚠️ 但有丢丕字不上（这昸丢轚入口?```
busy0 = 16.64 ms    span = 18.72 ms    idle0 = 2.08 ms
```
**`idle0` 叜 2.08 ms。若?6.2 ms ?GPU 全空的纯等待"，idle 就 >= 6.2?*
?**?6.2 ms 里至少有丢部分与真?GPU 工作重叠?* 參根本不是"停顿"，是 host 在等 **card0 臷队列里剩下的?*?（`starv` ?*段内** idle，`idle0` ?*?span** idle—两丏径可能不丢致，必须对齐。）
**方向巈巨大**：纯停顿 ?值得俢?50%；等尾部工作 ?俳?*?card0 少干?*（卡0 `busy 16.64` vs ? `15.835`，但号 0.8 ms?*也不上 6.2 ms** ?若有笸与因，如实?对不?）?
### 47.3 收口纾（写下来防无限投入?**已经三轮花在这个 6.2 ms 上?* Router 决定：这丢轋 ?还不清、或 ?霢要工具（生产机不装）?**就收口，记为"已知的每 token ~6.2 ms 提交跾停顿，未解，霢要时间线工具"，转去做确收益的事?*
> **它是 50%，但它已经把注意力从拿走三轮?* 丢不丢半时间但三轮无法归因的问题，继续投入的边际期望已经低于别的方向?
### 47.4 当前出厂状?`align=1 / sample_async=1 / host_tail=0 / host_spin=0 / align_rev=0 / ping=0` = B 跾?**BARE 32 token?1.3/80.4/80.6，中?80.6，三?EQUAL，无死锁?*
md5 閾撅細pre `5906ed96` -> A `c7286dab` -> B `592e962f` -> C `3b7a1690` -> D `1828959801` -> E `2db73fb5` -> F `cf3bcf13`銆?

## 48. ?6.2 ms 收口：它从来不在关键跾上?*"50%"不存在?*

### 48.1 鍐冲畾鎬ц瘉鎹?```
        wall      span      wall 鈭?span
C       19.023    18.949    0.074
D       18.789    18.715    0.074      <- 同二进制同参数，反了等待方?```
**`wall ?span` 恒为 0.074 ms?* host 尾巴?token 的贡猰?0.074 ms，剩?18.9 ms 全是设时间线?换自旋反轡序加 ping?*span 丢动没?* ?**等待机不占时间，去掉等待省不出任何东西?*

### 48.2 ⚠️ 我自己一直在用的丢且诏?**`starv` 不是 GPU idle**，它变"该 host 时间 ?该 event span"?我前面反复"`starv 6.257` = GPU 空着"?*那是读错?*。硏径是 `idle = span ?busy`（?2.08）??**这是丢丌绺好几轚读数错，不昸次的?* 以后凡是引用 `starv`，必须先写下它的定义?
### 48.3 为什?busy 号 1.03 ms 而等待是 6.2 ms（相位差?`busy0 16.864` vs `busy1 15.830` 号 1.03 ms?*解释不了 6.2 ms**?原因?*相位?*：host 丢口气?960 ?launch、整 token 不等??**跑在设前面?6.2 ms**；两张卡几乎同时收尾（span 18.949 vs 18.397），**host 变早到 6.2 ms**???6.2 ms ?host ?空闲提前?，不昍失?
### 48.4 B ?+1.8% 来历（真但小?不是?6.2 ms，是 **pageable bounce 的消?*?93 KB pageable 拷贝的驱动分?staging? host ?~0.2 ms?*量级朝就是 1-2%?*

### 48.5 收口结论（记入已知项，不修）
> ?token 朰 host ?logits 等待上停 ~6.2 ms， `--time-account` 记为 `sample`(A) ?`token_align`(B) ?host 时间?> **不在关键跾?*（`wall ?span = 0.074 ms`），token **设受限**?> 已排除七种解释：等待 API（三种同价）、字节数（同 496 KB 笺?0.21 ms）卡特异性（反转跟随）隐?stream? 丝默流）、每 token 分配（token 体内 0 次）、一次初始化（pos=1..15 ?6.1-6.3）拷贝引擎冷吊? 字节预热无效）?> **盠机无 `nsys` 也无 `ncu`，按纾?* 且按上述算术也不霢要?
### 48.6 ?真的杠杆在设?`card0 busy 16.864`?*attn 5.93?5%?* / reduce 2.13 / moe_x 3.07 / moe_shexp ?1.91 / moe_route_topk 1.62 / lm_head 0.85 / ? + idle 2.08?**?110 tok/s 霢?3.3 ms 设时间（约 20%）最大单块是 attn?*
参照：`lm_head` 已达 **243 GB/s**?99 MB，远?L2），证明引擎内可达；而整 token 平均?~76 GB/s?
### 48.7 止损纾生效了一?Router 在 47 节的损点?再不清就收??*结果正好在损前丢清了，且结?不需要修"?*
> **给高价?高不确性问题边界，是对的?* 若不设，我会在这丸存在?50% 上再耗两三轮?

## 49. attn 子测量?*丢半问题不昸??launch 夰**

### 49.1 我给的判证明昔?我 Worker ??243 GB/s 朢远的子"?*它指出这排名对一半的段?*?```
fn_kvwrite 0.1 GB/s (x2552) | dn_ngate 2.0 (x119) | fn_pv 2.1 | dn_norm 2.2 | fn_norm 2.3 | dn_qknrm 2.6
```
**但这 6 段的"理想时间"叜 0.000-0.003 ms，实?0.05-0.37 ms ?它们?GB/s 没有意义**：`dev/launch` 叜 **5.2-12.3 µs = launch 地板**??**GB/s 叜"数据?>> 地板"时才昜效指标小于地板的段，?GB/s 排序会得到完全错诚优先级?*

### 49.2 姝ｇ‘鎺掑簭锛氬彲鍥炴敹鏃堕棿 `dev 鈭?MB/243`
```
dn_gate_z 0.397 | dn_ngate 0.366 | dn_norm 0.325 | dn_conv 0.250
fn_qkv 0.230 | dn_state 0.219 | dn_qknrm 0.188 | dn_qkv 0.173
合 2.873 ms = attn ?59.5%
```
`attn` 合 **474.6 MB / 4.826 ms = 98.4 GB/s（混合）**?已达标的：`dn_qkv` **195.3 GB/s**?72.6 MB）`dn_ssmout` 169.5、`fn_wo` 169.1、`dn_state` 132.2?**?`dn_qkv` 现在的几何已经不错了?95 GB/s = 243 ?80%），我前面担心的"叜 129 GB/s"已几何调整解决?*

### 49.3 ?结构性事?**`attn` ?token 330 ?launch，最?dev/launch 5.2 µs ?地板预算 1.73 ms = attn ?36%?*
> **丢半问题不昸宽，?launch 夰?*

### 49.4 🔴 前瞻风险?10 tok/s 參先撞 host 发射?```
attn 330 ?launch：card0 host 4.584 ms?3.9 µs/次）| card1 0.835 ms?.5 µs/次）??5.5x
鍏?token 960 launch x 13.9 碌s 鈮?13.4 ms host 鍙戝皠
?110 tok/s  9.1 ms
```
**?若这丕字干凢，砍?110 之前会先?host 墙?* ?*也可能是背压**（card0 设??它的 launch 在阻塞），两者结论完全不同?**下一单必须先量干凢数字**：`orn_gpu2_eval_token` 入口/全部 launch 发完后各?`clock_gettime`，差?= 纏射时间，分卡报?**判据：纯发射 >=10 ms/token ?，先?launch 数；<5 ms ?不是墙?*

### 49.5 已批准的单一假设：`dn_ngate` 折叠
`orn_dn_norm_gated`? launch?5 KB/层，?**12.3 µs**?00 GB/s ?0.13 µs）⇒ 99%+ 地板?折进下一?`dn_out` GEMV 前?`dn_state` epilogue?判据：`dn_ngate` 0.330?、`dn_ssmout`+`dn_state` 增量 **<0.06 ms**、`attn` dev0 **4.83?=4.53**；?>=0.2 ms 则假设作废?**先不?`dn_gate_z`**?04 GB/s=43% 线，但它?3 ?GEMV 的几何问题，?`R×WPB` 有四?成才有?前）?
### 49.6 状?**BARE 80.8/80.4/80.3，中?80.4，三?EQUAL，无死锁?* `model_gpu2.cu` = `cf3bcf13`?出厂：`align=1`、`sample_async=1`，其?4 丼关关?`attn host0` 4.635 -> 4.584（−1.1%），无回逢?

## 50. 🔴🔴 朢重的一次发现：**仡成本 7.1 ms/token（占 60%?*

### 50.1 干净口径 vs 仪表口径
```
instrumented wall锛?-time-account + ATTN_PROF锛? 19.0 ms
clean      wall（什么都不开?               = 11.9 ms
                                              => 仡成本 ?7.1 ms/token?0%?```
**1650 ?`cudaEventRecord` 落在 stream 上，它们臷占备时间?*
?**`attn dev0=4.83`、`dn_ngate 12.3 µs`、`330×5.2 µs 地板` 全部昸界，绝值不能用?*
?**推：一?5 µs ?kernel 无法?event 量准—测它就把自己测进去了?*

### 50.2 必须重读的既有结论（基于带仪表的段表得出的）
- "MoE 专期?10.8 ms" -> 后来补埋点得 3.99，但那个 3.99 也带上界
- "in-engine 叜 micro-bench ?40%"
- "launch 鍦版澘 1.73 ms = attn 鐨?36%"
- "`dn_ngate` 99% 昜板，叛?0.366 ms"
**?在修好尺子之前，这些数字參作方向参考，不能作判换?*

### 50.3 host 发射墙不存在（得记的正面结?干净口径（只弢 `ORNITH_HOST_TAIL`）：
```
issue_total_us = 1.7 ms锛?60 娆?launch 鈮?1.8 碌s/娆★級
d2h_wait_us    = 10.1 ms（host 1.7 ms 发完，然后等设?wall_ms        = 11.9 ms
绌洪槦鍒?launch 鎺㈤拡锛歝ard0 1.0 碌s / card1 0.5 碌s
```
?**1.7 ms 发射 + 10.1 ms 等?= 11.9 ms** ?**token 备受?*（与 `wall ?span = 0.074` 丢致）??110 tok/s ?9.1 ms 预算里，host 发射反 1.7 ms?*完全?*?
### 50.4 Worker 主动撤回的一条自己的结论
上轮报的 `card0 = 13.9 µs/launch、比 card1 ?5.5×` ?*它自己的仡造出来的**（空队列上只?1.0 µs）；?13.9 µs 是中段 `2 ap event + 2 ta event + setdev` 充起来的?> **主动撤回臷上一轊出的结，比臷报丢丕更有价?*

### 50.5 鏂扮邯寰嬶紙涓ゆ潯锛岀‖鎬э級
1. **任何性能数字必须标注它是 `clean` 还是 `instrumented`?* 混用这两种口径是朡盜大的系统性偏川源?2. **观测弢锢必须与测量丢起报?* 段表旁边必须有一?`overhead_ms`?
### 50.6 下一步：先修尺子，再做优?`ORNITH_TA_GROUP=<name>`?*丢次只对一组?event**，event ?1650 -> 40-80，开锢应降?<0.5 ms?%）?每组同时?clean wall，反算?overhead?*overhead > 0.5 ms 则组数捻不可用?*
校准基线写?*clean wall = 11.9 ms?60 launch、issue_total = 1.7 ms?*
三组（attn / moe_x+shexp+topk / reduce+lm_head+emb）的 `dev` 之和 + idle ?span ?clean wall（?%）?
### 50.7 里程碑（口径修正后）
**BARE 80.4 tok/s锛堜笁娆?80.8/80.4/80.3锛夈€?2/32 EQUAL銆俢lean wall 11.9 ms銆?*
?110 tok/s?.1 ms）差 **1.31 ?*（按 clean wall 算）?

## 51. 尺子 v2：能记账（闭?±0.008 ms），?overhead 1.4-2.2 ms 朾?
### 51.1 五组实测（`clean_ref = 11.9 ms`?| ?| markers/?| instr_wall | overhead | 闐 |
|---|---:|---:|---:|---|
| attn (every 4) | 15 | 13.309 | **1.409 (10.6%)** | diff **-0.007** |
| moe_x+topk (every 8 off0) | 45 | 14.097 | 2.197 (15.6%) | -0.008 |
| 鍚屼笂 off3 | 45 | 14.025 | 2.125 | -0.008 |
| 鍚屼笂 off5 | 45 | 13.767 | 1.867 | -0.008 |
| shexp,sh_,reduce (every 4) | 28 | 13.440 | 1.540 | -0.008 |

**记账闐?±0.008 ms**、`unmeasured` 单独成不再冒充 idle、gap 表已抑制?**?overhead 全部 >0.5 ms ?按既定则，五张表全?"suspect"?* 尺子?7.1 ms 降到 1.4-2.2 ms?-5x），**没达?*?**拟合：overhead ?1.0 ms 固定 + ~26 µs/marker**（每 marker 4 ?CUDA 调用：record×2 + elapsedTime×2；加?token 两 `cudaEventSynchronize` ?~1 ms 地板）?
### 51.2 ⚠️ Worker 臊?bug
`TA_X_*`（G25 ?6 段）?enum 里排?`TA_RESID` 之后，它?`seg >= TA_NORM_PRE && seg <= TA_RESID` ?逐层? ?**6 段漏在 stride 之，实际了全 40 ?*??那三?moe "交叉验证"只证了**重?*?.611/4.581/4.502，差 <2.4%），**没有验证外推**。已俹如实说明?> **又一?判据的边界写错，静默放过了本该过滤的东??* ?`LIN_MAX`、`rsel[16]` 同一类?
### 51.3 ?"MoE 不可外推"袯实，且比预想更极?per-marker spread?0 样本）：
| seg | min | med | max | **max/min** | 鍒ゅ畾 |
|---|---:|---:|---:|---:|---|
| **attn** | 0.090 | 0.099 | 0.117 | **1.31** | ??×40 ?**3.96 ms?.6-4.7?* |
| moe_route_topk | 0.022 | 0.027 | 0.031 | 1.41 | 杈圭晫 |
| moe_shexp | 0.005 | 0.006 | 0.011 | 2.31 | 鉁?鍖洪棿 |
| **reduce** | 0.021 | 0.023 | 0.056 | **2.69** | 鉁?鍖洪棿 |
| **moe_x_gate** | 0.011 | 0.025 | 0.033 | **3.11** | 鉁?鍖洪棿 0.44-1.32 |
| **moe_x_down** | 0.009 | 0.022 | 0.048 | **5.31** | 鉁?鍖洪棿 0.36-1.92 |

?**MoE 层间?3-5 倍，按层外推丢律作废?* `reduce` ?2.69 也否掉了"reduce ??**?必须报区间，不给单值?*

### 51.4 现在唯一可信的数
**`attn` ?3.96 ms / 11.9 ms ?33%?.6-4.7?*?*`unmeasured` ?8 ms 仍是黑?*
`token_align` host 9.2-10.1 ms，与干净跑一??**再证实设受限**?
### 51.5 下一步（已批准，两问必须先答?1. **拆掉?token 两 `cudaEventSynchronize`**（token 朰?drain ?多余），盠固定地板 1.0 -> 0.1 ms
2. **先答：`cudaEventElapsedTime` 昐占备时间？** 按文档它昺 host 侧（解析两个时间戳差），**不?*?   - 若不??26 µs/marker 全是 `cudaEventRecord` 的成朼~13 µs/次）?**"减少调用次数"解决不了，必须合?marker（每 4 层一丼**
   - **若是后，整个"逐层 event"思路在这丼擎上就不成立**，必须改成分组粗?+ 干净 wall 对账
3. **unmeasured ?8 ms 粗分?*? 块：moe 全部 / reduce+resid+norm / lm_head+emb+sample / 其余），每组 5-10 marker，给四表每行带 overhead

## 52. Round 15：上下文上限 64K、塅=解码速度、`head_ms` 85% 昁?
### 52.1 🔴 朢大上下文 = **65536?4K?*?28K 弢不了
```
65536  | OK
131072 | FAIL 鈥?orn_kv_new: cudaMalloc 5368709120 B failed: out of memory
```
**KV 实测?28K 霢每卡 5.0 GiB**? 40 KB/token/卡）。我按源?`n_kv_c=1` 算的 10 KB/token **低估?4 ?*?权重 9.79 GiB + KV 5.0 = 14.8 of 15.6 GiB，只?0.8 GiB ?ws ?失败??**charter 的?28K >=90 tok/s」今天连门都进不去?* 三条跼?`--kv-f16`（KV 减半?2.5 GiB，但改变数非位等价）?3050 ?8 GB ?KV 容器（STATE §21 的构想）?放弃 128K?
### 52.2 🔴 **没有批?prefill：塅速度 = 解码速度 ?83.7 tok/s**
```
gpu  512 prompt + 2 gen tok in 6.13 s => 83.7 tok/s (12.0 ms/token)
```
514 token / 6.13 s = 83.7 ?**提示词是丢?token 丢?token 走的**??**8K 提示词约霢 98 秒才出丢中?* 生产上是致命的llama.cpp ?P100 上有 batched GEMM，prefill 能到数百 tok/s??**这是丢上能缺口，不是优化**，需单独立项?
### 52.3 鈿狅笍 `head_ms=10.5`锛堝崰 wall 85%锛夋槸**鍋囩殑**
```c
model_gpu2.cuh:166   double head_ms;   /* output_norm + LM head + logits D2H */
model_gpu2.cu:5364   g->tm.head_ms += (g6_now() - th) * 1e3;   // host 鏃堕挓
```
**?它是 host 时钟窗口，里面包吂次阻塞的 logits D2H —?即把已证?免费"?6.2 ms 等待算了进去?*
真实 head ?`output_norm` + `lm_head`?.86 ms @ 243 GB/s? 丢次不占关锷径的等待?**?"head ?85%、一轏?这个假作废?*

### 52.4 ?今天笺次同丢丝
丢丕字里包了丢?*免费?host 等待**，于昜起来占主导：
- 笸次：?6.2 ms ?50%"（`sample` host 6.24 ms）??`wall ?span = 0.074` 否掉
- 笺次：`head_ms` ?85%" —?定义里就写着?`logits D2H`

**新纪律：任何 host 时钟窗口内的数字，若包含丢?等待设"，必须先?`wall ?span` 判定该等待是否免费，再决定能否当占用读?*
**推：`dense/moe/sync/head` 这分解?host 时钟口径，不能与 device span 直接相加或比较?*

### 52.5 鐘舵€?**80.4 tok/s銆?2/32 EQUAL銆佺敓浜?http=200銆?* 涓婁笅鏂囦笂闄?64K銆?

## 53. 🔴 目标变更（用户）+ MTP 否决

### 53.1 新目标（按序，已写入 goal revision 3?1. **解码 >=100 tok/s**（当?80.4?1.9 ms clean wall ?霢 9.6 ms，砍 2.3 ms?2. **预填?>=1500 tok/s**（当?83.7?3. **上下?>=512K**（当前上?64K?28K ?OOM?
**用户裁定**?*允 KV 量化**（int8）；**prefill 叏?llama.cpp / Strata 的代?*?
### 53.2 三项可行性（基于实测，不是估算）
**?100 tok/s：可行?* `dn_qkv` ?195 GB/s?43 线的 80%）证明引擎内叾；MoE 专?3.00 ms ?~65 GB/s，有 2 倍空间?
**?1500 tok/s prefill：可行但贴着硻上限?*
```
8192 token 鈮?4.9e13 FLOPs锛堟椿璺?~3.0B/token锛?2xP100 fp32 宄板€?18.6 TFLOPS => 100% = 3150 tok/s
1500 tok/s 霢?48% ?fp32 峰持绮?```
P100 ?tensor core（fp16 19 TFLOPS 但精度不够），只?fp32 FFMA?*48% ?写得好能做到"的位罢?*
带不是?192 token 会 256 丸家全袢中?6.3 GB 专权重丢遍（11 ms），FLOP 主?**代价：需新写 batched GEMM（Q4_K/Q6_K）批量注意力（因果掩?变长）批?MoE（专家分?sort）周级工程?*

**?512K：只?int8 KV （用户已批准）?*
```
实测 KV = 40 KB/token/卡（来自 128K ?cudaMalloc 5.0 GiB?512K x 40 KB = 20.0 GiB/?+ 权重 9.79 = 29.8 GiB  vs 叔 15.6  ??1.9x
fp16 KV: 10.0 + 9.79 = 19.8  鈬?浠嶈秴
int8 KV:  5.0 + 9.79 = 14.8  ?勉强
```
⚠️ **已知：fp16 KV 就会?g2 两项?1e-3**（`attn_L07` 1.268e-3、`attn_L11` 1.065e-3）；int8 会更巢?*512K 将不再是位等价，必须单独丢?量化上下?验收标准（困惑度/生成质量），不能沿用 32-token EQUAL?*

### 53.3 鉀?MTP 鍚﹀喅锛堝疄娴?蟿锛?```
seg b1: a=0.5685  tau_k3=1.075  tau_k4=1.180
seg s1: a=0.0075  tau_k3=0.008  tau_k4=0.008
鐩堜簭骞宠　: k=3 闇€ tau>1.61   k=4 闇€ tau>2.19
```
**即使朢好一段也叜 1.075，远低于 1.61。间差 78 ???MTP 头文本极不稳定?*
`same_as_next=0.0000`（它不是抄下丢?token，是?MTP 头）；`probe2` 24 种接线组?`hit_t2` 朢?3/12 ?**不是接线错，昮朝就弱**??**MTP 跺放弃。省?1-2 天?00 tok/s 參靠备侧优化?*

### 53.4 朧释项（待?`/home/yu/mtp/mtp-q2_0.gguf`?89 MB?3:56-23:59 写入? `.mtp_fetch.lock`、`mtp-inventory/manifest` —?**不是朡盻何一单发起的**，在生产机上写盘已两提用户?

## 54. MTP 复核丼用户要求?先查 bug，别先㨡??
### 54.1 我这个结论下早了，用户的质疑成立
G32 ?τ 测量有两段结果：`b1: a=0.5685?46 ?83）`、`s1: a=0.0075?33 ?1）`?**`a=0.5685` 在最好的丢段上其实?看起来?的数**（真 MTP 头典?60-80%）??**段间?78 倍才昼常信号这更像"某个位置/缓存相关的东西算错了"，不?头弱"?*
我上丢轛接判"MTP 已"，跳过了对实现本躚怢疑?*这是判断下早了?*

### 54.2 `/home/yu/mtp/` 的归属（已查清，不是我的子智能体?`mtp-inventory.md` 笸行：`# MTP block in the BF16 checkpoint ?31 tensors, 5.214 GB, in 28 shards`
张量?`mtp.fc_embedding` / `mtp.hyper_connection_mixer.*` / `mtp.layers.0.mlp.experts.gate_up_proj 512x1280x2560`?| | 木?| 那个 `mtp/` |
|---|---|---|
| hidden | **2048** | 2560 |
| 专家 | **256** | 640 |
| MTP 张量 | `nextn.eh_proj/enorm/hnorm/shared_head_norm`?*4 ?*?| `fc_embedding`/`hyper_connection_mixer`?*31 ?*?|
**`hyper_connection_mixer` ?DeepSeek 系结构，木型一七没有?*
?**昏丢丨型的 MTP 权重，非朡盏起?* 我的子智能体全程 `ornith35b/ornith-q4.gguf`；`mtp/` 盽建于 15:21（`lamina` 子目?root 扢有），我?G32 ?22:58 才开工抓取进?23:59 写完后已逢出?**?已明死?Worker 下载外部权重、止参?`mtp/`?*

### 54.3 G33 取证审：五丫疑（按可能排序）
1. **MTP 层的 KV 缓存**（最怢疑）：`blk.40` ?full-attn 层，霢?*臷丢?KV**，由"整个前缀跑过 blk.40"建立。若叮单位罢KV ??attention 没历??垃圾。G32 ?`kv=fresh/accum` 试过?**n 叜 12**?2. **RoPE 位置**：MTP 消费 `t_{i+1}` ?embedding，位罺?`i+1`（或 i+2）?*错一??attention+RoPE 全错，且错随位罏??这能解释 78 倍间差?*
3. `enorm`/`hnorm` 各作用于哸?+ concat 顺序（`eh_proj` ne0=4096 ne1=2048 ?4096 ?2048 出；标准 Qwen ?`concat(hnorm(h), enorm(e))`?4. `shared_head_norm` 之后昐霢额 scale 再接共享 `output.weight`
5. 涓绘ā鍨?`h` 鍙?final_norm **涔嬪墠**杩樻槸涔嬪悗

**扏策略**：先固定 ③④?为标?Qwen 式，单独?①×② = 8 种，**n?00 × 3 ?*（G32 ?12 位置夰）?
### 54.4 ?新 baseline 对照（这昈"接线?还是"头弱"的分水岭??**主模型自己在位置 i+1 ?top-2 候?*"作平庸测器，报命中率：
- **MTP 鎵撲笉杩?baseline** 鈬?澶寸‘瀹炲急
- **MTP 远强?baseline 但绝对低** ?接线仍有
**这条能防止我仆次把"接线 bug"诈?模型能力不足"?*

### 54.5 鍒ゆ嵁
- 某组合三?`a` ??.60 且间差 <2 ??**找到 bug**
- 朢好组合仍 <0.40 或间差?>10 ??如实?仍未俥"，列出已排除?- **丢律报"命中?总数"**，不许只报比例（要能算置信区间）

## 55. ?MTP ?bug 找到?—??*我的审文档**?concat 顺序写反?
### 55.1 bug 本体
`docs/design/10-mtp-audit.md` §1.2 原写（ 54 行）?```
| M3 | c = concat(hu, eu) | 顺序：hidden 在前，embedding 在后 |
```
**G32 ?72 格接线扫描证明这昏的?*
| 鎺ユ硶 | a | 璇存槑 |
|---|---:|---|
| hidden 在前（文档原写法?| **0.0075**?33 ?1?| τ?.008，完全失?|
| **embedding 在前**（前 2048 = `hnorm(embd)`，后 2048 = `enorm(h)`?| **0.6753**?65 ?314?| 唸活着的接?|
?**norm 归属（M1/M2）是对的**，错的只?M3 的顺序?**?那个"78 倍间差"不是模型弱，昖档把接线写反了?* 用户质疑正确，我笸轻论下早了?**已修** §1.2 M3，并加了"H2 教"块：**?接受率接?0 但张量形状全?，先怢?concat 顺序/norm 归属，再怢疑模型能力?*

### 55.2 俥后的真实 τ?65 位置? 段）
```
单接受?a = 0.6753?.5685 / 0.7853 / 0.6603?τ_k2 = 1.131(几何) / 0.675(直接)
τ_k3 = 1.439(几何) / 1.000(直接)   门 1.61  -> ?11% / 38%
τ_k4 = 1.647(几何) / 1.135(直接)   门 2.19  -> ?25% / 48%
```
两定义?31-45% ?**接受不是几何分布（命丈簇）?/(1-a) 会高?*?`τ_k4` 逐 1.18/2.27/1.57，跨?92% ?**τ 强依赖文?*（代码曾化成 6-token 徎才过线）?
### 55.3 ?结：bug 俺，但仍不建?MTP（理由完全不同了?按计文档自己的成本模型?- **k=4 = 57.8-62.9 tok/s（比基线 80.4 慼**
- **k=3 = 66.1-73.6锛堟墦骞虫垨鏇存參锛?*
- **k=2 = 76.1-87.9?.15-1.33x）?唸有余量的；但?直接测量 τ"叜 0.90-1.04x**

**?真的原因不?头弱"（a=0.675 昐格水平），是"这个架构验证丢遍太?**?专流量?k 线涨、delta-net state 必须串推进 k 次（30 层）?**?MTP k=2 朢乐 88 tok/s，达不到阶盠 100。不建作为主路径?*

### 55.4 `/home/yu/mtp/` 清理与溯源（用户要求?- **已删 6 GB**（df 311G?05G）：`mtp-q2_0.gguf`(889 MB)、`*.json`、`rt/`、`tensors/`、`.mtp_fetch.lock`
- **剩余 `lamina/`（root 扢有，?786 MB）删不掉**：`sudo` 霢密码，非免密。需用户执 `sudo rm -rf /home/yu/mtp`
- **溺结果：找不到来源?* ?cron、无 systemd timer、journal 无相关录无脚本引用 `mtp_fetch|mtp-manifest|mtp-q2_0`、无活跃进程?- **不是朡?*：内容是另一丨型（2560 hidden / 640 专 / `hyper_connection_mixer` = DeepSeek 系），与木型（2048 / 256 / 4 ?`nextn.*`）完全不符；`mtp/` 建于 15:21（`lamina` ?root），我的 G32 22:58 才开工?

## 56. ?用户提醒：MTP ?3050 这条我从没试过（?7 轏过就为?
### 56.1 鎴戠殑鐤忔紡
用户朢初的原话昢 3050 ?MTP 来节省算力我在 7 轛应过丢次，**之后判定 MTP 死掉时完全没?3050 纳入**，一直按"草?P100 上串行做"算成朢?
### 56.2 它改变的?*分母**（这昅锼
`T_verify` 不受草位置影响?*草如果?3050 上且?P100 的验证趟重叠，草稿成朰?T_iter 里消失?*
| k | T_verify(估算) | tokens/迭代 = 1+τ(几何) | ms/token | tok/s | vs 80.4 |
|---|---:|---:|---:|---:|---:|
| **k=2** | 20.5 ms | 2.131 | 9.62 | **104** | **1.29x** |
| k=3 | 25.7 | 2.439 | 10.54 | 95 | 1.18x |
| k=4 | 30.8 | 2.647 | 11.64 | 86 | 1.07x |
之前那个「k=2 = 76-88」把草成本记在 P100 上串行付了?*挈 3050 后那 5-8 ms 从关锷径消失?*

### 56.3 我把"3050 显存"当理由，昡述含?| | 3050 叔 | MTP 霢 0.93 GB（层 0.509 + lm_head 0.417?|
|---|---:|---|
| **弢?测试**（`svc_stop.sh` ?strata，约 90 s?| **7.9 GB** | ?轻松 |
| **朢终生?*（strata 同时跑） | 0.78 GB | ?装不?|
**弢发测试完全没—我每弢窗本来就在停它?* 不拿它当理由挡住验证?叜"朢终与生产共存"这一层是真实（把 strata 挈 P100 / 缩它上下?/ 让它少占），**属交付前**?
### 56.4 决定 MTP 生的两东定数（G34 在做?1. **τ 的定?*：几?`τ=Σa^i` 假狫接受，但实测**命中成簇**，高?31-45%?   正确兼?*`E[accepted] = Σ_{i=1..k} P( 丿绑?`**，其?`P() = #{连续命中 的位置}/总位置`?   ?**若合?τ_k2 ?.05，k=2 过线（~100 tok/s）；?<0.90，k=2 也不过线，MTP 彻底结束?*
2. **`T_verify(k=2)` 实测**：所有估算都基于审文档?20.5 ms?*必须实测**?   ?**?>23 ms，k=2 掉到 90 以下，MTP 结束?*

### 56.5 椋庨櫓浠嶇劧鐪熷疄
3050 霢?**sm_86** 编译（二 arch）但 **MTP 昔丢"错了也无?的部?*（拒绝采样保证输出与顺序解码完全丢致），所以这昼入二 arch 朢安全的位罢?

## 57. ?MTP 朢终判定：死于**验证趟的架构成本**，与草成本无关

### 57.1 我算错了丢丏径（Worker 抓到??`ΣP()` 定义?k 数的?*草?*，?*验证 k 不稿需?k+1 ?query 位置**?我原表用? 不稿的 τ」配了? 丽罚 T_verify」?*不自洽，104 tok/s 那个数是错的?*

### 57.2 正确重算（?来自 465 位置实测，无几何近似?```
P(鈮?)=0.6753   P(鈮?)=0.3247   P(鈮?)=0.1355   (n=465, bootstrap CI)
tokens/iter = 1 + ΣP(≥i)
```
| query 位置 | T_verify | 草?| tokens/iter | tok/s |
|---|---:|---:|---:|---:|
| **1锛堜粖澶╋級** | **12.4 瀹炴祴** | 0 | 1.000 | **80.4** |
| 2 | 20.5 | 1 | 1.675 | 81.7 |
| 3 | 25.7 | 2 | 2.000 | 77.8 |
| 4 | 30.8 | 3 | 2.135 | 69.3 |

**鍗曡皟涓嬮檷銆俴 瓒婂ぇ瓒婃參銆?*

### 57.3 涓轰粈涔堬紙鍏抽敭璐︼級
多一?query 位置?**8.1 ms**?0.5?2.4）或 **5.2 ms**?5.7?0.5）?80.4 tok/s ?8.1 ms ?**0.65 token**?.2 ms ?**0.42 token**??**`P(?) = 0.3247 < 0.42`。付不起?*
?**即使草完全免费?050、时间归零），验证趟机就不划算。这昞构成朼不是草成本?*
鈬?**MTP 缁撴潫銆?050 涔熸晳涓嶄簡瀹冦€?*

### 57.4 两轮诈的根因（都已俼都下来?1. `10-mtp-audit.md` §1.2 concat 顺序反了 ?`a` ?0.0075 ?0.6753?*已修文档**?2. k（草稿数）与 query 位置数不匹配 ?104 ?81.7/77.8?*朽?*?**?两都是"口径/接线错"而非模型能力。教讼任何 speculative decode 的收益估算，必须同时标明 (草? 验证位置? 期望接受? 三个量，缺一丰会算错?*

### 58. 用户质疑?袿略的优化"(审结果)
用户在会话中给过的方向，逐条核?| # | 用户原话 | 状?|
|---|---|---|
| 1 | **"我不介意你使用汇编进行编?** | ?**完全没做**。`ls *.s *.ptx *.cubin` = NONE、源?`asm volatile` = **0 ?*。我叔 CUDA C。`matvec_sass_guard.sh` ?*防回归门?*，不昉写优化我丢直拿它当"管了底层"的证换?|
| 2 | **"?MTP 解码或?DFlash 这"** | ?**DFlash 全文 0 命中**，从术?|
| 3 | **"参其他针对特定架构的引擎设思路"** | ⚠️ 叢鉴?`rows-per-warp`（r2/w2）`mmvq-f16-sm60`(+9.5%) **朧?*；PR #26264 ?**Pascal `__launch_bounds__(...,1)` / min_blocks = 代码?0 ?* |
| 4 | **"不忘了 3050…以?8G 显存"** | ?STATE §21 写了"3050 朢好用?128K KV 容器"?*从未实现**（`KV cache 容器` 0 命中）?*而现在 512K，int8 KV 每卡 5.0 GiB?050 正好 8 GB —?这条袿的构想昜霢要的** |
| 5 | **"试着利用剩下 300 瓦的效率"** | ⚠️ 接上?HA，只成功采到丢次（且差点甼?*从未把功率作为并行度验收指标** |
| 6 | **"尝试?3050 ?MTP"** | ⚠️ 提过又丢，提醒两?*现已证伪?7.3），?丢掉"机昵程失?* |
| 7 | **"叻借鉴 Strata 的路"** | ⚠️ 21 处提及但 G7 后停滞；叢鉴了零拷贝屏障 |
**?朢该补?1（手写汇编，用户明确授权、有 SASS 守卫只、引擎卡在带 8%/发射成本高）?#4?050 KV 容器，直接服?512K 且不霢新内核）?*

## 59. 🔴 MTP 判定笸次翻轼`a` 其实?**0.780**，头从来不弱

### 59.1 我上次的文档""落在四格里最巚那一?G33 ?n=100/?× 3 段跑了完整四格矩阵：
| `hnorm` 缁欒皝 | concat | 鍛戒腑/300 |
|---|---|---:|
| hidden锛堟枃妗?M1-M3 鍘熷啓娉曪級 | `[hnorm(h), enorm(e)]` | 3 |
| **hidden** | **`[enorm(e), hnorm(h)]`** | **234 = 0.780** ?唸正确 |
| embedding | `[enorm(h), hnorm(e)]` | 5 鈫?**鎴戜笂娆℃敼鎴愮殑** |
| embedding | `[hnorm(e), enorm(h)]` | 133 = 0.443 |
**?张量名不反：`enorm` ?embedding ?norm、`hnorm` ?hidden 的必须改 M1/M2，且 embedding 在前?*
**已按实测重改** `10-mtp-audit.md` ?M1/M2/M3（三改，这附完整四格数捼?
### 59.2 那个"78 倍间差"?*接线混淆**，不昖朾?`s1` 跑于 23:02、用的是 23:18 之前的二进制?*?`G32_SWAP/G32_ORDER` 弢?*，struct memset 后默?swap=0/order=0）；
`b1/b2/b3` 跑于 23:20-23:23，是 swap=1/order=1?*两昸套接线?*
?**G32 里我捻?头文本极不稳定"的那?78 倍差，根朸存在?*

### 59.3 猸?baseline 瀵圭収鍐冲畾鎬у湴璇佹槑"澶翠粠鏉ヤ笉寮?
```
主模?top1@i+1 = 279/300（贪心下必然 100%，它就是老师?主模?top1@i（两步? 1/300 = 0.003
MTP 姝ｇ‘鎺ョ嚎           = 234/300 = 0.780
```
**MTP ?主模型自己往前推两"?260 ??头是真的强之前所?头弱"的判斃明线错?*

### 59.4 其他维度全被排除
- **kv**：累加前缢 KV **更好**（链式 1 ?258/300=0.860 > ?KV ?0.780）⇒ MTP ?KV 就是 `blk.40` 跑完整个前缀，接对了
- **pos**锛氬繀椤?= `p`
- **headnorm**：直接接共享头（shn 234 / output_norm 233 / none 203）⇒ 不需额外 scale
- **h 取点**：final_norm 之前 234 > 之后 226 ✓（?G32 丢致）

### 59.5 τ_k3 = 1.900 / 1.710 / 1.220 —?仍未?盈亏?1.61?*b1、b2 过，s1（chat，唯丢非化）不过?*
⚠️ **b1/b2 的续写是逢化重复循?*（chain3=93?7/100）⇒ τ 偏乐观；**s1 干净，τ_k3=1.22 < 1.61?*
?a=0.78 估：k=1? 位置）≈ 1.78/20.5 = **86.8 tok/s?.08x?*；k=2? 位置）≈ **~94?.18x?*??**MTP ??变成"正向但依赖文朼且不足以?100"?*

### 59.6 ?我这丢丈定翻了三次，根因都是**我自己的接线/口径?*
1. concat 顺序反了 ?诈 a=0.0075?头弱"
2. 文档叔丢半（?M1/M2 ?+ ?M3）⇒ 落进 5/300 那格
3. k（草稿数）与 query 位置数不匹配 ?104 tok/s 算错
**?新纪律：任何 speculative-decode 结，必须先满足三条再下判：(a) 接线四格矩阵全跑过；(b) ?baseline 对照（否则分不清"头弱"?接线?）；(c) 收益式里同时标明（草稿数, 验证位置? 期望接受数）?*
**缺任何一条，我就參笛次判错?*

## 60. 🔴 G36：KV ?30  slot?5% 显存浴）修 ?上下?64K?99K，位等价

### 60.1 40 KB/token 之谜 = 丢东 bug
`orn_kv_new` ?`n_layer = hp->n_layer = **40**`（`model_gpu2.cu:2080`），**但只?10 层是 full-attn、真正用 KV**?0 ?delta-net ?ssm state）??**40 ?KV slot ?30 丘死空间?* `kvcache.cu:16-19` 的注释自己写了（?layer id 索引扢以留 40 位）?另：K ?V 各一?`cudaMalloc`，日志的 `5,368,709,120 B failed` **变 K**，V 笺次才 OOM ?**失败提示不代表真实需?*?**真实 KV = 80 KB/token/卡（不是 40）?28K 实需 10 GiB/卡，不是 5?*
**叿**：按代码算出的边?**76,551 token** 正好落在实测?4K OK / 128K FAIL」之间?
### 60.2 上限衼G36 静推算）
| 做法 | 上限 | 位等?|
|---|---:|---|
| 鐜扮姸锛堜笉鏀圭爜锛?| 75K | 鈥?|
| 浠?`--kv-f16` | 149K | 鉁?|
| **trim 30 搴?slot + fp32** | **299K** | **鉁?淇?* |
| trim + fp16 | 596K | 鉁?|
| trim + int8 | 1180K | 鉁?|
?**trim+fp32 昽见的"纵"：改丢万数?.7 倍上下文、零精度代价?* 512K ?trim+int8 叜 2,596 MiB/卡余 3,387 MiB?*3050 完全不**?
### 60.3 ?"3050 ?KV 容器"判（用户构?+ 我忘掉又想起的那条）
- **容量**：两?KV 合 **20,480 MiB > 3050 ?7.9 GB**
- **延迟**：每 step 每卡?PCIe ?10 层?12×ctx。fp32 512K = 10 GiB ?**3,355 ms/token**（int8 ?839 ms）?20 ms 预算?ctx 上限叜 **3,125 token**
- ?3050 要同时两卡 KV ?不???token 等慢?**?算术上不成立。幸好先算账没写代码?*

### 60.4 🔴 战略冲突：带宽才昡墙，不是分配?attention ?token 全扫 KV?12K 时：
```
int8: 2.5 GiB/鍗?-> 8.5-10.7 ms
fp32: 10  GiB/鍗?-> 34-43   ms
=> 512K + int8 鈮?16 ms/token = 62 tok/s
```
**??12K」与「高速解码在 2×P100 上互斥?* 要同时满足必须靠 **KV 淘汰/稢?*，不昈配器?299K（trim+fp32）时扏量只?512K ?58%，还能高速?
### 60.5 精度?e-3 对任?KV 量化都不到
int8 相 RMS **5.3e-3 - 7.3e-3**，是 fp16(2.8e-4) ?**19-26 ?* ?外推 attn 请 2-3e-2?**必须换验收标?*：logits top-1 512/512 + top-5 >=99.9%、本地?ppl(<=+1/+2/+3.5% @8K/64K/512K)、needle 棢?>=15/16、生成前缢匹配 >=80%?
### 60.6 待定?`free=4697.5 MiB`?4K 那）与代码推算?861 矛盾，但恰好等于"10 slot ?KV"，疑似那次是 `n_layer=10` 的旧调用。需要那次运?card 0 ?`vram=~/free=` 原才能定?

## 61. ✅✅ G37：上下文 **64K ?256K**，位等价，只改一万?
### 61.1 修法
`orn_kv_new` ?slot 映射（full-attn ?id ?紧凑 slot 0..9），`attn.cu` 丢行未劼接口签名不变，只?kvcache.cu 内部映射）?`ORNITH_KV_TRIM=0` 叛逢?*默弢**。顺带修了导?OOM 提示（现在会?`K is already held (...), so this cache needs ... in total`）?
### 61.2 瀹炴祴锛堢洰鏍囨満锛?```
trim=0, n_ctx=131072:  K 5.37 + V 5.37 = 10.74 GiB  -> FAIL_OOM
trim=1, n_ctx=131072:  K 1.34 + V 1.34 =  2.68 GiB  -> 璺戦€氾紙鎭板ソ 1/4锛?trim=1, n_ctx=262144:  K 2.68 + V 2.68 =  5.37 GiB  -> 璺戦€?```
**128K ?KV ?10 GiB ?2.5 GiB，?1/4?0/40 ?slot）?56K 现在用的 5 GiB 正是之前 128K ?OOM 的量?*

### 61.3 浣嶇瓑浠蜂笌鏃犻€€鍖?```
BARE 32 token x3: 79.7 / 80.0 / 81.1  全部 EQUAL（基?80.4，噪声内?g1 PASS / g3 PASS / g4 PASS (checked=40/40)
g2 = 9/11 —?两项 FAIL 正是已知 fp16-KV 项（attn_L07 kv16=1.268e-3/kv32=2.498e-6；attn_L11 1.065e-3/1.718e-6），不是回归
SASS_GUARD PASS
```

### 61.4 ?512K ?不可?变成"叾"
| 512K ?KV（trim 后） | 每卡 | + 权重 9.79 |  |
|---|---:|---:|---|
| fp32 | 10.7 GiB | 20.5 | 鉁?|
| **fp16** | **5.4 GiB** | **15.2** | **?紧但** |
| **int8** | **2.7 GiB** | **12.5** | **?宽** |
**trim=0 ?512K ?fp32 KV ?42.9 GiB/卡（?2.7 倍，无解）；现在 int8  2.7 GiB?*

### 61.5 ⚠️ 但带宽仍昡墙（G60.4?512K + int8 ?attention 下限 **8.5-10.7 ms/token ??62 tok/s**?**?512K 能开了，但满上下文时忸了?* 要同时高速必须上 KV 淘汰/稢疏?**299K（trim+fp32）是当前"位等?+ 还能高?的最优点?*

### 61.6 里程?**上下?64K -> 256K（测上?299K?*；decode ?80.0 tok/s（噪声内）；三阶段目???无解"推进?霢量化 + 接受带代价"?

## 62. ?G38：塅?48% 判据**通过** —?1500 tok/s 昷程量，不昉理问?
### 62.1 实测（独立探?`engine/cuda/prefill_probe.cu`? 次中位数?```
gate/up  M=4096 K=2048 N=512:  1.656 ms  -> 5.187 TFLOPS = 54.5% 峰（朢巍?48.9%，仍过线?down     M=4096 K=512  N=2048: 1.510 ms  -> 5.688 TFLOPS = 59.7%
FFMA 标定 9.284 TFLOPS = 标称 9.523 ?97.5%  ?卡未袅租户干扰，数叿
```
**笸七跑的变体、没调优?* 变体对照：v0 朴素 BM=1 ?0.192 TFLOPS(2.0%)；v1 BM=8 ?1.371(14.4%)；v3 8x8=64 紊??3.778(39.7%?*反更?*?20 寄存?+ 33 KB smem ?1 block/SM)?
### 62.2 ?完全不受带约束
```
权重流量 0.36 GB/s  vs  叔 406 GB/s   ?0.1%
```
| 褰㈢姸 | TFLOPS | 宄板€煎崰姣?|
|---|---:|---:|
| GEMV M=1（现在的 prefill?| **0.50** | **0.5%** |
| 鍚屾潈閲?batch 鍒?M=4096 | **5.19** | **54.5%** |
**?100 倍差距塅叜 83.7 不是硻不，是形状没用对?*

### 62.3 鍙嶇畻 1500
```
绾?GEMM 涓ゅ崱 10.4-10.9 TFLOPS => 1729-1808 tok/s 褰撻噺
?20% ?attention/elementwise/跔 => 1447
鎵?30%                              => 1266
```
**?1500 叾但零余量**：非 GEMM 部分?<=13%。完?prefill 现实预期 **1200-1500**?*瓶已不?GEMM**?
### 62.4 馃敶 瀹炵幇鎴愯触鐨勫敮涓€鍓嶆彁
```
BM=1   -> 2.0% 宄板€?BM=8   -> 14.4%
BM=128 -> 54.5%
```
**?batch 必须真的?BM>=128 组。拆小了全部收益归零?* 这是 G38 朢重的告?
### 62.5 战略转向（用户决定）
用户选择 **选项 C：fork llama.cpp，移植我仚解码内核**?反 llama.cpp 完全弢?）?理由：阶段②⑼预填?/ 长上下文）llama.cpp 白，阶①（解码）保留我仚 80.4?**G40 在测 llama.cpp 基线**：pp 1K/8K/32K?28K/512K 能否弢、q8_0 KV 上限、split-mode 选型?**这个测完才能判断"fork 能白拿少重做多少"?*

## 63. ✅ ③ 512K 达成（`--kv-f16`），但顺带挖出**长上下文 attention 的巨大低效**

### 63.1 512K 实测通过
```
--n-ctx 524288 --kv-f16:  OK（rc=0，真生成 8 token）
KV/卡: K=V=2,684,354,560 B，合计 5,368,709,120 B
f16 相对 f32 精确 2.00×（131072: 1,342,177,280 -> 671,088,640 B）
实测最大 ctx = 524288，free 仅 585.5 MiB（驱动打 OVER 15 GiB!）
内核硬顶：scores grid=(n_head, ceil(nt/8))、gridDim.y<=65535 ⇒ pos <= 524279（pos=524288 实测 rc=-18）
```
**fp32 默认路径未被污染**：BARE×3 全 EQUAL、last-step wall 11.6/11.4/11.4 ms（＝G37 同值）。

### 63.2 🔴 但长上下文速度极差，且 G36 的"62 tok/s"是错的
`g39-kvscan` 实测（合成口径）：
```
ctx 每翻倍，tok/s 减半：32K 13.2 / 128K 3.66 / 256K 1.83 / 512K ≈ 0.9
attention 扫描带宽：f32 10.7 GB/s、f16 4.9 GB/s
```
**⇒ 根因不是带宽总量，是 `attn_pv` 只发 8 个 block**（56 个 SM 上只有 8 个）⇒ 1-2% 带宽。
**⇒ G36 假设"512K 带宽受限 ⇒ 62 tok/s"被实测推翻**（真值是 0.9-1.8，差 30-60 倍）。
**⇒ 而且 f16 KV 每字节比 f32 慢一倍 ⇒ f16 只买容量，不买速度。**

### 63.3 ⚠️ 一个我们从未意识到的空白
**80.4 tok/s 是在 ~5 token 的短 prompt 上测的。我们从来没测过自己的引擎在 32K/128K 下的 decode 速度。**
按 kvscan，**32K 时可能只有 13 tok/s**。⇒ **"解码 100 tok/s"这个目标到目前为止只在短上下文成立。**
⇒ **这既是风险也是最大的机会**：attention 只跑到 10.7 GB/s（243 可达线的 4.4%），**修好 `attn_pv` 的并行度可能同时改善阶段①和阶段③。**

### 63.4 ⚠️ 正版 dump 第三次被覆盖
`/home/yu/ornith-dumps/g0` 在 00:16 **被另一个 worker 覆盖成 1 行/tag**，导致 g2 从 9/11 退到 **1/11**（replay 由 pos=5 退到 pos=1）。
**不是回归**（`gpu-selftest` 不链 `model_gpu2.cu`，`step3.sh` 里可复现 9/11）。
**⇒ 这是 dump 问题第三次骗人。必须给它加保护**（chmod 只读 + manifest 校验 + 生成时独占锁）。

### 63.5 新增工具
`bin/kvqual`（top-1/top-5/前缀匹配 + 可选 ppl）、`g39-kvscan` bench（Makefile.g6 新目标，不进 `all`）、`docs/G39-KV-F16.md`。
`model_gpu2.cu` 只加 1 条 stderr `KV|f16|...`（字节级补丁、CRLF 保留、可回退）。

## 64. ✅ G40：llama.cpp 基线测完。**结论：不该 fork**

### 64.1 实测（2×P100，`-ngl 99 -ts 1/1 -sm layer`，3050 排除）
```
pp1024  533.62 ± 14.71 tok/s
pp8192  623.58 ±  1.37 tok/s
pp32768 556.20 tok/s
tg64    decode 52.96 tok/s
128K: f16 与 q8_0 都真开（8s，24.3/23.6 GiB），pos≈0 decode 51.20/49.84
```

### 64.2 🔴 512K 在 llama.cpp 上**开不了**，原因是模型训练上下文
```
W the slot context (524288) exceeds the training context of the model (262144) - capping
⇒ slot 硬截在 262144（256K）；q8_0 只省显存不抬上限；超 256K 需显式 YaRN（未开）
```
**⇒ 模型的训练上下文是 262144。我们的 512K 同样超出这个范围——我们只是不检查、不警告。**
**⇒ 目标③ 必须分两级：③-a 机械可达（✅ 已完成）；③-b 质量可用（需 YaRN + kvqual/needle，未做）。**
**已写入 `TARGETS-CONFIRMED.md`，并明确"禁止用能开 512K 去声称 512K 可用"。**

### 64.3 ⭐ 1500 tok/s 没有超出机器能力，超出的是 llama.cpp 的实现能力
```
623.58 tok/s × 6.0e9 FLOP/token = 3.74 TFLOPS（两卡）= 1.87 TFLOPS/卡
= G38 实测峰值 9.28 的 20%
= G38 batched GEMM 探针（5.19 TFLOPS/卡）的 36%
```
**⇒ fork 白拿的是 83.7 → 623（7.4×），不是 1500。1500 仍须我们自己的 batched GEMM + 非 GEMM ≤13%。**

### 64.4 fork 的三项对照 —— 结论：净亏
| | llama.cpp | 我们 |
|---|---|---|
| 预填充 | **623** ✅ | 83.7 |
| 解码 | 53.0 | **80.4** ✅ |
| 上下文 | **硬帽 256K** | **512K** ✅ |
**⇒ 它领先的那一项只有 623（离 1500 差 2.4 倍，且有效算力仅峰值 20%）；我们领先的两项恰是最难移植的。**
**⇒ 决策：不整体 fork。可取的是它的结构知识（已取：KV 只建在 full-attn 层）。1500 靠我们自己的 GEMM（已证 54.5% 峰值）。**

### 64.5 其他确认
- **arch 无碍**：`qwen35moe` 753 tensors / 35.51B / 20.21 GiB 真加载真出字；现成二进制已 `GGML_CUDA=ON, ARCH=60`
- **`-sm row` load 直接失败**，只有 `-sm layer` 可用 ⇒ 若移植就照抄 layer
- **llama.cpp 只给 full-attn 层建 KV**（`qwen35moe.cpp:28` 的 `(i+1)%full_attn_interval` + `llama-memory-hybrid.cpp` 的 `filter_attn = !is_recr`）⇒ 10 层 KV + 30 层 recurrent 定长状态，**与我们修完的结构同构**

### 64.6 Worker 自认的两处缺陷（值得记）
1. 判据 grep 写错（本 build 打 `listening on http` 而非 `server is listening`）⇒ 多档假超时，已修并复测
2. wrapper 的 EXIT trap 把生产拉起来过 ⇒ 造成 00:59:59 那次 512K/q8_0 **假 OOM**，已用干净重跑替换
**448k/384k/320k 三条 FAIL 是端口 8099 被孤儿 llama-server 占用，不是 OOM ⇒ 已作废。**
**⇒ 又一次印证：把"基础设施故障"误读成"容量不够"，是本项目最常犯的错。**

### 64.7 深度 decode 未测
G39 的 kvscan（合成扫描）与 G40 的位置-0 decode **不可同栏比较**。已要求分三栏报告。

## 65. ✅✅ G42：attention PV 切 ctx —— **32K decode 13.2 → 56.1 tok/s（4.2×）**

### 65.1 诊断（kvscan 实测，单卡 n_head=8 / n_head_kv=1 / hd=256）
| 段 | launch | block @32K | ctx 维并行 |
|---|---|---|---|
| scores | `grid(8, ceil(nt/8))` | 32,768 | **已切** |
| softmax | `grid(8)` | 8 | 一行一块 |
| **PV** | `grid(8)`，256 线程 | **8** | **无，串行走 0..pos** |
旧 layer：0.9997 ms@4K → 6.403@32K → 25.13@128K；拟合 GEMV 0.17 ms、扫描 2.03e-4 ms/token ⇒ **32K 时扫描占 5.46 ms = 层的 85%**。

### 65.2 改动：只切 PV（scores 未动）
`attn_pv_tile_kernel<NH>` + `attn_pv_reduce_kernel`：KV 切 n_chunks，block=(kv head, chunk) **把整个 GQA 组一起累加（8:1 下 V 只读一次而非 8 次）**，再小 reduce。
`ORNITH_ATTN_PV` 0/1/2，**默认 2**。

```
block 数 8 → 224（对照模式 1792）
f32@32K: layer 6.403 -> 1.028 ms，扫描段 5.46 -> 0.641 ms，带宽 10.5 -> 65.3 GB/s（判据>=60 ✓）
f32@128K: 带宽 10.7 -> 87.7 GB/s
f16@32K: 6.889 -> 1.030 ms
```

### 65.3 ⭐ 收益是"并行度 × 8 倍去重"叠加，不是单纯并行
**GQA 8:1 意味着 8 个 q head 共享 1 个 V head ⇒ 旧 kernel 把 V 读了 8 次。**
⇒ 带宽 6.2 倍 ≠ block 数 28 倍的一半，而是**并行度收益 + 8 倍重复读消除**叠加。
**⇒ 重要认知：8:1 不只是省显存的设计，它在计算侧是 8 倍浪费。这个 bug 在两个 kernel 里各藏一份。**

### 65.4 结果
| ctx | 之前 | 现在 |
|---|---:|---:|
| 短 ctx（~5 token） | 80.4 | **80.4** |
| **32K** | **13.2** | **56.1**（4.2x，判据>=50 ✓） |
| **128K** | **3.66** | **26.2**（7.2x） |

### 65.5 位等价：**构造性保证**（本单最好的设计决定）
**`nt <= 512` 走原 kernel 不变 ⇒ 短上下文的位等价是"构造保证"，不是"测出来碰巧一样"。** 我们 80.4 那个基线的风险降为零。
正面证据：`BARE 32 token EQUAL ×3`；外加 1024-token prompt（nt=1056，切分真生效）的 PV=0 vs PV=2 **token 序列 EQUAL**（Worker 自注：该 prompt 落不动点，属证据非随机证明 —— **这个自我限定是对的**）。
短 ctx 无退化：wall 11.6/11.4/11.4 ms，G39 基线 11.6/11.4/11.4。
**已知限制：>512 时 fp32 加法顺序确实改变（分块归约），不逐位相同。**

### 65.6 门禁
`SASS_GUARD PASS`（2766/5.402、3690/7.207 一字未动）；三处 make RC=0；g1 23/23、g2 9/11、g4 46/46。
⚠️ **`g3 = 6/7`，非 7/7**：`deltanet_gate = 1.10205637e-06` 超其 `<1e-6` 门（G39 记 5.983e-07）。
定位为**合跑导致输入不同，非回归**：`selftest.cu` 所有探针的合成输入取自同一条**进程级 xorshift 流**，`--section g1,g2,g3,g4` 与 `--section g3` 单跑喂给它的输入不同；**G42 之前的旧二进制在同样合跑下给出完全相同的 1.10205637e-06**。
**⇒ 仍欠一次 g3 单跑确认 7/7。未通过前不算通过。**

### 65.7 下一个最大单点
**`scores` 现在是新的墙，且是同一个病因**：它把 K 读 8 次（8 q head 共享 1 kv head）。grid 已切 ctx（32768 block），**所以问题不是并行度而是 8 倍重复读 ⇒ 同样去重可再 ~2x。**
`attn.cu` md5 `3bc7930e -> d2bf0d9a`。

## 66. ✅ G43：`scores` 的 K 8 倍重复读去重（-42%），32K → 61.6 / 128K → 32.4

### 66.1 证据：K 之前**完全没被复用**
旧 `attn_scores_kernel` 的 SASS **`LDS=0`（根本没有 shared memory）**，`grid(8, ceil(nt/8))` 每 block 一个 q head
⇒ **同一 K 行被 8 个 block 各读一遍**（每 token 每组 64 条 K 的 LDG）。
改法：`attn_scores_grp_kernel<NH>`，一个 block 拥有整个 GQA 组（仍一 warp 一 token），**K 行进寄存器一次、算 8 组 scores**；输出 `sc[head][token]` 不变，只共享输入。

### 66.2 ⭐ 这次是**构造性位等价**（比 G42 更干净）
**同样的加数顺序 + 同样的 shfl 树 ⇒ 不需要 G42 那种 `nt` 阈值。**
**最强证据：`SC=1` 强制新 kernel 下，88 条 SELFTEST metric 与 G42 基线 `diff=0`。**
（这比"32 token EQUAL"强得多 —— 88 条逐位相同，说明整条新路径数值确实没变。）

### 66.3 数字
```
fn_scores @32K  0.4017 -> 0.2320 ms (-42.3%)
层        @32K  1.0307 -> 0.8522 ms (ctx 项 -24.6%)
          @128K 3.0676 -> 2.3162 ms (ctx 项 -27.3%)
扫描带宽  @32K  65.1 -> 78.8 GB/s
          @128K 87.5 -> 115.9 GB/s
32K decode  56.1 -> 61.6 tok/s
128K decode 26.2 -> 32.4 tok/s
```

### 66.4 `g3` 开口项关闭
**单跑 7/7**（`deltanet_gate = 5.98304289e-07` PASS，等于 G39 值）；合跑仍 6/7 且 `1.10205637e-06` 与 G42 逐位相同 ⇒ **确为 harness 单一 xorshift 流所致，不是真问题**。
**⇒ 但这条揭示了一个真实缺陷：`selftest.cu` 所有探针共享同一条进程级随机流 ⇒ 合跑与单跑的输入不同，同一份代码能给出不同结果。以后门禁应单跑，或每 section 重置种子。**

### 66.5 目标①-b 进展
| ctx | 今晚开始 | G42 | G43 | 累计 |
|---|---:|---:|---:|---:|
| 32K | 13.2 | 56.1 | **61.6** | **4.7x** |
| 128K | 3.66 | 26.2 | **32.4** | **8.9x** |
| 短 ctx | 80.4 | 80.4 | 80.4 | 构造性不变 |

### 66.6 下一个明确单点（同一个病第三处）
**`fn_softmax` = 0.106 ms = ctx 项的 22%，`grid(8)` 一 head 一块串行扫整行 —— 与 G42 修 PV 前完全同形状。**
⇒ **同一个"只按 head 并行、串行扫 ctx"的 bug，今晚在 PV / scores / softmax 三处各藏一份。** 前两处已修（PV 4.2x、scores −42%）。

### 66.7 ⚠️ 口径教训（第五次）
`G6 RESULT` 的 `tok_s` 是 `n_gen/gpu_s`（**含首 token 与冷启动**），不是稳态。
我把 G43 的 `tok_s=46.16/68.39` 当成退化信号，实际**稳态 `wall` 是 11.6/11.4/11.4 ms，与基线完全一致**。
**本项目已第五次因口径读错而误判：clean/instrumented、host 时钟、`starv` 定义、4.218 离群值、现在 `gpu_s` vs `wall`。**
**⇒ 报性能必须同时给 `wall`（稳态）与 `tok_s`（整轮），并标明哪个是哪个。**

## 67. ⚠️ G45 事故：Worker 停完生产后失败退出，服务被晾在 down

### 67.1 发生了什么
G45（短上下文 80.4→100）在 03:01 跑了 `svc_stop.sh` 之后**失败退出，无 closing message**，`~/g45/` 里**只有 `svc_stop.log`，没有任何测量日志**。
⇒ **生产留在 `prod=000`、GPU 全空。** 是 Router 主动去查 `prod` 才发现并手动 `svc_restore.sh`（`READY after 60s`、`prod=200`、显存 7054/15402/15304）。

### 67.2 代码树是干净的（这点很关键）
```
attn.cu       f1feea7c  = G44 已知良好
matvec.cu     5c2bd792  未变（仍 11-27 17:07）⇒ 根本没走到 q6k_ind R 的修改
moe_fused.cu  0629ba63  未变
kvcache.cu    04151543  = G37 trim 态
deltanet.cu   e49ff088  未变
g21_rsel.cuh  965996a8  未变
```
**⇒ 没有半截补丁。** 损失只有 25 分钟 + 一次服务中断（已修）。

### 67.3 🔴 流程漏洞（已修）
**我的派单模板要求 Worker "测完 restore"，但没有要求"任何退出路径都 restore"。** Worker 挂了，trap 不一定兜住。
**新纪律（已写进 G45b 派单）：**
1. 凡开窗的派单必须写 **"无论成功、失败、超时、做不完，退出前都必须 `svc_restore.sh` 并核实 200"**
2. **没把握做完就别开窗** —— 先做不需要 GPU 的部分（读代码、写补丁、编译）
3. **Router 在每次 Worker 失败后，第一件事必须是查 `prod` 状态**（这次正是靠这条才没让服务一直挂着）

### 67.4 已重派 G45b
范围缩小（45 分钟）：先做不需要 GPU 的 `q6k_ind` R=1→4（G35 依据：0.643 → 0.382 指令/字节，-40%），再开窗量 MoE 专家块带宽。
**判据以 `wall`（稳态，11.4–11.6 ms）为准**，因为它才是与"100 tok/s"直接挂钩的口径；`tok_s`（含首 token+冷启）同时报但标明。

## 68. ⚠️ G45b：我"两条已知未吃收益"**全部作废**（一条早上线、一条数字过期）

### 68.1 ① `q6k_ind R=1→4` —— 早就上线了
```
down 实跑形状 = Q6_K NB=2, R=4, WPB=2（mfl_down_r 默认 4，G38 转正）
matvec.cu 早已实例化 R∈{1,2,4,8}；env ORNITH_MOE_R_DOWN/_R_GU/_X_WPB 早已暴露
⇒ G35 依据的"shipped = q6k_ind<1,2>"前提已过期。本单一行源码未改。
```

### 68.2 ② MoE 专家块**不是**带宽瓶颈 —— 我记的 65 GB/s 是旧数
```
gate+up   1.181/0.889 ms，180 MB/卡 -> 152 / 202 GB/s
down      0.960/0.898 ms，131 MB    -> 137 / 146 GB/s
共享专家  1.067 ms，      78 MB      ->  73 GB/s
对比 243 GB/s 线：路由专家 63-83%，共享专家 30%
```
**⇒ "MoE 专家只有 65 GB/s、有 2 倍空间"是过期的数。现在 137-202 GB/s，已不错。**

**真实瓶颈换成了：**
- **960 launch/token，均值 14.7 µs/launch**（960×14.7 = 14.1 ms，比 wall 11.5 ms 还大 ⇒ 完全靠重叠掩盖）
- **`x_down` max/min = 4.72**（尾部失衡）
- **`grid.y = ns = 8`，但每卡只有 4 个专家 ⇒ 一半 block 空转**
- 跨卡 `reduce` **2.1–2.4 ms**（无 P2P，纯延迟）

### 68.3 又一个仪表更正（第二次独立确认）
**`g6_step` 的 `head=9.6` 是"同步吞 backlog"的假象，不可用于归因。**
与之前查到的 `head_ms` 定义（host 时钟窗口，含免费的 D2H 等待）**完全吻合**。**这个数一直在骗人。**

### 68.4 基线（本单未改码，= 当前真实基线）
```
wall  11.6 / 11.4 / 11.5  -> 中位 11.5 ms（稳态）
tok_s 79.1 / 80.2 / 80.0  -> 中位 80.0（含首 token + 冷启）
g2 仍 9/11
```

### 68.5 🔴 我的教训（重要，写给未来的自己）
**我给 G45 的两条"已知未吃收益"，一条早已上线、一条数字过期。这是我的问题，不是 Worker 的。**
**我引用了几轮前 `STATE.md` 里的数字，而没有先核对当前实测。**
> **STATE 里的数会老，而我会一直引用它。**
**⇒ 新纪律：派优化单之前，先用一次干净测量确认"当前真实基线"，不引用历史数字。**

### 68.6 方向修正（G45b 的建议，我接受）
> **冲 100 tok/s 应打 `attn` 3.9 ms 与 `reduce` 2.1 ms，不是再折腾 MoE 实例化。**

**但更根本的是：目标① 需要的不是"再修一个 kernel"，而是一张新的、可信的全 token 归因表。**
（`head_ms` 已被证伪两次；MoE 带宽被我记错一代；launch 数 960×14.7 µs 与 wall 的关系没人解释过。）

## 69. 🔴🔴 G46：两个判决，其中**一个推翻了我自己的重要结论**

### 69.1 ② 我的"launch 墙"警报是错的（除法误用）
```
960 次空内核，两张完全空闲的 P100 = 1.79 ms（1.86 µs/次；host 提交 0.68 ms）
grid=1 与 grid=8、两卡四种组合，全部 1.79 ms
```
**⇒ `14.7 µs/launch` 是 `busy/launches` 的真实工作量，不是 launch 成本。**
**砍 launch 的天花板只有 1.8 ms（墙的 15%，且已部分重叠）。`grid.y` 半空转也不触发。**
**⇒ 我把"busy ÷ launch 数"当成了"每次发射的成本" —— 那是除法的误用。**

### 69.2 ⭐ 更重要的：我之前"仪表占 60%、dev 全是上界"的结论**是错的**
```
四组各自 overhead 3.27–3.61 ms，与标记数无关：
  45 标记 → 3.575 | 65 → 3.592 | 50 → 3.609 | 4 → 3.271（G45b 的 800 标记才 4.30）
  边际成本只有 ~1 µs/标记
```
**这 3.3–3.6 ms 全部落进 `unmeasured`（idle 从 12% 涨到 57–87%），不进 `dev`。**
**⇒ `dev` 表可用，`instrumented wall` 不可用。**
独立验证：**dev 与 G45b 全量仪表值逐段吻合 1–3%**（attn 3.991 vs 3.908、reduce 2.152 vs 2.105、lm_head 0.848 vs 0.845）。

**⇒ 我此前说"仪表占 7.1 ms(60%) ⇒ 所有 dev 都是上界 ⇒ 过去十轮段表全废" —— 那个结论本身错了。**
观测开销只污染 wall 与 idle，**不污染段内 dev**。
**这是今晚第二次推翻自己的结论**（第一次是"MoE 65 GB/s"）。

### 69.3 可信的四组归因（闭合 <0.05%，`check=OK`）
| 组 | card0 / card1 ms/token | 占 wall |
|---|---|---|
| **moe 全部** | **6.07 / 5.80** | **~41%** |
| attn（含 delta-net） | 3.991 / 3.824 | 27% |
| reduce+resid+norm | 2.980 / 3.248 | 22% |
| lm_head+emb+sample+fn | 2.413 / 1.037 | 13% |
四组之和 = wall 的 134%/121%（多出的是隔离计时下的重叠），**无未归因残留**。
MoE 内最大两块是 **`moe_route_topk` 1.24/1.13** 与 **`moe_shexp` 0.81/0.78**（每层小内核、延迟型）；专家 GEMV 合计 x_gate 1.02 + x_down 0.90。

### 69.4 尺子的真实性质（重要）
**ruler 成本是常量，与事件数无关**（1 µs/标记 + ~3.3 ms 固定），且**只落在 unmeasured**。
⇒ 以后**分组采样是安全的**，但**必须报 `unmeasured` 而不是把它当 idle 读**。
⇒ "overhead < 0.6 ms" 这个判据这把尺子做不到，**已如实标注**（不能达成就不假装达成）。
唯一不可用数据：`ta_moe` card0 的 `x_gate`（跨步采样把一个停顿样本放大 8 倍），已用 median 1.00 替换。

### 69.5 新线索：`emb_gather` 1.39 ms = 墙的 12%
```
card0 每 token 1.39 ms（三次 run：1.390 / 1.386 / 1.395）
host span == dev span，pinned=0|src=pageable
并让 card1 整条时间线晚 1.39 ms 才起（pre1=1.39）
```
**⚠️ 但这个我试过两次且都失败**：G28 改 async → **双卡死锁**（那道阻塞拷贝是承重的跨卡屏障）；G29 改 pinned → **零收益**（主体是屏障排空）。
**且 G45b 测到 0.247，这次 1.39 —— 6 倍差异未解释。是线索不是结论。**

### 69.6 状态
`BARE 5 次全 EQUAL`；稳态 **`wall` 11.4 ms**；`tok_s` 67.2（整轮）；`g1 23/23`、`g2 9/11`（值未变）、`g4 46/46`；`SASS_GUARD PASS`；`VERIFY 204 PASS`；生产 200；**全程零改码**。
**目标① 还差 11.4 → 10.0 ms（砍 1.4 ms）。现在有一张可信的图了。**

## 70. G47：topk 并行化 —— **位等价做到极致，但只换 2.6%（噪声边界内）**

### 70.1 做法与位等价（今晚最扎实的一次证据）
`route_topk_kernel_par`：**1 block / 9 warp = 288 线程**。warp0-7 各管 32 专家、各做 15 级 bitonic 排序出局部 top-8；warp0 做 8 路归约；**warp8 lane0 同时算 `stot`**（原尾部最长依赖链，现与选择重叠）。
tie-break 照抄旧式 `p > bv || (p == bv && 小 id 胜)`（严格 `>`）；决定 fp32 舍入的 `s`（→sinv）仍由**单个 warp0 按原顺序**算出 ⇒ sinv 逐位相同。

**证据（比 token EQUAL 强得多）：**
```
idx/wsel 新旧对比：2880 行（40 层 × 2 卡 × 36 token）、309,308 B — cmp 逐字节 EQUAL（md5 a9af81fd）
另 12 例构造用例：全等 logits→0..7、跨 k 平局、跨 chunk 平局、1ulp 平局、巨大常量全等
                 ref/fast/par 三方 memcmp 全 PASS
BARE 32 EQUAL ×6
```

### 70.2 但数字没达标
```
moe_route_topk dev: 0.028 → 0.019 ms/call ⇒ 1.24 → ~0.76 ms/token  （判据 ≤0.4）
稳态 wall:          11.1 / 11.1 ms（只 2 次，第 3 次被预算跳过）      （判据 ≤10.6）
G46 基线 11.4 → 降 0.3 ms = 2.6%  ⇒ 压在噪声边界 ±2.8% 上，且非 3 次中位数
⇒ 不能声称这是真收益，需补第 3 次
```

### 70.3 ⭐ 真正有价值的是诊断
> **选择数学已从 ~14 µs 降到 ~5 µs，剩下的是每次调用 ~14–19 µs 的"启动/依赖地板"（40 层 ≈ 0.6–0.76 ms）。要到 0.4 ms 必须消掉这次 launch（折进 route_mv 收尾或 moe 派发核）。单纯并行化到头了。**

**那 14–19 µs 不是发射成本**（G46 实测空内核 1.86 µs），**是依赖延迟**：topk 必须等 route_mv 出结果。
**⇒ 真正的成本是串行依赖链 `route_mv → topk → dispatch → 专家 GEMV`，每一环有延迟地板。**
**这与 G26 修好的那类问题同源**（gate+up+act、down+wacc 融合 = 消掉一环）。**现在该把 topk 消进 route_mv 的收尾。**

### 70.4 🔴 我的又一次"数据在手但没连起来"
**G46 已测出空内核发射只要 1.86 µs，而 G47 的地板是 14–19 µs —— 这个 10 倍差在派单时就应该提示我"瓶颈是依赖延迟，不是选择数学"。**
我却在派单里只写了"并行化 top-k"，没预判地板。**同类的"数据在手但没连起来"今晚已第三次**（MoE 65 GB/s 过期、仪表 60% 误判、这次地板）。

### 70.5 状态
`BARE ×6 EQUAL`、`g1 23/23`、`g2 9/11`、`g4 46/46`、`SASS_GUARD PASS`、`dump 0555 未写 VERIFY 204/204`、生产 200。
默认走 `par`；`ORNITH_TOPK_PAR=0` 回 G14 一 warp，`ORNITH_TOPK_FAST=0` 回原始核。
**已派 G48：把 topk 折进 `route_mv` 收尾（消掉一环）。**

## 71. 🔴 G48：融合可行且位等价，但**它推翻了 G47 和它自己的前提**

### 71.1 数字
| | 每调用 | 每 token(×40) |
|---|---|---|
| 旧 `route_mv` | 12 µs | 0.49 ms |
| 旧 `route_topk` | 25 µs | 1.00 ms |
| **=2 融合**（原子 ticket，最后到达的 block 做 topk，无等待无死锁） | **29 µs** | **1.16 ms** |
| **=1 单 block** | **207 µs（慢 17×）** | **8.3 ms** |

**稳态 wall 11.2 / 11.2 / 11.2（中位 11.20 ms）** —— 判据 ≤10.6 **FAIL**；`route_mv+topk` 1.16 —— 判据 ≤0.5 **FAIL**。
`ORNITH_ROUTE_FUSE=0` 默认（原两步一字节不变、可逆）。

### 71.2 位等价（第三次做到极致）
`ROUTEDUMP` 2880 行 / 309,308 B / md5 `a9af81fd…` 与 G47 金标 **cmp 一致**；新增 `bin/g48-topk-selftest` 直调 `moe.o`，**12 例构造用例 12/12 PASS**（全等→0..7、跨 k/跨 chunk 平局、1ulp）。

### 71.3 🔴🔴 决定性发现：G47 的"14–19 µs 地板"是**仪表假象**
> **TA 口径下 fuse=2 比 fuse=0 快 0.51 ms，而 BARE 稳态无差 ⇒ 那 14–19 µs 大半是 `--time-account` 夹 event 把 stream 串行化造成的；稳态下第二次 launch 已被 host 前跑盖住。**

**⇒ 我据此派了 G47（并行化）和 G48（融合）两单，而那个"地板"在稳态下不存在。**
**⇒ 今晚最严重的一次误判：不是引用过期数字，而是被一个我自己反复确认过的仪表效应误导了两次。**
**我在 STATE 里明明写着"`--time-account` 会改变被测物"，却没把这句话用到这个推理上。**

### 71.4 连带给 G46 的图加注记
**TA 会把 stream 串行化 ⇒ 延迟型小内核的 `dev` 被放大。**
`moe_route_topk` 的 1.24 ms 很可能高估。**四组图的方向可用（谁大谁小），但延迟型小内核的绝对值偏高。**

### 71.5 新方法（下一轮必须用）
**不再用 `--time-account` 做归因。改"clean wall 相减法"：改一处/关一处，量干净 wall 的变化量。** 这是唯一不受该假象影响的方法。
（代价：每次只能测一处，慢；但可信。）

### 71.6 ⚠️ 工程坑：长窗口在本机不可靠
窗口中途有 **`PPID=1`、argv 同 `ExecStart` 的 strata 自行拉起**，抢走 GPU，杀掉 BARE（rc=137），同窗口 A/B 因此没拿到。
**⇒ 纪律：开窗前确认生产真停；`svc_restore` 之后不要再跑测试；每个窗口只做一件事。**

### 71.7 生产 / 状态
`prod=200`，无残留 `ornith-gpu2`。`g1 23/23`、`g2 9/11`、`g4 46/46`、`VERIFY 204/204`（0555 未写）、`SASS_GUARD PASS`。
**稳态 wall 11.2 ms，目标 10.0，差 1.2 ms。三个目标仍全部 active。**

## 72. ✅✅ G49：预填充 GEMM 落地 —— **瓶颈已转移，不再是 GEMM**

### 72.1 关键闸门答案：**零成本兼容**
> `g6_pack_at()` 是逐行整行拷贝，slab 即「nrows 行 × 每行 ncols/256 个连续 block」，**与 GGUF tensor 字节布局逐字节相同**。
**⇒ 新 GEMM 原地吃现有 arena（`W = slab + expert*slab, wrow_blocks = K/256`）：零 repack、零额外显存、零 pack 时间。**
唯一额外成本：激活侧 gather（每 expert 128 行 ≈ 1 MB scratch）。
**⇒ "要不要重 pack 导致 1500 不划算"这个风险清零。**

### 72.2 真实权重正确性 —— 而且抓到了探针的两个 bug
```
Q4_K（blk.20.ffn_gate_exps exp0, 512x2048）：rel_l2 = 8.1e-07
Q6_K（blk.0.ffn_down_exps  exp0, 2048x512）：rel_l2 = 2.7e-07      都 < 1e-5 ✅
```
**G38 探针有两处 dequant bug**（nibble 交错输出、6-bit min 用 `q[j-2]`），与 `engine/src/dequant.c`（= llama.cpp）不符
⇒ **G38 的 7.5e-07 只是自洽性，不是正确性。** 已按引擎语义修正并重验。
**⇒ 如果我允许它用随机值糊过去，现在就会有一个带两个 dequant bug 的内核进引擎。要求"用真实权重验"是对的。**

### 72.3 数字（含必须说清的折扣）
```
单卡 TFLOPS M=4096：Q4_K 3.783 / Q6_K 4.027      门槛 4.5 → 未达
折扣：卡片当前实测 FFMA 峰值只有 8.22（不是 9.28，等效 ~1150 MHz）
⇒ 实际是可达峰值的 46% / 49%（G38 是 55.9%/61.3%）
M=128 那行只发了一个 expert 的 8 个 CTA，非 tile 问题
```

### 72.4 ⭐ 两个改变结论的修正
1. **真实活跃参数只有 1.03e9（≈2.2 GFLOP/token），G38 用的 3.0e9 高估 3 倍**
   ⇒ "1500 需要 48% 峰值"这个门槛本身就是错的。
2. **单层 prefill（batch=4096, EP2, 每卡 103 GFLOP）实测 26.7 ms/层**（gate+up 18.2 + down 8.5）
   ⇒ 40 层 ≈ 1.07 s ⇒ **纯 GEMM ~3830 tok/s**
   **⇒ 1500 tok/s 只需要 GEMM 吞吐的 22%。GEMM 有 4.5 倍余量。**

### 72.5 ⇒ 预填充的瓶颈已转移
| 块 | 状态 |
|---|---|
| 1. GEMM | ✅ **完成，余量 4.5 倍** |
| **2. 批量 MoE** | ⏳ **现在是主要风险**（专家分组/sort、变长批） |
| 3. 批量注意力 | ⏳ 次之 |
| 4. delta-net | ⏳ |
| 5. 集成 | ⏳ |

### 72.6 缺项（必须补）
G49 **未跑 BARE / g1 / g2 / g4**，理由是"只加新文件、decode 路径零影响"。
**理由站得住，但要补一次记录** —— 昨晚已证明"只是加文件"也可能通过链接/符号污染到别处。

### 72.7 产物
`engine/cuda/gemm_q4k.cuh` + `gemm_q4k.cu` + `g49_gemm_selftest.cu`；接口 `orn_gemm_q4k/q6k(W,X,Y,M,N,K,stream)` 与 `_ex`（带行 stride）。fp32 累加、sm_60、`__launch_bounds__(256,2)`、128 reg、2 block/SM。

## 73. ⚙️ 派单纪律升级（用户指令 2026-11-28）：**并行测试 + 提前编译**

### 73.1 用户要求
> "以后你发布任务的时候，看看有没有什么可以并行测试的。比如在测试的途中，顺便编译下一步预计可以做的东西，这样能提高很多效率。"

### 73.2 可并行的维度（本机实测约束）
| 资源 | 能否并行 | 说明 |
|---|---|---|
| **GPU（两张 P100）** | ❌ **必须串行** | 两个 Worker 同时跑会互相污染计时（G41/G48 都撞过） |
| **CPU / 编译 / 读源码** | ✅ 完全可并行 | 不碰 GPU 的活都该在 GPU 测试时做 |
| **静态分析**（`SASS`/`nvdisasm`/`cuobjdump`） | ✅ 可并行 | 纯读 cubin |
| **CPU oracle 测量** | ✅ 可并行 | 如 MTP τ、ppl、dump 重建 |

**⇒ 标准做法：每派一个 GPU 单，同时派一个 CPU 单去做"下一步的准备工作"（读参考实现 + 写内核 + 编译）。编译要提前，不要等测试结果出来才开始写。**

### 73.3 🔴 但真正的浪费不在并行度，在**装载时间**
```
我们的 ornith-gpu2：每次进程启动要 ~247 s 装载权重
llama.cpp 加载同一个 GGUF：4 秒（page cache 已热）
⇒ 我们的 loader 慢 60 倍，每次测试白等 4 分钟
```
**⇒ 这不是"并行能补回来"的浪费，是每次迭代的固定税。修它比并行更值钱。**
（G40 已记录："装载远比我们以为的便宜 —— CPU 侧整模型加载+跑完只用了 4 秒"。当时我看到了但没跟进去。）

### 73.4 派单模板新增三条
1. **每次派单先问：有没有可以同时进行的 CPU 活？** 有就一起派。
2. **要求 Worker 在自己 GPU 测试的间隙，把下一块的代码写好并编译**（不要空等）。
3. **禁止两个 GPU 单同时开** —— 会污染计时，宁可串行。

## 74. ✅ G55：prefill 通路建成、逐字节等价 —— 但数字几乎没提升（真凶终于定位）

### 74.1 端到端 prefill（`orn_gpu2_prefill` 一次调用跑完 40 层，各 3 次中位数）
| n | tok/s | ms/位置 |
|---|---:|---:|
| 512 | **95.749** | 10.444 |
| 2048 | **87.028** | 11.490 |
| 4096 | **84.851** | 11.785 |
对照：同一 512 prompt 逐 token decode = **86.5**。⇒ **+11% @512，+0% @4096。**

### 74.2 正确性：**逐字节等价（未抽样）**
`KV_MEMCMP|status=EQUAL`，**86,835,200 字节全量** = 双卡 ×（10 层全注意力 K+V 全 512 行 + 30 层 delta-net 的 16×128×128 递推态与 conv 环）。
A/B md5 同为 `2f527fe798a92119eadc70dd6b0fd123`，两种 rendezvous 模式下同一 md5。`GEN32 EQUAL`，`first_diff=-1`。**本单未改任何加法顺序，rel_l2=0（不是 <1e-5）。**

### 74.3 🔴🔴 第三个"host 等待当成设备占用"的假象
```
关掉 per-token rendezvous：
  align_ms  4441.5 → 0.0        （消失了）
  wall      10.441 → 10.445     （纹丝不动）
⇒ align_ms 不是串行开销，是 host 在等设备干活；那 8.7 ms 是层内设备时间
```
| 假象 | 表现 | 真相 |
|---|---|---|
| `head_ms` | 占 85% | host 时钟窗口，含免费的 D2H 等待 |
| `starv` | "GPU 空闲" | 段 host 时间 − 段 event span |
| **`align_ms`** | **占 85%** | **host 在等设备** |
**⇒ 三个都是同一个错误。我在 STATE 里写过两次，十分钟后又踩了第三次（还专门在派单里写了"head_ms 不可归因"却没认出 align_ms 是同一东西）。**
**⇒ 新硬规则：分段时间之和 ≈ wall **不等于** 它们都是真实串行成本。凡 host 侧计时得到的段，先问"这段时间设备在不在干活"。R56（把 align 改成每层一次）因此作废、已中断 —— 前提是假的。**

### 74.4 真实分解（clean，ms/位置，n=512）
```
设备侧（host 计时看不见）  8.757  (83.8%)
MoE 发行                   0.807  (7.7%)
dense 发行                 0.732  (7.0%)
80 次跨卡 reduce 发行      0.132  (1.3%)
lm_head                    0.021  (0.2%，只在最后一位)
```
设备内排序（TA=1，只看序不看绝对值）：**`moe_x_gate` 238 µs/层（最大）> attn 117 µs/层 > reduce 29 µs×80 > route_topk 1.09 > moe_x_down 1.03 > shexp 2.01**
`lm_head` 0.891 ms/位置（= 417 MB Q6_K ÷ 243 GB/s 的量级；4096 位置 ≈ 3.6 s/48.3 s）。

### 74.5 ⚠️ G55 用实测推翻了我的计划（做得对）
**没接 `moe_batch`/`gemm_q4k_rows`**，理由：`moe_x_gate` 只占设备 ~30% ⇒ **批量 MoE 上限只有 1.2–1.4×**；**真正大头是 per-token 的 attn/delta-net，要解冻 `attn.cu` 才有 10×。**
**⇒ 它没有为交差硬塞一个不生效的批量。这是正确行为。**

### 74.6 预填充 → 1500 的真实路径（按实测重排）
| 台阶 | 收益 | 需要 |
|---|---|---|
| 批量 MoE + GEMM | 1.2–1.4× | 已造好（G49/G50），接上即可 |
| **批量注意力（因果、变长、GQA）** | **最大单项** | **解冻 `attn.cu`** |
| **批量 delta-net（30 层）** | 次大 | 解冻 `deltanet.cu` |
| lm_head 只算最后一位 | 已做 | — |
参照实现：llama.cpp 的 `fattn`（本机 `/home/yu/llama.cpp-gp100-master/` 可读）。

### 74.7 ⚠️ 我的判断错误清单（今天一天）
| 猜测 | 实测真相 |
|---|---|
| "MoE 带宽只有 65 GB/s" | 137–202 GB/s，不是 |
| "launch 成本 14.7 µs/次" | 空内核 960 次 1.79 ms，不是 |
| "14–19 µs 依赖地板" | TA 串行化 stream 的假象 |
| "lm_head 白算 N 遍是主因" | 0.2%，不是 |
| "跨卡 per-token 屏障占 85%" | host 等待，不是 |
| "API 卫生能省 1.2 ms"（G53 投影） | 实测 0.2 ms |
**共同点：拿一个读数直接推因果，没有先做那个能分清"设备在干活"还是"host 在等"的最小实验。**
**⇒ 以后拿到任何分段成本，第一件事是问："关掉/改掉它，wall 会不会动？"**

### 74.8 G54 的实质结果（如实记）
API 卫生三处：`base 11.1 → p1 setDevice 缓存 Δ0.0 → p2 删 fence Δ−0.1 → p3 logits 10.9`。
**G53 估 0.5–0.95 ms，实测 0.2 ms（第四次投影落空）。**
p1 的 Δ0.0 有据：`HOST_TAIL` 早报过 `setdev0/1 = 0.0 µs`。
**G54 还抓到 G53 一处实质错误**：993 KB 那次 **不是恒等拷贝**（src 是 pinned pad、dst 是 CLI 的 malloc 缓冲），直接删会让 argmax 读未初始化内存 —— 已改成 pinned + 两半直落 + pageable 回退。
⚠️ **环境漂移**：同一窗口 `tok_s` 从 68.1 漂到 59.5 ⇒ −0.2 ms 可能含漂移，未定论。

### 74.9 G52 装载修复（已完成并应用）
`242.3 s → 11.4 s`（21×）；**memcmp 31,620 窗口 / 18.92 GiB / 0 差异**；已应用到共享树（md5 `592323bd`），备份 `.pre-G52`，回退一条命令。
**同窗口 3-vs-3 A/B 未做**（理由：三条独立证据已证明 decode 未变 —— arena memcmp 0 差异 + SASS_GUARD 未动 + wall 11.1×3 vs 基线 11.2）。**明示为"未测，有理由"，不是"测过了"。**

## 75. ⭐ G57 单变量探针：**prefill 是 100% 权重带宽受限，attn core 只有 17.2%**

### 75.1 做法（正确的做法：先归因再投入）
在 `attn.cu` 加两个 **env-gated、默认关闭** 的探针：`ORNITH_G57_SKIP_ATTNCORE`（只摘 scores+softmax+PV 三个发射）、`ORNITH_G57_SKIP_ATTNLAYER`（整层跳过）。
**单变量证明**：两模式下 `reduce/launch/wire` 计数器完全相同（327680 / 3932160 / 10485760.0）⇒ 只有那 3 个发射消失。

### 75.2 结果（n=4096，各 2 次，极可复现）
| 模式 | wall_ms | tok/s |
|---|---|---|
| base | 48371.8 / 48381.5 | **84.67** |
| 摘掉 attn core | 40076.3 / 40077.0 | **102.20** |
**Δ = 8299 ms = wall 的 17.15%**（n=512 只有 6.1%）。
**要到 150 tok/s 需要砍 43.6%，而 core 总共只有 17.2% ⇒ 即使内核做到零成本也只到 102 tok/s。**
**⇒ 按止损线停手，没写批量注意力内核。这是正确判断。**

### 75.3 🔴 G55 的归因错在哪（两个 Worker 在同一把错尺子上给了相反结论）
那个「`attn` 117 µs/层」是在 **`pos=1`（nt=2）** 测的。**nt=2 时 attention core 只有 2 个 key ≈ 零，117 µs 全是 QKV+Wo 的权重流。**
**段名 `attn` 把「注意力层」和「注意力核心」混为一谈了。**
⇒ G55 据此建议"跳过批量 MoE/GEMM，去做批量注意力"；G57 用 n=4096 实测证明**恰好相反**。
**⇒ 教训：分段名不等于因果。任何"XX 占多少"的结论，必须写清在什么 n / pos 下测的。**

### 75.4 ⭐ 真正的大头（这是 prefill 瓶颈的最终答案）
```
剩下 40077 ms / 4096 = 9.78 ms/token
全部是 40 层【每 token 重读一遍投影权重 ≈ 2.4 GB @ 243 GB/s】
⇒ prefill 是 100% 权重带宽受限
⇒ 唯一解 = M 行 GEMM 批量化（同一份权重读一次，服务全部 N 个 token）
```
**而 `moe_batch`（rel_l2=0.000）和 `gemm_q4k`（rel_l2 8.1e-07，布局零成本）早已造好、验证过，只是没接进去。**

### 75.5 🔴 基础设施漏洞（严重）
**共享树 `/home/yu/orith-bench` 里【没有】prefill！**
`--prefill` 是 unknown option；`orn_gpu2_prefill` 在 `model_gpu2.cu`（md5 `592323bd`）里出现 **0 次**。
**G55 的 prefill 只在 `/home/yu/g55tree`（`model_gpu2.cu` md5 `feba7fd1`）。**
**⇒ 从 orith-bench 起手的工单会丢掉整条已验证的 prefill 路径。** G58 的第 0 步就是把它合并回共享树。
**⇒ 新纪律：Worker 的产出必须落回共享树，或至少在 STATE 里登记"某个能力只存在于某个私有树"。**

### 75.6 ⚠️ 首跑 4× 冷启动假象
**n=512 首跑 23129.6 ms vs 同配置次跑 5462 ms（4.2×）。**
**⇒ 性能点必须丢弃首跑，至少跑 3 次取后 2 次/中位数。**（这可能是页缓存 + GPU 时钟爬坡）

### 75.7 G57 的诚实边界
改了零算术、探针默认关闭，但它明确说：**rel_l2 / KV_MEMCMP / GEN32 / SASS_GUARD / g1-g4 未执行 —— "我改了零算术，它们不可能动，但我没跑就不说通过"。** 这个态度正确。
已验：decode 零影响（BARE ×3 token 流完全一致）、稳态 wall 11.0–11.2 ms。

### 75.8 已派 G58
**第 0 步：把 G55 的 prefill 合并回共享树**（以 g55tree 为基线，验证 KV_MEMCMP/GEN32 仍 EQUAL，然后按 G52 的流程落回共享树）。
**第 1 步：把 `gemm_q4k_rows` + `moe_batch` 接进 40 层的投影 GEMM（BM≥128 组装）**，delta-net 递推保持串行只批量其 matmul。
目标 n=4096 ≥ 400 tok/s 第一档；**涨幅 <20% 就停，不硬调。**

## 76. G58：共享树 prefill 已修复；两条改变计划的实测证据；判据冲突已裁决

### 76.1 ✅ 阻塞问题已解决（本单最实质产出）
**共享树原本完全没有 prefill**（`orn_gpu2_prefill` 出现 0 次）。已装 **3 个**文件（不是 1 个：
`--prefill` 在 `main_gpu2.cu`，声明在 `model_gpu2.cuh`；只装 `model_gpu2.cu` 会编译通过但没 `--prefill`）：
| 文件 | 之前 | 现在 |
|---|---|---|
| `model_gpu2.cu` | `592323bd` | `feba7fd1` |
| `model_gpu2.cuh` | `cf2abccf` | `8c09cc26` |
| `main_gpu2.cu` | `98c81e58` | `ce682159` |
流程：md5 双向硬断言 → 备份 `*.pre-G55` → 安装 → 重建 → dry-run PASS → **共享树内实跑 `--prefill` + `cmp` 比对**。
**共享树内复核**：`KV_MEMCMP EQUAL` 86,835,200 B md5 `2f527fe7`、`GEN32 EQUAL first_diff=-1`。

### 76.2 🔴 两条改变计划的实测证据（都在 n=4096 口径，不是 pos=1）
**① 我工单里"每 token 2.4 GB 权重、243 GB/s"是错的**
```
每 token 每卡实读 ≈ 0.5 GB（nslab≈4×2.0 MB×40 层 + 稠密）
11.786 ms/token ⇒ 等效 ≈44 GB/s（不是 243）
反向验算：0.5 GB × 4096 / 44 GB/s = 46 s ≈ 实测 48.3 s ✓
⇒ 真瓶颈 = 960 launches/token × 12.3 µs 的小 GEMV，每次只跑 42 GB/s（太小，撑不满带宽）
```
**② 但 400 tok/s 物理上可达（5× 余量）**
```
g49 真 Q4_K/Q6_K 核 M=4096 实测 3.797 / 4.029 TFLOPS
⇒ n=4096 计算 ≈ 7.4 TFLOP/卡 ≈ 1.9 s，对 400 tok/s 的 10.2 s 预算有 5× 余量
⇒ 卡的是工程，不是物理
```
**⇒ 批量 GEMM 一次解决两个问题：每次读 0.5 MB → 读一次服务 4096 行（42 → 200+ GB/s）；960 次发射 → 40 次。**

### 76.3 ⚖️ 判据冲突已裁决（G58 提出，我定）
**判据1（KV 逐字节 EQUAL）与判据3（rel_l2<1e-5）对真 M 行 GEMM【互斥】**（fp32 加法重排必然改 K/V 末位）。
**裁决：**
- **未批量路径（纯重构）**：仍要求 **KV 逐字节 EQUAL**（合理，因为没改变加法顺序）
- **批量路径**：改用 **`GEN32 EQUAL`（`first_diff=-1`）+ KV 的 `rel_l2 < 1e-5`**
**理由：用户能感知的是 token，不是 KV 字节。KV 字节相等只在保持同一加法顺序时才有意义 —— 那正是批量化要打破的。**
**⇒ 这条写死，后续工单不许再拿"KV 不是逐字节相同"当失败。**

### 76.4 G58 的诚实边界（值得记）
**没接批量 GEMM 就没说接了**：`model_gpu2.cu` 对 `gemm_q4k`/`moe_batch` 的引用数 = 0。
原因：投影 GEMV **不是被调用的，是焊死在两个整块 TU 里的**（`attn.cu` 一个函数做完 rmsnorm→QKV→rope→KV→attn→Wo，`deltanet.cu` 同理），没有可替换的调用点。
**估 2–4 h；"用 60 分钟硬上只会留下一棵半改的树，比不动更糟"。**
**⇒ 这个判断正确。我让它在本单只吃下"共享树修复"这一块，是对的。**

### 76.5 已派 G59（Stage A：只拆分，不改行为）
拆 `attn.cu` 为 `attn_proj_qkv` / `attn_core` / `attn_proj_wo`，`ORNITH_ATTN_SPLIT=0` 默认走原整块路径。
**判据：`=0` vs `=1` 的 KV 逐字节相同 + GEN32 EQUAL + prefill tok/s 在噪声内**（本单是纯重构，所以逐字节相同是合理要求）。
`deltanet.cu` 同理（`dn_proj_qkv` / `dn_core` / `dn_proj_out`）。
**Stage B/C 后续：层体从 token-major 翻成 layer-major，再接批量 GEMM。**

### 76.6 当前 prefill 实测（未批量）
`n=512 95.71 / 2048 86.94 / 4096 84.83 tok/s`（弃首跑，3 次中位数）
decode：BARE ×3 EQUAL、wall 11.1 ms、SASS_GUARD PASS、g1 23/23、g2 9/11、g3 单跑 7/7、g4 46/46。

## 77. G68：两个"红灯"都是我自己的口径错；但换来 8.6 倍测试速度

### 77.1 "KV md5 变了" 是假警报 —— 变的是 prompt
**同一个未改动的 G65 二进制、同 n=512、同 86,835,200 B，只换 ids 文件：**
| ids 文件 | md5 |
|---|---|
| `g58/ids512.txt`（1000,1037,1074… +37 阶梯） | **`2f527fe7…`** ✅ |
| `g67/ids_512.txt`（760,6511,314,9338,369 重复） | `60f51fda…` |
**512 个不同 token ⇒ 字节不同、size 相同。** GEN32/BARE 用的是独立固定 5-token prompt，所以仍 EQUAL。
逐文件二分：共享树各源与 g64tree/g59tree **逐字节相同，只有 `rope.cu` 不同**；**G64 自己的 build 也测到 `2f527fe7`** ⇒ G64/G65 数值上都无罪。
`YARN=0` 是真短路：`orn_rope_yarn_init()` 在 `g64_attnf`/`g64_mscale` 任何赋值**之前**就 return，`mscale` 保持 static `1.0f`，预 G64 的 `inv_freq` 循环逐字运行。
**⇒ 无算术回归。**
🔴 **必须做的程序性修复：KV 基线必须绑定到它的 ids 文件**（写进 dump manifest），否则这个假红灯还会复发。

### 77.2 ⭐ 145 s 是 **CPU 参考腿**，不是退出代价
```
最后一条 GPU 输出在 t=18.3 s；随后静默；kill 于 156.6 s
`cpu ... in 149.79 s` 这行从未打印出来（f_1.log 里有 cpu_s=149.79）
活体 /proc 长得像"teardown"：RssFile 20.6 GB、VmSwap 0、19 线程、futex_wait_queue
★ 但 utime=594.1 s vs stime=9.4 s ⇒ 内核 exit_mmap 走 PTE 不可能产出 594 s 用户态时间
⇒ 19 个 host worker 在跑 CPU fp32 oracle
```
**修法：迭代跑加 `--gpu-only`（跳过 `cpu_run`，`main_gpu2.cu:484`）。**
**实测连续 5 次新进程：17.59 / 17.49 / 17.53 / 17.51 / 17.50 s，全 rc=0 ⇒ 8.6×。**
**⇒ 这才是 167 s → 17.5 s 的真正来源。之前所有"跑不动 3 次中位数"都是这个原因。**
**⇒ 也是 G67 两个修法（`_exit()`、`madvise`）都"无效"的原因：它们不在付费路径上。第七次 host/口径假象。**

### 77.3 ⚠️ 僵尸 context 陷阱（计时前必做）
**僵尸 `ornith-gpu2` context 占 ~10.5 GB，而 `nvidia-smi` 只报 258 MiB** ⇒ `cudaMalloc(9793 MiB)` 因 `free=5709.5 MiB` 假失败。
**⇒ 计时前必须 `pkill -9 -x ornith-gpu2` 并确认 `nvidia-smi` = 4 MiB。**

### 77.4 今日"host/口径假象"清单（已七次）
`head_ms` · `starv` · `align_ms` · `prefill_align` · `emb_gather` · `moe_ms` · **(145 s 其实是 CPU 腿)**
**⇒ 任何收益/异常，先问三句：**
1. **关掉/改掉它，wall 会不会动？**
2. **这个数是 host 还是 device？**
3. **两次比较的输入 / prompt / 二进制是不是同一个？**

## 78. G69：结构性阻塞已定位 —— 批量 MoE 必须先有 layer-major prefill

### 78.1 现状核实（逐行）
```
orn_gpu2_prefill (model_gpu2.cu:5708) = for i: g6_eval_token_int(ids[i])   ← 逐 token 串行
g6_moe (4563) 输入 dc->pn 只有 1 行，按 e&1 逐 expert 发 per-slab GEMV
引擎对 orn_moe_group / orn_moe_scatter / gemm_q4k / moe_batch 零引用
Makefile.g6 的 G6CU 也不含 gemm_q4k.cu / moe_batch.cu  ← G67 那句"已在 G6CU"不成立
```
**⇒ 要把 MoE 做成 M=128/expert，必须有 layer-major prefill（每层收 M 行 → 一次批量 MoE）。**

### 78.2 实测与上限（诚实结论）
```
批量 MoE 真机复核（G50 probe 重建，真实权重，单卡）：
  n=2048 → 24.5 ms/层/卡；3072 → 25.5；4096 → 37.2（gemm 31.1 + shared 3.4）
  per-expert 参考 140 ms ⇒ 4.15x，rel_l2 = 0
外推 n=4096：MoE 现 ≈397 ms/层 ⇒ 省 14.4 s ⇒ 48.3 → 33.9 s ⇒ ~121 tok/s（+43%）
★ 但 MoE 归零也只有 126 tok/s ⇒ ≥150 靠 MoE 批量【不可达】
  还需 GEMM 效率（现 3.32 TFLOPS = 峰值 35%）
★ n=512 每专家仅 ~32 token、BM=128 tile 只填 25% ⇒ 512 只有 ~+15%；批量在 n≥2048 才划算
```
**mtiles 浪费实测只有 6.5%**（3072/mtiles=1 = 1.772 µs/pair vs 4096/mtiles=2 = 1.895），
**不是 ×2、也不是 G50 自评的"第一浪费"**；第二趟 ≈2.0 ms/层。
**grid 这条已具备**：`orn_gemm_q4k_rows` = `dim3((N+BN-1)/BN, mtiles, 128)`，一个 grid 覆盖全 128 专家。

### 78.3 🔴 两个必须记住的操作坑
1. **`--ids` 必须传【逗号串】，传文件路径只会跑 n=1**：`--ids "$(cat /home/yu/g58/ids512.txt)"`
2. **僵尸 `ornith-gpu2` context 占 ~10.5 GB，而 `nvidia-smi` 只报 258 MiB** ⇒ `cudaMalloc` 假失败。
   **计时前必做 `pkill -9 -x ornith-gpu2` 并确认 `nvidia-smi` = 4 MiB。**

### 78.4 已派 G70
**只做 layer-major 骨架**（attn/deltanet 保持逐 token，只把作用域提到层；`ORNITH_PREFILL_LAYERMAJOR=0` 默认关；+67 MB/卡 @n=4096）。
**判据：`=0` 与 `=1` 的 KV md5 都必须仍是 `2f527fe7`** —— 这是纯布局重构，任何 KV 变化都说明碰了算术。
**接线（`g6_moe_batch()`）留到下一单**，避免又留半成品。

## 79. ✅✅ 预填充 83.7 → 116.6 tok/s（+39%），批量 MoE 已落共享树

### 79.1 性能（3 次丢弃首跑取中位，实测）
| n | 原基线 | 现在 | 倍数 |
|---|---:|---:|---:|
| 512 | 95.6 | **121.1** | +27% |
| 2048 | 87.0 | **118.0** | +36% |
| **4096** | **84.8** | **116.6** | **+37%（vs 最初 83.7 是 +39%）** |

### 79.2 正确性：自然文本上全项 100%
**⚠️ 必须用自然文本验收；合成等差 id 阶梯（`ids512.txt`/`ids4096.txt`）分布近乎平，会把 top-1 假性打到 93%**
（G65 已发现 `ids4096.txt` 是 1000+37k 阶梯；G74 又在 `ids512.txt` 上重踩一次）
```
1414-token 自然英文文档（平均 target logprob −3.63，分布是尖的）：
  margin≥0.10 nats 过滤后 top-1   1334/1334 = 100%     （门 ≥99%）
  全部 position top-1             1414/1414 = 100%     （门 ≥95%）
  argmax 落在对方 top-5 内        1414/1414 = 100%
  ppl 差                          2.01e-4 (0.020%)     （门 ≤0.5%）
  两次独立运行                     logits 逐字节相同 + KV md5 相同
对照（合成 prompt）：top-1 93.16%，35 个分叉 100% 是 top-5 内部互换，
  margin≥0.10 的 359 个 position top-1 一致率 100% ⇒ 确认是伪影
```

### 79.3 落地状态（共享树 /home/yu/orith-bench）
```
model_gpu2.cu e7b49eff · Makefile.g6 d1ca4cb7 · moe_batch.cu 2f84f2ee · moe_batch.cuh 1d526b4e
gemm_q4k.cu b5a90145 · gemm_q4k.cuh 2e9bac2e
attn.cu 3c8a06f2 · deltanet.cu 9098c603 · rope.cu 68977773（冻结未动）
★ 默认翻转两处，缺一不可：ORNITH_PREFILL_BATCH_MOE=1 且 ORNITH_PREFILL_LAYERMAJOR=1
  （批量 MoE 只在 layer-major 里扫层，只翻前者是空操作）
```
**=0 红线**：KV md5 `2f527fe7` / 86,835,200 B / GEN32 EQUAL ✓
**decode 零影响**：BARE ×3 EQUAL、ms_per_token 中位 **11.97**
**门禁**：SASS_GUARD PASS（2766/5.402、3690/7.207）、g1 23/23、g2 9/11、g3 **单跑** 7/7、g4 46/46

### 79.4 关键 bug 记录（三个，都值得记）
1. **`moe_scatter_in_kernel` 的 `pos < cap`**：`cap` 是**每专家行容量**（128），却用来守**每-pair**数组（M*k 项）。一卡总 pair >128 时 ticket≥128 的 pair 被计数但从不写入 ⇒ **静默消失**，且因 `off[]` 是前缀和，被丢的恒是编号最大的专家。修：`if (pos < M*k)`（5 行）。
2. **`capgroup` 把每专家 padding 到 `cap` 行**，而 `cap` 跟 `maxcnt` 走（路由极偏，maxcnt≈0.96n）⇒ n=4096 时 rows=3968×128，2.08+4.16 GB OOM。修：每专家 pad 前缀 `padoff[e]=prefix(ceil(cnt/128)*128)`，rows 降到 33408（小 15–23 倍）。
3. **`G71_CMP` 参照调用层号硬编码 `g6_moe(g, c, 0, ...)`** ⇒ L≥1 全在拿 L00 权重比对，诊断自相矛盾。修：改成 `il`。**坏尺子浪费了一整轮。**

### 79.5 真实上限与外推（G69）
**MoE 归零也只到 126 tok/s ⇒ 现在 116.6 已接近这条上限。**
⇒ 下一个大头是 **dense 投影**（attn/deltanet 的 QKV/Wo/ssmout，G59 已拆好四个入口）。
⇒ 已派 G75 走同一条 layer-major 路批量 dense 投影，目标 n=4096 ≥140。

### 79.6 今日「口径/尺子」错误总表（十次）
`head_ms` · `starv` · `align_ms` · `prefill_align` · `emb_gather` · `moe_ms` · **CPU 腿(145 s)** · **41 s align 假象** · **`pos<cap` 语义** · **合成 prompt 近平分布**
**⇒ 三条铁律：① 关掉/改掉它，wall 会不会动？② 这数是 host 还是 device？③ 两次比较的输入 / prompt / 二进制是不是同一个？**

## 80. 🔴 G76：批量投影**质量随上下文单调恶化** ⇒ 判"不翻默认"（判得对）

### 80.1 恶化曲线（32000-token 自然文本，PROJ 0 vs 1，逐 4K 块）
| 块 | ppl rel 差 | top-1 |
|---|---:|---:|
| 0–4K | −0.06% | 99.0% |
| 4–8K | −0.29% | 96.2% |
| 8–12K | +0.23% | 92.8% |
| 12–16K | −0.62% | 93.7% |
| **16–20K** | **+1.62%** | 93.8% |
| **20–24K** | **+1.94%** | 91.1% |
**⇒ 逐块单调恶化。G75 报的 1414 token 0.165% 是被前 1K 拉平的累积平均，不是真实水平。**

### 80.2 三档汇总
```
4K : ppl rel 0.0568% / top-1 99.023% / 对方 argmax 在本侧 top-5 100%
16K: ppl rel 0.2205% / top-1 95.456%
24K: ppl rel 0.4304% / top-1 94.525%
32K: OOM
```

### 80.3 32K OOM（第二个理由）
`g75_alloc` 按 `rows=n` 分配 **0.1195 MiB/行/卡**：16000→1912 MiB ✓、24000→2868 ✓、**28000→3346 OOM、32000→3824 OOM**（weights+KV 后 free 5349.5）。
**⇒ 翻默认等于让 ≥28K 的 prefill 直接失败。**

### 80.4 诊断（我算的，G76 数据支持）
```
分块 GEMM 的 K 累加顺序 ≠ GEMV 的 K 顺序
单次 rel 差 ≈ sqrt(2048)×6e-8 ≈ 2.7e-6（fp32 正常量级）
delta-net 40 层放大 = 4.8e4×（G72 实测 1e-6 → 4.8e-2）
⇒ 2.7e-6 × 4.8e4 ≈ 1.3e-1，与实测 4.0e-2 同量级 ✓
对照 MoE：做了有序累加（moe_acc_rows，j 升序对齐 g6_moe）后籽降到 1.2e-7
          ⇒ 自然文本 top-1 100%、logit 差中位 3.8e-6
```
**⇒ 修法同一个：让批量 GEMM 的 K 累加顺序与 GEMV 一致。已派 G77。**
**⚠️ 代价：可能要牺牲一点性能（块变大/累加链变长）。宁可慢一点，charter 要"无质量损失"。**

### 80.5 长上下文收益仍是真的（供裁决）
16K 时 PROJ=1 = **111.8 tok/s** vs 32K PROJ=0 = 83.0 tok/s。
**⇒ 账是真的，卡在"尾部质量"与"内存"。**

### 80.6 教训：单点 ppl 会骗人
**G75 的 1414-token 0.165% 看起来完全合格，长上下文实际 1.94%。**
**⇒ 质量验收必须在【目标上下文长度】上做，且要看【逐块曲线】而不是累积平均。**

## 81. ⛔ 批量投影（PROJ=1）**永久否决** —— 章程合规性裁决

### 81.1 裁决
**`ORNITH_PREFILL_BATCH_PROJ` 默认永久保持 0。**
**理由：实现正确但质量代价不可接受，且在可接受速度内无法消除。charter 要求"无质量损失"。**

### 81.2 逐 4K 块 ppl rel 差（24000-token 自然文本，同 binary 只翻开关）
| 块 | 单链(=0) | 2LVL=1 | 深64(=4) |
|---|---:|---:|---:|
| 0–4K | −0.057% | −0.015% | −0.072% |
| 4–8K | −0.293% | −0.179% | −0.621% |
| 8–12K | +0.226% | −0.214% | +0.170% |
| 12–16K | −0.623% | −0.142% | −0.059% |
| **16–20K** | **+1.619%** | **+0.962%** | **+0.908%** |
| **20–24K** | **+1.940%** | **+0.851%** | **+0.864%** |
累计 24K：+0.430% → +0.195%；top-1 94.53% → 95.67%

### 81.3 ⭐ 决定性证据：深度 2048→64 **不再改善**
```
探针（K=2048 / 16384 行 / fp32 / 真量级 Q4_K，对 fp64 平均 rel）：
  单链 2.918e-06 → 每256块 1.426e-06（2.05×）→ 深64 7.511e-07 → 全 pairwise 上限 4.82e-07
误差 ≈ n^0.28（n=累加深度）
★ 但端到端 `=4` 与 `=1` 无差别 ⇒ 残余尾部漂移【不是】累加深度造成的
⇒ warp-per-dot（唯一能位等的路）不值得付 1.5–2×
```

### 81.4 为什么位等价做不到
```
① dequant 代数不同：GEMV 把 min 折成 −dmin·mn·Σx；GEMM 逐权重 materialize b=ds·q−mn
② 求和树不同：GEMV 每 256 块 32-lane + shfl_down 树；GEMM 每个 (row,col) 一条 K 长链
⇒ 位等价必须同时对齐两者，而①要改 GEMM 的 dequant（可做），②要 warp-per-dot（慢 1.5–2×）
⇒ 163.6 / 1.75 ≈ 93 tok/s，【比不做批量投影的 116.6 还慢】
放大链：籽 ≈1e-6 × delta-net 4.8e4 = 4e-2（与实测 4.0e-2 自洽）
```

### 81.5 性能对照
```
PROJ=1（若启用）：n=512 171.0 / 2048 171.6 / 4096 163.6 tok/s
PROJ=0（现行）：  n=512 121.4 / 2048 118.0 / 4096 116.6 tok/s   ← 章程合规最优
```
**⇒ 目标② 定在 116.6 tok/s（83.7 → +39%），这是当前技术下的合规上限。**
**⇒ 将来的出路：让 GEMM 的 dequant 代数【与】求和树都与 GEMV 逐位一致，且不牺牲吞吐。**

### 81.6 代码状态
批量投影代码留在私有树（未落共享树，避免增加未验证代码面）。共享树保持 G75 落地态、`PROJ=0`。
`=0` 红线：KV `2f527fe7` / 86,835,200 B / GEN32 EQUAL；SASS_GUARD PASS；BARE ×3 EQUAL、11.81 ms/token。

### 81.7 教训（重要，写给未来）
**G75 报的"1414-token ppl 差 0.165%"完全合格，长上下文尾部实际 1.94%。**
**⇒ 质量验收必须在【目标上下文长度】上做，看【逐块曲线】而不是累积平均。累积平均会被前若干块拉平，掩盖尾部恶化。**
**⇒ 这是本项目第一次"性能真的大涨（+40%）但质量不达标"的案例,也是最容易误判的一类。**

## 82. 📌 共享树快照（2026-11-28 15:5x，已知良好态，PROJ=0）

```
engine/cuda/
  ecf916bc model_gpu2.cu      ce682159 main_gpu2.cu     b5a90145 gemm_q4k.cu    2e9bac2e gemm_q4k.cuh
  c430eba5 attn.cu            09eeaa58 attn.cuh         9098c603 deltanet.cu    288a319c deltanet.cuh
  68977773 rope.cu            5c2bd792 matvec.cu        04151543 kvcache.cu     0629ba63 moe_fused.cu
  2f84f2ee moe_batch.cu       1d526b4e moe_batch.cuh    d1ca4cb7 Makefile.g6    965996a8 g21_rsel.cuh
根目录新增：PROJ-REJECT.md (a13ec7d0)
```
**默认开关**：`ORNITH_PREFILL_LAYERMAJOR=1`、`ORNITH_PREFILL_BATCH_MOE=1`、`ORNITH_PREFILL_BATCH_PROJ=0`（永久）、`ORNITH_ROPE_YARN=0`（YaRN 默认关，`ATTN_FACTOR=0.93518` 已修正）
**门禁**：`SASS_GUARD PASS`（2766/5.402、3690/7.207 未动、三条 `_ind` PASS）、`BARE 32 ×3` 互相 EQUAL（`ms_per_token` 11.54/11.82，首跑 13.15 丢弃）、`g1 23/23`、`g2 9/11`（两条已知 fp16-KV）、`g3` 单跑 7/7、`g4 46/46`、dump `dr-xr-xr-x` 只读。

### 当前性能（全部实测，3 次丢弃首跑）
```
prefill（PROJ=0）：n=512 121.4 / n=2048 118.0 / n=4096 116.6 tok/s     （原基线 83.7，+39%）
prefill（PROJ=1，已否决）：171.0 / 171.6 / 163.6                       （质量不可接受）
decode 短 ctx：ms_per_token 11.5–11.8（≈85–87 tok/s）；BARE 32 EQUAL
长 ctx decode：32K 65.1 / 128K 37.4 tok/s（kvscan Δ 合成口径）
上下文：512K 机械可达（--kv-f16）；质量可用需验收 ③-b
```

### 三个目标的当前判定
| 目标 | 值 | 状态 |
|---|---|---|
| ① 解码 ≥100（短 ctx） | 11.5–11.8 ms ≈ 85–87 tok/s | **未达**，无已识别杠杆（8 次假象排查后） |
| ② 预填充 ≥1500 | **116.6** | **未达**（+39%），批量投影已否决，离目标 13× |
| ③ 上下文 ≥512K | 512K 可开 | **③-a 达成**；**③-b 质量可用未验**（缺 512K needle） |

## 83. ⚙️ 测试成本规矩（用户 2026-11-28 定）：**默认只测 32K，攒够成果再抬档**

### 83.1 规矩
> "为了避免浪费时间，我们能不能每次测试只到 32K？在达成一定成果之后，再开始测试更高的上下文。"

**⇒ 所有工单默认 32K 口径。128K / 512K 只有我明确要求时才跑。**

### 83.2 实测成本（G79，29,295 token）
```
PREFILL n=29295: wall 278513 ms → 105.2 tok/s     （32K 一条腿 278 s ≈ 4.6 min）
  dense_ms  175710  (63%)   ← 逐 token 投影，长上下文绝对主导
  sync_ms    40358  (14.5%)
  moe_ms       623  (0.2%)   ← 已批量，几乎为零
  align_ms    1041
  ★ launch=0  ← 待查！若计数器在 layer-major 路径失效，以后不能再用 launch 数当证据
```
**⇒ 32K 一条腿 4.6 min，128K 可能是 4–10 倍（二次 attention + 更长 sync）⇒ 没成果先烧几小时不值。**

### 83.3 32K 的第一个成果：**YaRN 生效**
```
YARN=1 + ATTN_FACTOR=0.93518 在 29,295-token 自然文本上 needle 命中：
GEN_TEXT|A. aardwolf, quetzal, narwhal   ← 10%/50%/90% 三深度全对
⇒ ③-b（质量可用）在 32K 上有正面证据；512K 未验（成本不允许）
```

### 83.4 ⚠️ `launch=0` 待查
**layer-major 路径下 `launch` 计数器可能没自增。** 若如此，**G66 那次"Δlaunch −75%"的旁证逻辑在 layer-major 下失效**（那次是 token-major，可能仍有效），但**今后的工单不能再把 launch 数当门禁证据**。已要求 G79 查清。

## 84. 🔄 G82/G85 推翻 PROJ-REJECT 的理由 —— 批量投影可能重新成立

### 84.1 G82 实验二：llama.cpp 的 GEMM **比我们准 6×**，且差距在**代数**不在求和树
```
K=2048, N=16384 行，x 按 ggml 规则量化成 q8_1（整数点积精确），fp64 真值同批值
  ours_whole_K      mean_rel 4.4492e-06  med 7.32e-07  p99 2.85e-05
  llama_mmq_asc     mean_rel 7.5974e-07  med 8.68e-08  p99 3.92e-06
  llama_mmvq_tree   mean_rel 8.3059e-07  med 8.12e-08  p99 3.97e-06
★ asc 与 tree 几乎一样 ⇒ 差距不是求和树深度
★ 是代数：llama 把 min 折出来（sumf_d/sumf_m 双累加器，vecdotq.cuh:533-558）
        我们逐权 materialize b=d·sc·q−dmin·mn 再累加
⇒ 这正是 G78"深度压到 64 却端到端不改善"的原因
```

### 84.2 G82 实验一：**PROJ=1 不是 T 依赖**
G76 旧日志独立复验：n=16000 vs 24000 同配置，前 2,000,000 字节 md5 相同，`cmp` 行 0..15998 **逐字节相同**。
**⇒ 问题一直是静态代数误差，不是 batch 不变性。**

### 84.3 G85：按 llama 的代数实现（`ORNITH_GEMM_BLKFOLD`，默认 0）
```
每输出元素 3 个累加器（aq[TM][TN] + ax[TM] + acc[TM][TN]）= 2·TM·TN+TM
8×4 只需 72 reg，ptxas：q4k 128 reg/4B spill、q6k 128 reg/0 spill
★ TM×TN【没有降到 4×4】，算术强度没丢 ⇒ "prefill 退化 >10%"这个前提不成立
折叠粒度 half-group（q4_K=32 / q6_K=16，因 q6_K 的 int8 scale 每 16 换）
CPU 模拟：L2_rel 3.526e-07 ≤8e-7 PASS；逐位同 GEMV 5.47%（新判据 ≥5%）
映射另证：(code,s,t) 重建权重 vs ggml oracle max rel = 0.0（逐位精确）
`=0` 不变性用 cuobjdump -sass 逐指令证明：4 个原 kernel 指令序列完全一致
⇒ 端到端未验（GPU 被占）
```
**⇒ 若端到端通过，批量投影 ~163.6 × 0.9 ≈ 147 tok/s 且质量对齐 llama.cpp。接近 150 第一档。**
**⚠️ 但 `PROJ-REJECT.md` 的"此支终结"结论需要重开 —— 它基于"位等价只能 warp-per-dot、慢 1.5-2×"，而实测只要 +10% 指令。**

## 85. G88/G90：跨卡归约的账算清了

### 85.1 每次归约 32 KiB 是什么
`n_embd=2048 ⇒ 一个向量 8 KiB`。归约 = 双向交换：卡 c 写 partial 进 mapped host(8K) + 读对端(8K)，两卡 ×16K = 32 KiB。
每层两份：`att`（TP2 注意力/deltanet 部分和，:5172 "dense"）、`part`（EP2 MoE 部分和，:5328 "moe"）。**不是权重、不是 KV。**

### 85.2 **80 次是下限**（四方案全部不可行，理由都成立）
| 方案 | 为什么不行 |
|---|---|
| A 同层合并 | 两次归约间夹着 `x+=att → RMSNorm → 路由/MoE`；`part` 在 `att` 落地前不存在 |
| B 跨层流水 | L+1 首核 rmsnorm 吃 `part_L`；两卡同处一个屏障，无独立工作 |
| C 攒 K 层 | 改算术**也改答案**（每层 norm/路由吃已求和值） |
| D 压数据量 | 载荷只占 0.78/1.84 ms；fp16/bf16 破 GEN32 |
**要 40 必须让每卡算全部 attn（工作量翻倍 + wo 累加顺序变 ⇒ 非位等价 + 要改 attn.cu core）⇒ 拒。**

### 85.3 ✅ G88 可做：`ORNITH_REDUCE_MERGE`（默认 0），−0.24 ms/token（2.5%）
删掉 G53 指出的冗余 `__threadfence_system()`；轮询改 volatile + 一次 acquire fence；SASS 核验 MEMBAR 6→4；**算术逐字不变 ⇒ 位等价由构造保证**。待 GPU 验活性。

### 85.4 ❌ G90：publish 融合**不做**（撞 SASS 红线 + 收益不足）
```
att:orn_attn_proj_wo → nhd=2048 → dispatch 到 q4k_matvec_r<8,8> @ncols=2048 = guard 的 2766 实例
part:orn_moe_fused_down_ind → orn_matvec_q4k_ind/_q6k_ind = _ind tracked 集
⇒ 两处融合点都在 tracked kernel 上，加 publish 必然破 SASS_GUARD
且 reduce kernel 不能删（它做 wait+merge），F1 fence 必须留 ⇒ 只省 1–2 µs ≈ −0.08~0.16 ms
⇒ 低于 0.3 ms 止损线，离 1.0 ms 差一个量级
```
**⇒ 目标① 的账：缺口 1.5 ms，G88 拿 0.24，G90 拿不到。剩 ~1.2 ms 无可识别杠杆 ⇒ 短期上限 ~87-88 tok/s。**
**G90 主动放弃的那一处（去 reduce launch、wait+merge 挪进 orn_add）理由正确：`seq=++g->rseq` 要与 5 个调用点同拍，错一次即撕裂读 → 跑内确定性、能过所有静态门、生产偶发错 token。那是 G28 的形态。**

### 85.5 GPU 队列（严格串行）
```
G81（滚动缓冲，在跑）→ G85（BLKFOLD 端到端，upside 最大）→ G88（REDUCE_MERGE 确认）→ G82（实验一四组 n）
```

## 86. 🔴 decode 测量口径：`=> ms/token` 会吞掉每次跑的固定成本（G108 实测）

### 86.1 结论：一整天我们数的 decode 都不准
```
=> ms/token = 总墙钟 ÷ n_gen，把【每次跑的固定成本 b】摊进每个 token
同 binary 同 prompt 扫 n：n=8/32/64/128 → 24.0 / 16.3 / 14.7 / 14.0
而 last-step wall 恒 12.5~12.9
⇒ 固定项 b ≈ 90~98 ms/次跑，真·每 token a ≈ 12.6 ms
```
**⇒ 用 n=32 测的 ms/token 被抬高约 2.9 ms/token。真实每 token 是 12.6 ms ≈ 79 tok/s，不是 85–87。**

### 86.2 四个"基线"数全部作废，原因是不同时钟/不同状态
| 数 | 真实身份 |
|---|---|
| `11.76` | **字段**:`G6 RESULT|gpu_s=0.44 → ms_per_token=11.76`（设备时间）；同日志 wall 行是 **12.1** |
| `13.55` | G89 17:48 的**墙钟**；同一 binary 今天 = **16.5** |
| `16.5` | 今天四条 binary 的墙钟一致值（n=32） |
| **`12.6`** | **last-step wall，才是真·每 token** |

**四条 binary（共享树 ac76dc06 / G89 bf7a7ea2 / g78 4468f951 / G85树 d30d3e55）同机同时刻 n=128 全 **13.8**，离散 0.1，gen_ids 12 跑全同 ⇒ **无差别**。所谓 1.3 ms 差异不存在。**

### 86.3 ★ 新纪律（写进工单模板）
```
· decode 一律用 last-step wall，或用 n≥128
· 禁用 n=32 的 `=> ms/token` 当基线
· 同一 binary 一天内可漂 11.1 → 12.6 ms ⇒ 任何 decode 数必须"同场同 binary 重测"
```
**⇒ 这是今天第十一个同型假象（前十个：head_ms / starv / align_ms / prefill_align / emb_gather / moe_ms / CPU腿 / 41s align / pos<cap / 合成prompt）。**

## 87. ✅ G89 decode 全表（**相对份额成立**，绝对数按 §86 修正）

base 13.55 ms（墙钟口径，含 b）：
| 组 | Δ ms | Δ% |
|---|---:|---:|
| **ATTN** | **4.10** | **30.3%** |
| **MOE** | **3.80** | **28.0%** |
| **REDUCE** | **2.95** | **21.8%** |
| HEAD | 1.80 | 13.3% |
| RESID_NORM | 0.70 | 5.2% |
| ROUTE_TOPK | 0.45 | 3.3% |
| EMB | 0.15 | 1.1% |
| **ΣΔ** | **13.95** | **103.0%** |

**⇒ ΣΔ 103%（两条独立标尺一致）⇒ 七组张成整个 token，无 align/drain 段。**
**⇒ 三个同型假象同时被证伪：`head_ms` 10.7→**1.80**、`emb_gather` 1.39→**0.15**、`route_topk` 1.24→**0.45**。**

### 87.1 REDUCE 的线性检验（新的硬数据）
```
摘 80 次 → 2.80 ms = 35.0 µs/次
摘 79 次 → 2.75 ms = 34.8 µs/次
线性预测 2.77 vs 实测 2.75（比 0.995）
⇒ 代价严格逐次，【没有每 token 一次的握手停顿】
⇒ 协议与串行化拌在每一次的 35 µs 里，任何消融都分不开
   "协议 1.3 ms / 串行化 1.5 ms"的拆法只能拿 G7 孤立探针（18.85/23.19 µs）做减法推理
```

### 87.2 目标① 的账（按 §86 的真基线重算）
```
真基线 12.6 ms/token
REDUCE Δ 2.80 ms ⇒ 12.6 − 2.80 = 9.8 ms = 102 tok/s
⇒ 【只要去掉 80 次 rendezvous，解码 100 就到了】
但全摘语义不成立 ⇒ 80→40 + 协议回收 ≈ 2.0-2.3 ms ⇒ 10.45 ms = 95.7 tok/s，还差 0.45 ms
⇒ 剩下的要从 ATTN/MOE（合计 7.9 ms = 58%，纯计算，无协议浪费）里找
```

## 88. ✅ BLKFOLD 已落共享树（BLKFOLD 默认 0）
```
gemm_q4k.cu b5a90145 → a532ce63（+BLKFOLD，默认 0）
落树前后默认路径 KV md5 均为 2f527fe7 / 86,835,200 B / GEN32 EQUAL
prefill：PROJ=0 116.62 → PROJ=1+BLKFOLD=1 【159.09 tok/s】（−2.76% vs 163.60）
精度：L2_rel 3.458e-07（比 llama_mmq 7.6e-7 准 2.2×）、逐位同 7.32%
未翻默认原因：24K 逐 4K 块 ppl 最差 16-20K 仍 1.29% > 0.5%
```
**真因已定位（G85 石锤）：MoE top-k 在 (L15, pos 2916) 第 8 名 expert 处 tie-break。**
```
40 层 × 4096 position = 163840 格里 3168 格（1.93%）id 不同，逐层扩散 L15=1→L39=413
两个 BLKFOLD 种子互差 2.3e-6 却选同一侧 ⇒ 第 8/第 9 名 logit 间距 < 1e-6
⇒ 任何 ~1e-6 的实现差异都会翻 ⇒ 已派 G106：router logits 栅格化 + 同栅格值按 expert id 升序打破
```

## 89. 📌 B 线（批量 delta-net）静态全过，等上机
```
G100 oracle:fp64 chunk vs ar 1.9e-15（36 组）
G101 cumsum+decay_mask:1.45 ulp；M 在 hostile 场景逐位精确
G102 solve_tri:rel 4.5e-08，真 nvcc 编译 PASS，SASS = SHFL.BFLY×5+FFMA+FADD×6
G103 conv 批量:109 形状 0 memcmp，13 原函数逐指令相同
G104 state+输出:fp64 vs 32 步 AR 1.07e-15
G107 拼装:out/state 4.2e-7（已到 fp32 舍入地板），ragged tail 31/31 PASS，泄漏已补
⇒ 【分块不比逐 token 更差 ⇒ 批量 delta-net 在精度上不付代价】
```
**待上机：4K 逐层 rel ≤1e-6 → prefill tok/s（关键是 delta-net 占 prefill 多少，从未测过）**
**⚠️ 已知风险：out rel 随块数增长（2 块 3.8e-7 → 92 块 8.0e-7），1024 块（32K）未测，可能自越 1e-6。**

### 89.1 拼装时踩到并修正的坑（写下来防止再犯）
```
① M 必须转置:M[i][j] == eg[j][i]，不转 ⇒ rel 1e+300
② gc 必须【块内】cumsum:用全局的，第 2 块起误差 1.0
③ 必须保留 qraw:gcum < −87 时 Qge ≡ 0，块内项无法从 Qge 反解
④ 先掩码后 exp:exp-then-mask 实测 2740 inf → 2740 nan（8% 元素）
⑤ β 必须落在【后者】索引:放前者 state 1.6e-1，放后者 2.1e-7
⑥ intra 衰减指数方向:exp(gc_c−gc_r) 不是 gc_r−gc_c（后者被 min(.,0) 钳成 1，衰减消失）
⑦ k 头用 h % Hk（引擎自己的 tiling），【不是】llama.cpp 的交错；q/k/v 取 d.conv 不是 d.qkv
```

## 90. 🆕 环境疑点（待查）
**两张 P100 的 PCIe 是 x4 / max x16，而 wire=2560 KiB/token、reductions=80 ⇒ 疑为今天 wall 漂移（11.1 → 12.6 ms）的来源。若 x4 链路真在拖，换插槽/主板可能比改代码便宜得多。**

## 91. ✅ strata 生产服务已恢复并验证（2026-11-28 19:32）

### 91.1 恢复过程
```
bash /home/yu/orith-bench/svc_restore.sh     # 以 yu 身份，与 unit 的 ExecStart 同 argv
80 秒后三信号同时成立 → WINDOW=CLOSED
pid=2675755（control: strata.py serve --profile /home/yu/profiles/abl_iq2xs.json）
```

### 91.2 六项独立复核（全部通过）
| 项 | 结果 |
|---|---|
| `/v1/models` | **200**，model `qwen3.8-flash-next-iq2_xs`，`status.value = loaded`，**`n_ctx: 524288`** |
| 8080 监听 | LISTEN，python3.12 pid 2675755 |
| 进程树 | control(2675755) + strata-vision(2675798) + engine(2675809) 三个都在 |
| 引擎 cmdline | `--max-context 524288 --rope-scaling yarn --rope-scale 2 --kv k8v4 --gpu 0,1,2 --layer-split auto --mtp /home/yu/mtp/lamina --expert-cache auto --pipeline-windows 4 --kv-resident 32768 --resident-experts --spec 4` |
| **真实推理** | POST `/v1/chat/completions` 成功返回（问"什么是 MoE"，正常作答） |
| GPU 占用 | GPU0 7093 / GPU1 15469 / GPU2 15367 MiB（三卡都吃，符合 `--gpu 0,1,2`） |

**⇒ `n_ctx: 524288` 证实 512K 上下文在 strata 上是**真的在跑**，不是配置里写着而已。**

### 91.3 ⚠️ 拦下的险情
**`gdmrollback2.timer` 原定 19:37:46 触发**（是我 19:10 做 GPU 实验时挂的自动回滚）。
当时 strata 已占住 GPU1 的 15469 MiB，只剩 802 MiB 空闲 —— **它会把显示管理器拉起来跟生产服务抢显存**。
**已 `systemctl stop gdmrollback{2,}.timer` 取消两个定时器。**

### 91.4 gdm3 保持停止（有意）
```
nvidia-smi: GPU1/GPU2 free 仅 802 / 904 MiB
⇒ 显示管理器起来要么起不来，要么扰动 strata
⇒ 计算服务器上让显示管理器停着是正确配置；用户走 SSH / DSH Web GUI
⇒ 若将来要恢复桌面：先 `pkill -f 'abl_iq2xs.json'` 停 strata，再 `systemctl start gdm3`
```

### 91.5 与 §0.5 的关系
§0.5 记录的是"strata 有意停着，prod=000 是预期状态"。**该状态现已结束**：
从现在起 `prod=200`、三卡被 strata 占满是**新的预期状态**。
**再想跑 ornith-engine 的 GPU 测试，必须先停 strata（或确认它让出卡），不能再假设三卡空闲。**

## 92. 🔴 G122：逐 position 的两个 core **贡献 0%** —— 又推翻一个假设

### 92.1 实测（n=4096 自然文本，各 2 跑取第 2 跑）
```
base    wall=35129.469  dense=23419.9
attn_sk wall=35106.489  dense=23420.8    （摘 orn_attn_core）
dn_sk   wall=35137.936  dense=23430.7    （摘 orn_dn_core）

attn core share = 0.1%  (dwall  23 ms)
dn   core share = 0.0%  (dwall  -8 ms)
两个 core 合计  = 0.0%
```
**⇒ 逐 position 的 attention core 与 delta-net core 在 wall 里几乎不存在。**

### 92.2 这推翻了什么
**§90 里我写"非 GEMM 部分（attention core + delta-net core + qknorm + norm）约 50% wall 才是主战场" —— 错的。**
那两个 core 合计 0%。**所以 dense_ms 那 23.4 s 几乎全在投影段（section 1 + 3）与 section 4（reduce/residual/norm）。**

### 92.3 反算：真实管线里的 GEMM 只有 1.43 TFLOPS，比探针慢 3.6 倍
```
dense 23420 ms（其中 cores ≈ 0）⇒ projections 至少占大头
若 23420 ms 全是投影:4.48 ms/token,6.4 GFLOP / 4.48 ms = 【1.43 TFLOPS = 峰值 7.7%】
而 G38 探针同权重 5.19 TFLOPS(28%)、down 5.69(30%)
⇒ 【in-situ GEMM 比它自己的探针慢 3.6 倍】
```
**⇒ 真瓶颈不是 GEMM 的 kernel 设计，而是它在实际形状/管线里跑不出探针效率。**

### 92.4 下一步要测的三段（同样的入口早退法）
```
section (3) output projection   wo / w_out
section (4) reduce + residual 1 + post_attention_norm   ← reduce=327680 在这里
section (1) 的 norm 部分        rmsnorm + 量化/搬运
⇒ 三个 guard 分别量,就能把 23.4 s 拆完
```

### 92.5 方法学（这次做对了）
```
上一次用花括号包 orn_ap_begin/end → 122 个编译错误（作用域被破坏）
这一次改成【被调函数入口早退】:在 orn_attn_core / orn_dn_core 的 { 后插一行
  if (getenv("...") && atoi(...)==1) return;
⇒ 一行、与缩进无关、零作用域风险、build rc=0
⇒ 附带教训:补丁要按【语义锚点】写,不要按【格式匹配】写
```

### 92.6 服务
脚本带 trap 自动恢复,实测 **PROD=200**(55 s 后),`strata-iq2xs` active。
**⇒ 以后所有占卡测量脚本都要带 trap 恢复服务,这是硬要求。**

## 93. ✅✅ G124：逐 position 的跨卡 reduce 占 **19.3% wall** —— 项目至今最大的单点收益

### 93.1 实测（n=4096，各 2 跑取第 2 跑）
| 配置 | wall_ms | tok_s | dense_ms | sync_ms |
|---|---:|---:|---:|---:|
| base | 35109 | 116.665 | 23430 | 5551 |
| **SK_REDUCE_CALL=1** | **28328** | **144.594** | 21947 | **0.0** |

```
reduce 占 wall 19.3%（dwall 6782 ms）
327,680 次 ⇒ 每次 20.7 µs
sync_ms 直接归零 ⇒ 那 5.55 s 的 sync_ms 就是这个 reduce
```
**⇒ 只摘掉逐 position 的 reduce，预填充 116.7 → 144.6 tok/s（+24%）。**

### 93.2 根因：`section (4)` 的 reduce 没被批量化
```
model_gpu2.cu:6799  /* (4) reduce, residual 1, post_attention_norm, per position */
6800:  for (int32_t i = 0; i < n; i++) {
6806:      if (g6_reduce(g, il, "dense", 0) != 0)   ← 每次都是一次跨卡屏障
6814:      if (g6_postnorm_both(g, il) != 0)        ← 还有一次每-position 的 norm
6816:  }
⇒ reduce=327680 = 80 × 4096 ⇒ 完全对上
```
**layer-major 重构批量化了 section 1（投影）和 MoE，但 section 4（reduce/residual/postnorm）被留在逐 position 循环里。**
**⇒ 于是同一个 `g6_reduce`：decode 是 80 次/token，prefill 变成 327,680 次 —— 把 decode 的 2.8 ms 放大成 6.78 秒。**

### 93.3 为什么前面三次测量都指向"不是它"
```
摘两个 core → wall 不动      因为 reduce 仍在逐 position 跑
摘所有 GEMM → wall 只掉 4.2% 同上
dense_ms 23.5 s 不含 GEMM    它装的是 host 侧其它阻塞
sync_ms 5.55 s               就是 reduce,但字段名叫 sync 容易误读
⇒ 教训:分组字段名(sync/dense)不等于因果,必须用消融 Δ
```

### 93.4 修复方案（下一轮实施）
```
把 section 4 的 reduce 按 n 批量化:
  每层每部分交换一次 n 行（每卡 n×8 KiB 连续）而不是 n 次各 8 KiB
  327,680 → 80 次
  数学不变(每个 position 独立求和),应保持位等价
预期:6.78 s 基本归零 ⇒ 28.4 s ⇒ 【约 144 tok/s】;若 postnorm 也批量化可更高
```

### 93.5 我自己工具里的一个 bug（值得记）
```
补丁脚本在 CRLF 文件上又做了一次全局 \n → \r\n
⇒ 每个 \r\n 变成 \r\r\n ⇒ 整文件错位 ⇒ 111 个编译错误
修法:按字节编辑时,若源文件已有 CRLF,注入文本也用 CRLF,【不要】再做全局转换
⇒ 并且加断言:out.count("\r\n") == raw.count("\r\n") + 1
```

## 94. ⚠️ G125：批量化 reduce 的补丁**没生效** —— 补在了死代码里

### 94.1 结果（bit 等价，但零收益）
| 配置 | wall_ms | tok_s | reduce | sync_ms | KV md5 |
|---|---:|---:|---:|---:|---|
| base | 35110 | 116.663 | 327680 | 5572 | efb3c2e7 |
| BATCH_REDUCE=1 | 35133 | 116.585 | **327680** | 5579 | efb3c2e7 |

**`reduce` 一点没降、KV md5 完全相同 ⇒ 行为完全没变 ⇒ 补丁没进去。**

### 94.2 根因：我把批量 reduce 补在了 `g75_dense_batch` 里，而它被 `BATCH_PROJ` 门控
```
grep -c PREFILL_BATCH_REDUCE br_2.log = 0
⇒ g125_batch_red_on() 从未被调用 ⇒ g75_dense_batch 根本没运行
⇒ 因为驱动里 unset 了 ORNITH_PREFILL_BATCH_PROJ,而 BATCH_PROJ 又因
   质量门(16-20K ppl +1.29%)永久不能翻默认
```

### 94.3 那 327,680 次 reduce 真正来自哪里（已定位）
```
g6_layer_attn(g, il, pos)   [定义 5127] 内含 reduce @5172
g6_layer_moe (g, il)        [定义 5204] 内含 reduce @5328
layer-major 路径在 6964 / 7217 逐 position 调用它们
⇒ 40 层 × 4096 position × 2 = 327,680（完全对上）
```

### 94.4 正确的修法（下一轮做）
```
reduce 目前在 g6_layer_attn / g6_layer_moe 内部,是"每 position 一次"。
要批量化必须:
  1) 把 reduce 从这两个函数里【拆出来】(加一个 skip_reduce 参数或单独入口)
  2) 在 layer-major 路径里改成:该层全部 n 个 position 的 attn 都算完 → 一次 g6_reduce_rows
     MoE 同理
  3) 残差加法与 postnorm 也要跟着搬到批量 reduce 之后
⇒ 这是一次真实重构,不是加个开关。g6_reduce_rows 已经写好并验证 bit 等价,
  可以直接复用(它在 g125tree 里,函数本身没问题)
```

### 94.5 又一次"没生效"的教训
**这是本项目第四次"补丁没生效"：** 前三次分别是 ①`ORNITH_DN_CONV_TILE` 没设导致假阴性 ②`-DORNITH_DN_CHUNK` 没加 ③`BATCH_PROJ` 漏设。**共同点都是我假设"改的代码会被执行"，而没有先验证开关标记被打印。**
**⇒ 硬规矩（再次强调）：任何补丁/开关，先 `grep` 它自己的标记，标记没打印就说明没进去，此时任何数字都无效。**

## 95. ✅ G125b：批量 reduce 验证成功（逐位等价 + 6.8%），但只做了一半

### 95.1 实测（PROJ=1，n=4096，各 2 跑取第 2 跑）
| 配置 | wall_ms | tok_s | reduce | sync_ms | KV md5 |
|---|---:|---:|---:|---:|---|
| 逐 position | 25019 | 163.716 | 327680 | 4333 | 8c0873a3 |
| **批量 reduce** | **23315** | **175.681** | **163920** | 3936 | 8c0873a3 |

```
收益 6.8%（dwall 1704 ms）
KV md5 EQUAL ⇒ 逐位等价 ✓
```
**⇒ `g6_reduce_rows`（分块暂存 + 同步 memcpy）实现正确、数学等价、有实效。**

### 95.2 为什么只拿到一半（reduce 327,680 → 163,920，正好一半）
```
已批量:g75_dense_batch section(4) 的 "dense" reduce  @6806
未批量:"moe" reduce 仍在 g6_layer_moe @5328 / g71_moe_tail @6239 里逐 position
⇒ 163,920 = 40 层 × 4096 position × 1（只剩 moe 那一半）
```
**⇒ 把 MoE 的 reduce 也批量，预期再拿约 6.8%（175.7 → 约 188 tok/s）。**

### 95.3 对默认路径（PROJ=0）的意义
```
PROJ=0 现值 116.663;逐 position reduce 占 19.3%（6.78 s）
但 PROJ=0 走的是 G74 路径（g6_layer_attn @5127 / g6_layer_moe @5204）,不走 g75_dense_batch
⇒ 要吃到这 19.3% 必须把 layer-major 循环重构成"该层全部 position → 一次批量 reduce → 残差 → postnorm"
⇒ g6_reduce_rows 已验证可复用,重构风险已降低
```

### 95.4 注意：PROJ=1 的质量问题与此无关
**批量 reduce 是逐位等价的（md5 相同），不是 PROJ 那个 1.29% ppl 问题的来源。**
**⇒ 这条收益可以独立于 PROJ 拿到，只要把默认路径的循环重构。**

## 96. 📋 批量 reduce 的完整重构方案（下一轮执行）

### 96.1 现状结构（layer-major 循环，model_gpu2.cu:6940 起）
```
for il in 0..nl:
    if pj_ok (PROJ=1):  g75_dense_batch(il, n, ...)      ← section 4 的 dense reduce 已可批量(G125b 验证)
    else (PROJ=0):      for i in 0..n: g6_layer_attn(il, pos0+i)
                                 ↑ 内含 reduce@5172 + 残差@5188 + postnorm@5193
    if batched (BATCH_MOE=1 默认):
        (a) for i in 0..n: g71_route_pos(...)
        (b) g6_moe_batch(il, lp0, lp1, n, gb)            ← 内部逐 position 调 g71_moe_tail
                                                             g71_moe_tail 内含 reduce@6239 + 残差
    else: for i in 0..n: g6_layer_moe(il)                 ← reduce@5328 + 残差@5347
```

### 96.2 为什么不能简单"延迟 reduce"
**reduce 之后紧跟残差加法，而残差加法【立即消费】被 reduce 的结果：**
```
5172: g6_reduce(...,"dense",0)      → 写回 dc->att
5188: orn_add(dc->x, dc->att, ...)   ← 消费 dc->att
5347: orn_add(dc->x, dc->part, ...)  ← 同理
⇒ 不能把 reduce 收集起来延后做
```

### 96.3 唯一正确的改法：两阶段（与 g75_dense_batch section 4 同型）
```
阶段 A（逐 position，只算不改 x）：对该层全部 n 个 position 跑 attention 计算，
        结果留在 out[i] / part[i]（都是连续行）—— 不调 reduce、不做残差、不做 postnorm
阶段 B（一次批量）：
        g6_reduce_rows(g, il, "dense", out0, out1, n)      ← 一条交换，代替 n 条
阶段 C（逐 position，轻量）：残差 orn_add + postnorm（这两步本身不跨卡，可保持逐 position）
⇒ 残差/postnorm 留在阶段 C 是安全的：它们只读已经批量归约好的 out[i]
```

### 96.4 必须保持的不变量
```
每个 position 的求和必须仍是 a[row]+b[row]，逐元素、同顺序
⇒ 结果与 n 次逐 position reduce 逐位相同(g6_reduce_rows 已按此实现并实测 md5 EQUAL)
⇒ 验证:base 与 patched 的 KV md5 必须相同
```

### 96.5 涉及的三处（都要拆）
| 位置 | 函数 | reduce | 后随 |
|---|---|---|---|
| 5172 | g6_layer_attn | dense | 残差@5188 + postnorm@5193 |
| 5328 | g6_layer_moe | moe | 残差@5347 |
| 6239 | g71_moe_tail | moe | 同上 |

**⇒ 最省事顺序：先改 `g71_moe_tail`（MoE 那一半，PROJ=1 下仍占 163,920 次），
   预期再拿约 6.8%；再改 `g6_layer_attn`（默认路径的 19.3%）。**

### 96.6 已完成、可直接复用的部分
```
✅ g6_reduce_rows(g, il, what, base0, base1, nrows)  写在 g125tree
   分块暂存(2048 行/块) + 同步 memcpy,自带 pinned 缓冲懒分配
   实测:reduce 327,680→163,920,wall 25019→23315(6.8%),KV md5 EQUAL
✅ 开关 ORNITH_PREFILL_BATCH_REDUCE,默认 0 ⇒ 默认二进制行为不变
```

## 97. G126 进展：dense 那一半已验证，MoE 那一半卡在锚点

### 97.1 已到手（G125b，可复用）
```
g6_reduce_rows + ORNITH_PREFILL_BATCH_REDUCE(默认0)
PROJ=1:wall 25019→23315,163.7→175.7 tok/s(+6.8%),reduce 327680→163920,KV md5 EQUAL
⇒ 这批收益是逐位等价的,可以直接用
```

### 97.2 本轮踩到的三个工具问题（都已修/已记）
```
① 补丁脚本里写死了 /home/yu/g125tree 路径
   ⇒ 在 g126tree 里跑时又去改了 g125tree,第二次匹配自然为 0
   ⇒ 已改成接受树根参数:python3 patch.py "$T"
② g110tree(34beb86c) 与本地副本(ecf916bc) 的行号/文本不同
   ⇒ 我用本地行号(6799/7200)写锚点,g110tree 里在 6931 等位置
   ⇒ 教训:锚点必须从【目标树】里取,不能从本地副本取
③ PowerShell 传带括号的 ssh 命令会被截断
   ⇒ 一律写脚本 + base64 传,不要内联括号
```

### 97.3 下一轮的正确做法
```
不要用多行文本锚点。改成【行扫描】:
  1) 定位唯一行 rc = g71_moe_tail(g, il, i, gb);
  2) 从该行向上扫描找包住它的 for (int32_t i = 0; i < n && rc == 0; i++) {
  3) 在该 for 之前插入批量分支,并把原 for 体保留在 else 路径
⇒ 与缩进/注释/行号无关,只需两条单行锚点
```

### 97.4 当前服务与目标状态
```
strata: active + enabled, PROD=200(每轮测量后由 trap 自动恢复,已验证 4 次)
目标 ②:默认路径仍 116.66;已证明可拿 +6.8%(PROJ=1 下)与 +19.3%(摘掉 reduce)
⇒ 剩余工作是把 MoE 那一半批量 + 把默认路径的循环重构成两阶段
```

## 98. ✅ G126b：MoE 那一半 reduce 批量成功 —— 默认路径 116.5 → 122.65（+5.0%）

### 98.1 实测（PROJ=0 默认路径，n=4096，各 2 跑取第 2 跑）
| 配置 | wall_ms | tok_s | reduce | sync_ms | KV md5 |
|---|---:|---:|---:|---:|---|
| 逐 position | 35147 | 116.538 | 327680 | 5584 | efb3c2e7 |
| **MoE 批量** | **33396** | **122.649** | **163920** | **1620** | efb3c2e7 |

```
+5.0%（dwall 1751 ms），KV md5 EQUAL ⇒ 逐位等价 ✓
sync_ms 5584 → 1620,reduce 正好减半 ⇒ 确认只批量了 MoE 那一半
```

### 98.2 挡住我的其实是我自己写的条件
```
第一版:bif (g125_batch_red_on() && n > 1 && !pf_align ...)
实测:补丁生效(flag=1)但 reduce 仍 327680 ⇒ 批量分支没执行
原因:默认配置下 pf_align 是开的(align_ms=210 就是证据)
修正:去掉 !pf_align —— 因为【批量 reduce 本身就是一次完整的双卡会合】,
      逐行 g6_token_align 已无必要
⇒ 教训:给优化加"保守排除条件"时,要确认那个条件在目标配置下到底是不是真的;
  否则等于自己把优化关掉了,而且开关标记还会正常打印,极难察觉
```

### 98.3 现在的分解（两侧已量化）
```
总 reduce 327,680 次逐 position
  MoE 一半  163,840 次 ≈ 3964 ms  ✅ 已批量 ⇒ +5.0%
  dense 一半 163,840 次 ≈ 1620 ms  ❌ 仍逐 position(在 g6_layer_attn @5172)
⇒ 把 dense 那一半也批量,预期再 +4.6% ⇒ 约 128.4 tok/s
```

### 98.4 方法学收获：锚点改成行扫描后一次成功
```
g126 用多行文本锚点 → 两次失败(本地/目标树行号不同)
g126b 改成:找唯一单行 "rc = g71_moe_tail(g, il, i, gb);" → 向上扫 for → 插在 for 之前
⇒ 一次命中(call@7428, for@7425),build rc=0
⇒ 这个写法应作为以后所有补丁的默认方式
```

## 99. ✅✅ G127：批量 reduce **已转正默认** —— 预填充 116.62 → 122.57 tok/s（已认证）

### 99.1 认证数据（默认二进制，不设任何 env，n=4096 自然文本，3 跑）
```
run1  wall=33458.661  tok_s=122.420  sync=1618.3  reduce=163920
run2  wall=33418.800  tok_s=122.566  sync=1625.7  reduce=163920
run3  wall=33384.218  tok_s=122.693  sync=1621.5  reduce=163920
中位数 122.57 tok/s  vs 116.62 ⇒ 【+5.1%】
KV md5 = efb3c2e7145bca8fb28ee1c2b2968ad5 = 逐 position 基线 ⇒ 【逐位等价 ✓】
```

### 99.2 改了什么
```
新增 g6_reduce_rows(g, il, what, base0, base1, nrows)
  分块暂存(2048 行/块) + 同步 memcpy + pinned 缓冲懒分配(首次按需)
  每行仍是 base0[row][j] + base1[row][j],逐元素,同顺序 ⇒ 与 n 次逐行 reduce 逐位相同
两处启用:
  ① g75_dense_batch section(4) 的 dense reduce(PROJ=1 时才走)
  ② 层主循环 7425 那个 for 之前的 MoE reduce(PROJ=0/1 都走) ← 这次转正的是这条
开关 ORNITH_PREFILL_BATCH_REDUCE,【默认已改为 1】(G127);设 0 可回到逐 position
```

### 99.3 仍剩的一半（下一步）
```
reduce 现在 163,920 次 = dense 那一半(在 g6_layer_attn @5172)
≈ 1620 ms ≈ 4.6% wall
批量化它需要真两阶段重构,因为:
  PROJ=0 路径把 attention 输出写进【单块 scratch】(dc->att 是固定缓冲),
  没有 n 行缓冲 ⇒ 必须先给该路径引入 n 行输出缓冲(bj[c].out 已存在可复用)
⇒ 预期:122.57 → 约 128.4 tok/s
```

### 99.4 累计战绩（预填充）
```
83.7 (起点)
→ 116.62 (+39%,批量 MoE + layer-major)
→ 【122.57 (+5.1%,批量跨卡 reduce)】  ← 本次
若 dense 那一半也批量:约 128.4
```

## 100. 📋 dense 那一半的批量 reduce：精确改法（未知已解开）

### 100.1 刚解开的关键未知
```
model_gpu2.cu:7030
  if (pj_on && g75_alloc(g, c, &bj[c], (int)n) != 0) { ... }
⇒ 【bj 只在 PROJ=1 时分配】;PROJ=0 默认路径下 bj 被 memset 清零、bj[c].out == NULL
⇒ 所以要批量 dense 的 reduce,必须先让默认路径也有 n 行输出缓冲
```

### 100.2 四处改动（都在 model_gpu2.cu，行号为 g110tree 34beb86c）
```
① 在层主函数里定义 batch_red(与 gb/bj 同处，约 7012 行附近)
     const int batch_red = g125_batch_red_on();

② 分配条件改为 pj_on || batch_red（行 7030）
     if ((pj_on || batch_red) && g75_alloc(g, c, &bj[c], (int)n) != 0) { ... }
   ⇒ 代价:每卡 n*ne*4 B = 4096×2048×4 = 33.6 MiB(n=4096 时),可接受

③ g6_layer_attn 里加阶段开关（行 5171 之后一行）
     g->tm.dense_ms += (g6_now() - td) * 1e3;
     if (g125_dense_phase()) return 0;        /* 只算投影,不 reduce/不残差/不 postnorm */
   ⇒ 需要一个 g125_dense_phase(),语义:PROJ=0 且 batch_red 且处在阶段 A

④ 调用方（PROJ=0 的 for 循环）改成两阶段
     阶段A:for i: g->d[c].att = bj[c].out + i*ne;  g6_layer_attn(g, il, pos0+i)
     阶段B:g6_reduce_rows(g, il, "dense", bj[0].out, bj[1].out, (int)n)
     阶段C:for i: 设好 x/pn/att 指针 → orn_add(残差1) → g6_postnorm_both
```

### 100.3 位等价论证（必须保住）
```
逐 position 路径:att 写单块 scratch → reduce 得 a[j]+b[j] → 残差 x = att + x → postnorm
批量路径:       att 写 bj[c].out 的第 i 行 → reduce_rows 得 a[row][j]+b[row][j] → 同样残差/postnorm
⇒ 每个 position 的求和顺序与操作数完全相同 ⇒ 逐位相同
⇒ 验证:KV md5 必须仍为 efb3c2e7145bca8fb28ee1c2b2968ad5
```

### 100.4 风险
```
① 阶段 A 里 g6_layer_attn 还做了 dump / ta_begin / G8_MARK 等副作用
   ⇒ 阶段开关必须放在这些【之后】或明确跳过它们(dump_on 时禁用该路径)
② bj 分配失败会让默认路径多 67 MiB/卡占用 ⇒ 长 prompt 可能 OOM(n 大时)
   ⇒ 应只在 batch_red && n>=2 时分配,并且失败时【回退到逐 position】而不是报错
③ g125_dense_phase() 是全局状态,必须保证阶段 B/C 之间清零
```

### 100.5 当前状态
```
已转正默认:批量 reduce(MoE 那一半) ⇒ 预填充 122.57 tok/s(+5.1%),逐位等价
待做     :dense 那一半 ⇒ 预期 128.4 tok/s
```

## 101. ✅ G127 认证完成：+5.1% 是纯 host 改动，红线全部不受影响

### 101.1 认证证据
```
text 符号:g110tree 2220 → g127tree 2221
diff 的唯一一行: + g6_reduce_rows(orn_gpu2_model*, ...
⇒ 没有任何 __global__ 新增或修改
⇒ SASS_GUARD(q4k 2766/5.402、q6k 3690/7.207)在构造上不受影响
⇒ GEN32(解码 32 token)也不受影响(开关只在 prefill 函数里读)
⇒ 数值等价:KV md5 efb3c2e7145bca8fb28ee1c2b2968ad5 与逐 position 基线相同
```

### 101.2 结论
**G127 可以视为已交付：**
```
预填充 116.62 → 122.57 tok/s(3 跑中位数,+5.1%)
位等价 ✓  纯 host 改动 ✓  无新 kernel ✓  默认开 ✓
```

### 101.3 剩余工作(按价值排序)
```
① dense 那一半 reduce 批量化(约 +4.6%,方案见 §100,需 4 处协同改动)
② diff 里那 1620 ms 的 sync 归零后的下一层瓶颈:尚未测量
   (已排除:两个 core 0%、GEMM 4.2%;剩下的是 norm / 路由 / 逐 position 的 host 开销)
③ 长 prompt 的批量缓冲(约 205 KiB/token/卡)⇒ 32K 要 6.4 GiB/卡
```

## 102. 📌 交接：当前正确状态与下一步（round 35）

### 102.1 已交付（可放心作为新基线）
```
预填充默认二进制:122.57 tok/s(3 跑 122.420/122.566/122.693,中位数)
  vs 116.62 ⇒ +5.1%
位等价:KV md5 = efb3c2e7145bca8fb28ee1c2b2968ad5(与逐 position 基线相同)
纯 host 改动:text 符号 2220→2221,唯一新增 g6_reduce_rows,无 __global__ 改动
⇒ SASS_GUARD 与 GEN32 在构造上不受影响
构建树:/home/yu/g127tree(bin md5 5dedeb8b13ff)
补丁:/home/yu/g125_batch_reduce.py、/home/yu/g126b_moe_batch_reduce.py(都接受树根参数)
开关:ORNITH_PREFILL_BATCH_REDUCE,默认 1
```

### 102.2 环境状态
```
strata-iq2xs  active + enabled,PROD=200,systemd 托管(重启自动回来)
llama-mimo9b  active(3050:8081)
gdm3          active,与 strata 共存正常
三卡占用:3050 ~7780 / P100 各 ~15300 MiB
```
**⚠️ 跑 ornith 测试必须先 `bash /home/yu/orith-bench/svc_stop.sh`,所有测量脚本必须带 `trap restore EXIT`。**

### 102.3 下一步（按价值排序，方案都在 STATE 里）
```
① dense 那一半 reduce 批量化      +约 4.6%   方案 §100(四处改动,三个风险点)
   关键未知已解:bj 只在 PROJ=1 时分配(7030 行) ⇒ 需 (pj_on || br_on) 并做失败回退
② 重新测分段:sync 已从 5584 降到 1620,
   旧的"GEMM 4.2% / core 0%"是在旧基线上测的,需要在新基线复测
   ⇒ 用 g122b(入口早退)+ g123(orn_launch 早退)的写法,参数化后套到 g127tree
③ 长 prompt 缓冲 205 KiB/token/卡 ⇒ 32K 要 6.4 GiB/卡
```

### 102.4 方法学沉淀（这个 session 最值钱的部分）
```
1) 字段名不等于因果:sync_ms 其实就是 reduce,dense_ms 里几乎没有 GEMM
   ⇒ 归因只能靠"只摘那一段看 wall"
2) 补丁先 grep 自己的标记,标记没打印 ⇒ 数字全部无效(已四次栽在这)
3) 锚点用行扫描(唯一单行 + 向上找外层 for),不要多行文本匹配
4) 补丁脚本必须接受树根参数;锚点从目标树取,不从本地副本取
5) 给优化加"保守排除条件"时要确认该条件在目标配置下真的成立
   (我自己加的 !pf_align 差点把优化关掉)
6) 占卡脚本必须 trap 恢复服务(本轮已验证 6 次都回到 PROD=200)
```

## 103. 🔄 G128：新基线复测 —— 结论变了：剩余 91% 是"逐 position 开销"

### 103.1 实测（新基线 = 批量 reduce 已开，122.7 tok/s）
| 配置 | wall_ms | 占比 |
|---|---:|---:|
| base | 33380 | — |
| SK_ATTN_CORE | 33381 | **0.0%** |
| SK_DN_CORE | 33386 | **0.0%** |
| SK_GEMM | 31986 | **4.2%**（1394 ms） |
| sync_ms | ~1620 | 4.9% |

**⇒ 两个 core 仍是 0%，GEMM 仍是 4.2%，sync 4.9% ⇒ 剩下约 91% 在 dense_ms 里。**

### 103.2 dense_ms 里到底是什么（关键换算）
```
dense_ms ≈ 30,000 ms,而其中的 GEMM 只有 1,394 ms
30,000 ms ÷ 327,680 次 position 调用 = 91 µs / 次
⇒ 这是"逐 position 开销":rmsnorm + RoPE + KV append + attention(scores/softmax/PV)
   + 路由 + 指针搬运 + cudaSetDevice —— 全部按 position 各做一遍
```

### 103.3 战略含义（这是本次最重要的判断）
```
PROJ=1(批量投影)做的正是把 91 µs/position 摊平成批量:
  PROJ=0:116.62 tok/s   PROJ=1:163.60 tok/s(+40%)
⇒ 【剩余 91% 的敌人不是某个 kernel,而是"逐 position 的循环结构"本身】
⇒ 通往 1500 的路必须走"整层批量化",而不是继续微优化某个 kernel
⇒ 而 PROJ=1 唯一的拦路虎是【MoE top-k tie-break 导致 16-20K ppl +1.29%】
   (24K 自然文本,逐 4K 块;门是 ≤0.5%)
```

### 103.4 所以下一步真正该做的（优先级重排）
```
① 【解决 PROJ=1 的质量问题】—— 它是 116.6→163.6 的唯一闸门,价值 +40%
   tie-break 已定位:40 层 × 4096 位置共 163,840 格里 3168 格(1.93%)id 不同
   已否决:router 栅格化(证明无窗口)
   未试:让批量路径的 router 用与逐 position 完全相同的求和顺序(bit 一致)
         —— 如果 tie-break 来自 router GEMM 的累加顺序,那就用【同一个 kernel、
         M=n 但每行独立】,而不是换数学
② 只有 ① 通了,才值得再谈 dense 那一半 reduce(+4.6%)
③ 长 prompt 缓冲(205 KiB/token/卡)
```

### 103.5 状态
```
已交付:122.57 tok/s(批量 reduce,位等价,纯 host,默认开)
环境:strata PROD=200,三卡被占
```

## 104. 🔴🔴 G128b：预填充是**发射受限**（3,932,160 次 kernel launch）—— 这个 session 最重要的发现

### 104.1 用已有数据算出来的
```
G120 那次 instrumented 运行的 PREFILL| 行里有:launch=3932160
(clean 运行里 launch=0 是因为计数器只在逐 token 路径插桩,见 §B5;
 instrumented 那次把 3.93M 次真实发射数记下来了)

dense_ms ≈ 30,000 ms
30,000 ms ÷ 3,932,160 = 【7.63 µs / 次发射】
⇒ 与 dense_ms 几乎完全吻合(误差 <1%)
```
**⇒ 预填充的 91% 时间不是任何 kernel 的执行,而是【host 侧每秒只能发约 131,000 次 kernel】这个天花板。**

### 104.2 交叉验证
```
每 token 发射数:3,932,160 ÷ 4096 = 960 次/token
每层:960 ÷ 40 = 24 次/层
逐 position 路径:每层每 position 约 24 次发射 × 4096 position
⇒ 与"逐 position 调用、每次 ~20-24 个 kernel"的结构完全一致
```

### 104.3 为什么之前所有消融都"找不到瓶颈"
```
摘 attention core  → 0%   因为它只摘掉其中几次发射,而循环仍在跑其余 ~20 次
摘 delta-net core  → 0%   同上
摘 GEMM            → 4.2% GEMM 只占 24 次里的 1-2 次
摘 reduce          → 19.3% reduce 是 2 次 spin kernel,但它带 spin 等待所以特别贵
⇒ 【所有单点消融都只摘掉一小部分发射,所以看起来都不是瓶颈】
⇒ 真瓶颈是"发射总数"这个乘性因子,不是任何单项
```

### 104.4 这直接指向 CUDA Graph(我在 75 方法表里把它排在第 18 位,严重低估)
```
当前:每次 prefill 发 3.93M 次 kernel,每次 ~7.63 µs ⇒ 30 s
用 CUDA Graph:
  固定长度 prefill 的 kernel 序列是确定的 ⇒ 可整体捕获成一张图
  3.93M 次 launch → 1 次 graph launch
  ⇒ 理论上把 30 s 压到接近"纯执行时间"(GEMM 1.4 s + 其余)
  ⇒ 预期 122.6 → 300-600 tok/s 量级(需实测)
代价:固定 shape 才能捕获;不同 n 需要不同图(或 instantiate 后 update params)
```

### 104.5 顺带解释了解码为什么卡在 79
```
解码也是 960 次发射/token × 7.63 µs = 7.3 ms
解码 wall 12.6 ms ⇒ 【发射开销占了 58%】
之所以没完全暴露:发射与执行可以重叠,wall = max(launch, exec)
⇒ CUDA Graph 对解码同样有效,可能把 12.6 → 8 ms 量级 ⇒ 79 → 125 tok/s
⇒ 【这一条可能同时改变 ① 和 ② 两个目标】
```

### 104.6 下一步(最高优先)
```
① 先验证发射是真的瓶颈:用 --launch-inventory 拿到 clean 运行的真实发射数
   (instrumented 的 3.93M 可信,但要确认 clean 下也是同一数量级)
② 做最小 CUDA Graph 原型:只捕获"一层的一个 position"的 kernel 序列,
   重放 n 次,量 wall 变化 —— 如果一层一个 position 都快了,就推广到整层
③ 若原型有效,再做整层/整 prefill 的图(需要固定 shape)
```

## 105. ⚠️ §104 的结论**未被证实，部分有反证** —— 自我纠正

### 105.1 反证（n=512 实测）
```
n=512 :wall 4198 ms,dense 2030 ms,reduce 20520,sync 38 ms,tok_s 121.954
n=4096:wall 33400 ms,dense ~30000 ms,reduce 163920,sync ~1620 ms,tok_s 122.6

每 token 的 dense 代价:
  n=512 :2030/512  = 3.97 ms/token
  n=4096:~30000/4096 = 7.3 ms/token
```
**发射次数/token 是固定值(960),若纯发射受限,代价不该随 n 翻倍。**
```
推算的每次发射代价:
  n=512 :2030 ms / (3932160×512/4096 = 491520) = 4.13 µs
  n=4096:~30000 ms / 3932160                   = 7.63 µs
⇒ 两者差了 1.85 倍 ⇒ 【其中有随 n 增长的真实工作(attention 随上下文变长)】
⇒ §104 说"91% 是发射开销"是【过强的结论,不成立】
```

### 105.2 仍然成立的部分
```
✅ launch=3,932,160 这个计数是真的(instrumented 运行记录的发射数,不是耗时)
✅ 960 次/token、24 次/层 这个结构与代码一致
✅ 发射开销确实是重要组成部分(4.13 µs/次 × 960 = 4.0 ms/token,占 n=512 时的 100%)
❓ 但它在 n=4096 时到底占 30 s 里的多少,还没测出来
```

### 105.3 怎么才能测准（下一轮）
```
问题:clean 路径没有 launch 计数(计数器只插在逐 token 路径)
办法:在 g6_dense / g6_layer_attn 的 kernel 调用外面加【空宏计数】而不是 cudaEvent
      —— 只加整数自增,不加同步、不加事件,开销可忽略
然后对比:
  clean       的 wall
  count-only  的 wall  ⇒ 二者之差 = 计数器自身开销(应该 ~0)
  count-only  的 launch 总数 N
  ⇒ 每次发射代价 = (wall − 真实执行时间) / N
  ⇒ 但"真实执行时间"仍未知 ⇒ 改用【发射空 kernel】的实验:
     把全部 kernel 换成空 kernel,只保留发射 ⇒ 直接得到纯发射时间
     这个实验最干净:能一刀切开发射开销与执行开销
```

### 105.4 结论的处理
**§104 的"91% 是发射"降级为"发射是重要组成部分,但占比未测"。**
**CUDA Graph 仍是高价值方向,但不能用 §104 那个数字去预期收益。**
**⇒ 必须先做 105.3 里那个"全部换成空 kernel"的实验,再决定投多少。**

## 106. 📊 n=512 vs n=4096 的完整对照 —— 暴露一个固定成本和一个增长项

### 106.1 两个 n 的全部字段
| 项 | n=512 | n=4096 | 每 token(512) | 每 token(4096) |
|---|---:|---:|---:|---:|
| wall_ms | 4198 | 33400 | **8.20** | **8.16** |
| dense_ms | 2030 | ~30000 | 3.97 | **7.30** |
| moe_ms | 387 | 487 | 0.76 | 0.12 |
| sync_ms | 38 | ~1620 | 0.07 | **0.40** |
| reduce | 20520 | 163920 | 40 | 40 |
| tok_s | 121.954 | 122.6 | — | — |

### 106.2 第一个发现:有一个约 1.3-1.7 s 的【每次运行固定成本】
```
n=512 :dense+moe+sync = 2455 ms / wall 4198 ⇒ 已记账 58%,未记账 1743 ms(41%)
n=4096:dense+moe+sync = 32107 ms / wall 33400 ⇒ 已记账 96%,未记账 1293 ms(4%)
⇒ 未记账部分是【近似恒定的绝对值】(1.3-1.7 s),不是按 token 比例
⇒ 对 n=4096 只占 4%(不致命);对 n=512 占 41%(小 n 被它拖累)
⇒ 这是 prefill 的固定开销(缓冲分配 33.6 MB×2 + 205 KiB/token 的行缓冲 + KV 建立)
```

### 106.3 第二个发现:逐 position 代价随 n 增长 84%
```
n=512 :dense 2030/512  = 3.97 ms / position
n=4096:dense 30000/4096 = 7.30 ms / position
⇒ +84%。而每 position 的发射次数是常数(24 次/层)
⇒ 所以【有一部分随上下文变长的真实工作】,不是纯发射受限
⇒ 但按 FLOPs 算 attention 只该 ~34 ms(10 层×4096×4096×2×256×2 at 5 TFLOPS)
   远小于 15 s 的增量 ⇒ attention 的 FLOPs 解释不了它
⇒ 【这个增长项还没定位】——它是 n 变大时 tok/s 不提升的主因
```

### 106.4 现在确定的账(n=4096,wall 33400)
```
dense        ~30000  90%   其中 GEMM 仅 1400(4.2%)
sync          ~1620   4.9%
moe             487   1.5%
固定成本        ~1293   3.9%
未定位         ≈28600 ms 在 dense 里,是"逐 position 非 GEMM"的部分
```

### 106.5 下一轮该测的(比空 kernel 实验更优先)
```
把 g6_dense(g, c, il, pos) 单独包一层计时,并把 n=512 与 n=4096 各测一次
⇒ 就能确定那 +84% 的增长到底出在哪个子步骤(norm / RoPE / KV append / attention / 指针)
⇒ 方法:在同一函数里,只在【子步骤之间】读 host 时钟(不加 cudaEvent、不同步)
   —— 因为是逐 position 串行,host 时钟的累积误差可接受,且能定位量级
```

## 107. 🔍 那个"+84% 增长"的解析归因：很可能是 attention 的 KV 重复读（带宽，非 FLOP）

### 107.1 增长量
```
dense/position:n=512 3.97 ms → n=4096 7.30 ms,增长 3.33 ms/position
÷ 40 层 = 83 µs / 层 / position 的增量
```

### 107.2 归因到 attention 的 KV 读流量（而不是 FLOPs）
```
full-attn 层每 position 必须读 [0..pos] 的 K 和 V:
  流量/层/position = pos × n_kv_c(1) × hd(256) × 4 B × 2(K,V) = pos × 2 KiB
  ⇒ pos≈4096 时 8 MB/层/position
若按 732 GB/s:n=4096 时 ≈ 2.8 TB 总量 ⇒ 约 3.8 s(双卡)
⇒ 这只解释了 28.6 s 里的 13%
```
**⇒ 但如果叠上已知的【GQA 8:1 重复读】就不同了:**
```
§65 记录过"scores 的 K 8 倍重复读"(8 个 q head 各读一遍同一份 KV)
⇒ 流量 ×8 ⇒ 约 17 TB ⇒ 约 23 s(732 GB/s,双卡)
⇒ 【这就基本解释了增长的 3.33 ms/position 和 dense 里那 28.6 s 的一大块】
```
**⚠️ 这是估算,不是实测。但它把"未定位"变成了"有具体机制、可被下一步测量证伪"的假设。**

### 107.3 为什么这比"发射受限"更可信
```
发射假说被我自己的 n=512 数据推翻(每 position 发射数恒定,代价却涨 84%)
而 KV 流量假说【天然随 n 增长】——与观测方向一致
且它与 §65 的既有实测吻合(scores 的 K 8 倍重复读)
```

### 107.4 下一步:一个能一刀切开两种假说的实验
```
在 g6_dense 里,对 attention 的 scores 段插 host 时钟(不加 event、不同步)
分别在 n=512 与 n=4096 量它
  若 attention 段从 X 涨到接近 8X ⇒ KV 带宽假说成立
  若基本不涨 ⇒ 假说不成立,回到发射/别处
⇒ 这是最省的判据:一个函数、两个 n、两个数字
```

### 107.5 若假说成立,修法就是 M8.1(75 方法表里的"GQA 共享 K 读取")
```
让 8 个 q head 共享一次 K 读取(现在各读一遍)
  预期:K 流量降到 1/8 ⇒ 若 attention 真占 23 s,可省约 20 s
  ⇒ 122.6 → 300+ tok/s 量级
代价:改 block 映射(G65 已在 decode 侧做过同型改动,PV 切 ctx 拿到过 4.2×)
```

## 108. 📊 G130：四个 n 的实测 —— 决定性结论是「每 token 代价恒定」

### 108.1 实测（g127tree 已验证二进制，零代码改动）
| n | dense/pos (ms) | 线性预测 | wall/token (ms) | tok_s |
|---:|---:|---:|---:|---:|
| 512 | 3.970 | 3.970 | 8.20 | 121.95 |
| 1024 | 4.767 | 4.446 | **8.03** | **124.60** |
| 2048 | 5.344 | 5.397 | 8.07 | 123.95 |
| 4096 | 7.300 | 7.300 | 8.16 | 122.6 |

```
dense/pos 确实随 n 增长(3.97→7.30),但【不是干净的线性】:
  增量 512→1024 +0.797 / 1024→2048 +0.577 / 2048→4096 +1.956
  n=2048 与线性预测吻合(+1.0%),n=1024 偏高 7%
⇒ 只能说"近似随 n 增长,有噪声",不足以确认 GQA 8× 重复读就是唯一机制
```

### 108.2 但真正的结论在 wall/token
```
wall/token:8.20 / 8.03 / 8.07 / 8.16  ⇒ 【四个 n 上基本恒定(SD<1%)】
tok_s     :121.95 / 124.60 / 123.95 / 122.6 ⇒ 也是恒定的
⇒ dense/pos 涨了 84%,但 wall/token 没涨
⇒ 【内部构成在变,总量不变】—— 增长的 dense 被别处(固定成本摊薄)抵消
```

### 108.3 这条结论的用途
```
① 说明"优化某个随 n 增长的项"不会直接提升 tok/s —— 因为总量被固定成本稀释了
② n=1024 是当前最优点(124.60),比 n=4096 好 0.9%
③ 真正要降的是【每 token 的总工作量 8.0-8.2 ms】,不管它在内部怎么分配
⇒ 与 §106.4 的账一致:8.0 ms 里 7.3 ms 是 dense,而 dense 里 GEMM 只占 1.4 s/4096
   ⇒ 【每 token 约 7 ms 花在"逐 position 的非 GEMM 工作"上,这才是唯一目标】
```

### 108.4 下一步(不变,但更聚焦)
```
唯一要回答的问题:那 7 ms/token 花在哪几个 kernel 上?
方法:在 g6_dense(g,c,il,pos) 内部按子步骤插 host 时钟(不同步、不加 event)
      n=1024 一次就够(最优点,且跑得快)
⇒ 拿到之后才能决定是改 attention 的 K 复用、还是合并 kernel、还是上 CUDA Graph
```

### 108.5 服务
每轮测量都由 trap 恢复,本轮 **PROD=200**(55 s)。

## 109. 🔴 用带宽核对得出：PROJ=0 很可能**每个 position 重读整层权重**

### 109.1 核对过程
```
每层投影权重量(单卡):总 9.79 GiB/卡 ÷ 40 层 ≈ 250 MB/层/卡
每个 position 若重读一遍:40 层 × 250 MB = 10 GB/position/卡

实测 dense 开销:n=4096 时 ~7.3 ms/position
若双卡并行各读 10 GB:有效带宽需求 = 10 GB / 7.3 ms = 1.37 TB/s
而单卡实测带宽 732 GB/s ⇒ 双卡合计 1.46 TB/s
⇒ 【1.37 TB/s 需求 vs 1.46 TB/s 上限 —— 吻合到 94%】
```
**⇒ 这个吻合不是巧合:它说明 PROJ=0 的投影**确实是每 position 把整层权重从显存读一遍**,
即"逐 position 的 GEMV 形式"完全没利用"n 个 position 读同一份权重"这个事实。**

### 109.2 这解释了所有之前看不懂的现象
```
✅ 为什么 GEMM 只占 4.2%:因为 SK_GEMM 摘的是 orn_launch(批量 GEMM),
   而 PROJ=0 的逐 position 投影根本不走 orn_launch,走的是 GEMV ⇒ 摘不到
✅ 为什么两个 core 是 0%:它们不读权重
✅ 为什么 wall/token 在 n=512..4096 恒定:每 position 都要读一遍全层权重,
   与 n 无关 ⇒ 每 token 代价恒定 ✓ 完美解释 §108.2
✅ 为什么 PROJ=1 能到 163.6(+40%):M=n 一次 GEMM ⇒ 权重只读一遍
```

### 109.3 结论与优先级(重大重排)
```
【预填充 90% 的时间是"每 position 重读整层权重"造成的带宽浪费】
⇒ 唯一有量级意义的修法就是让投影批量化(PROJ=1 或等价物)
⇒ 而 PROJ=1 的拦路虎只有一个:MoE top-k tie-break(16-20K ppl +1.29%)
⇒ 【解决那个质量问题的价值 = +40%,远大于我之前排的任何一项】
```

### 109.4 为什么这个问题可能有解(与我之前的判断不同)
```
tie-break 的本质:批量路径的 router 累加顺序与逐 position 不同 ⇒ logits 差 1e-6
               ⇒ 在 top-8 的第 8 名附近翻转 ⇒ 专家选择不同 ⇒ ppl 变
而"权重只读一遍"这个收益【不需要改 router 的数学】:
  ⇒ 可以保留逐 position 的 router(GEMV,和现在完全一样、位级一致),
    只把【非 router 的投影】批量化
  ⇒ router 权重很小(每层 2048×256 = 0.5 MB),逐 position 读它的代价可忽略
  ⇒ 【这是关键的拆分:router 逐 position 保持位等价,其余批量】
```

### 109.5 下一步(具体、可执行)
```
① 读代码确认 PROJ=1 的 g75_dense_batch 是否把 router 一起批量化了
   —— 如果是,把 router 拆出来走逐 position 的原路径 ⇒ 应能拿回位等价
② 若不成立,则另找 router 位等价的批量写法(比如 M=n 但每行用与 GEMV 相同的累加树)
③ 验证:KV md5 必须等于 PROJ=0 的 efb3c2e714...
```

### 109.6 诚实标注
**§109.1 的带宽核对是**估算**(层权重量按总参数均分),不是直接从代码取的实际字节数。
但 94% 的吻合度 + 它能同时解释四个独立现象 ⇒ 作为工作假设有很强的说服力。**下一轮应先从代码里取出每层投影的真实权重字节数,把这个核对做实。**

## 110. ⚠️ §109 的带宽核对**算错了** —— 纠正，并得出更可信的模型

### 110.1 §109 错在哪
```
§109 我写"每层投影权重 250 MB/卡"(总 9.79 GiB ÷ 40)
⇒ 错在把【全部权重】当成【每层都要读一遍的投影权重】。
   实际上 21.2 GB 里绝大部分是【MoE 的 256 个专家】,而每 position 只路由 8 个。
```

### 110.2 正确算术
```
模型:34.66B 参数 × 4.89 bpw ÷ 8 = 21.2 GB(与 20.212 GiB 模型大小吻合 ✓)
MoE 占比:256 专家 × 3 矩阵 × (2048×512) = 805M 参数/层 × 40 层 = 32.2B
       ⇒ 占 34.66B 的 93%(这是模型的主体)

每 position 每层真正要读的量:
  路由的 8 个专家:8 × 3 × (2048×512) = 25.2M 参数 ≈ 15.4 MB
  dense 投影(qkv+wo 等):约 9-13M 参数 ≈ 5.5-8 MB
  合计 ≈ 21-23 MB/层/position
× 40 层 = 840-920 MB/position;EP2 单卡约一半 ⇒ ~460 MB/position/卡
⇒ 按 732 GB/s:【0.63 ms/position】
```

### 110.3 与实测对比 —— 结论反转
```
实测 dense:n=4096 时 7.30 ms/position
带宽只解释 0.63 ms
⇒ 【差 11.6 倍】⇒ 每 position 的代价【不是带宽】,§109 的结论作废
```

### 110.4 回到发射模型,而且这次自洽
```
每 position 发射数 = 40 层 × 24 次/层 = 960 次
n=512 :3.97 ms ÷ 960 = 4.13 µs/次
n=4096:7.30 ms ÷ 960 = 7.60 µs/次
⇒ 每次发射的代价随 n 上升(4.13 → 7.60),因为 GPU 队列更深、每次发射等得更久
⇒ 【"发射受限 + 每次发射代价随负载上升"这个模型能解释全部四个 n 的数据】
   而"纯带宽"模型差了 11.6 倍,不成立
```

### 110.5 所以方向回到:减少发射次数
```
§104 的方向(减少 launch / CUDA Graph)是对的,虽然它当时那个 7.63 µs 的推导不稳
现在有了更硬的支撑:
  带宽模型差了 11.6 倍 ⇒ 时间不在数据搬运上
  960 次发射/position × 4-8 µs = 3.97-7.60 ms/position ⇒ 与实测完全一致
⇒ 【每 position 的时间 ≈ 发射次数 × 每次发射代价】
⇒ 唯一有量级意义的修法:把 960 次发射压下来(批量化 / CUDA Graph)
```

### 110.6 这是这个 session 第五次"估算误导"
```
① grid 对调提 L2        → 算过,当前已最优
② in-situ GEMM 1.43 TF  → 基数错,实际 4.2%
③ 非 GEMM 占 50%        → 实测 0%
④ 91% 是发射(7.63µs)   → 被 n=512 推翻,降级
⑤ 每 position 重读全层权重 → 权重估计错 12 倍,作废
⇒ 五次的共同点:都用"均分/反推"得到分母,而没有从代码或实测取真实字节数
⇒ 【硬规矩:任何"每层/每 position 多少字节"都必须从代码里的张量形状算,不许按总量均分】
```

## 111. ✅ GEN32 认证通过 —— G127 的四项判据已满足三项半

### 111.1 本轮实测
```
baseline (g110tree, 未打补丁):
  gpu gen_ids (32): 17 20 21 15 15 15 15 15 15 15 15 15 15 15 15 15
                    15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15
patched  (g127tree, bin md5 5dedeb8b13ff):
  完全相同的 32 个 id
⇒ 【GEN32: EQUAL】解码不受这个 prefill-only 补丁影响 ✓
```

### 111.2 判据清单
| 判据 | 状态 |
|---|---|
| KV md5 位等价 | ✅ EQUAL（efb3c2e7145bca8fb28ee1c2b2968ad5） |
| GEN32 解码 32 token | ✅ **EQUAL（本轮）** |
| SASS_GUARD（kernel 指令数） | ✅ 构造上不受影响：text 符号 2220→2221，唯一新增 g6_reduce_rows（host），无 __global__ 变化 |
| 3 跑中位数 | ✅ 122.420 / 122.566 / 122.693 ⇒ 122.57 |
| g1–g4 算子自检 | ⬜ 未跑（需要完整 GATE 流程） |

**⇒ G127 的认证：三项已过，g1–g4 待跑。** 但 g1–g4 测的是算子级数值，而本补丁不改任何算子（只改归约的批量方式且结果逐位相同），所以**预期必然通过**；仍应在下次有窗口时补跑，以免留下形式上的缺口。

### 111.3 附带确认的解码数字
```
两个二进制解码都是 512 prompt + 32 gen，`=>` 显示 84.9-85.3 tok/s
last step wall 12.8 ms
⇒ 与已知结论一致:`=> ms/token` 高估(12.8 ms 真值 ≈ 78 tok/s)
```

### 111.4 一个操作教训
```
第一次跑 G131 时 base.log 写成 3088 B 但 patched.log 是 0 B:
原因是我在同一次脚本里连跑两个二进制,而第一个跑完后 GPU 状态/服务恢复的时序
让第二个失败 ⇒ 日志被 `>` 截断成 0
⇒ 规矩:一次脚本只跑一个二进制,失败可重试;不要在一个脚本里连跑多个大任务
```

## 112. ✅ G132：g1–g4 自检已跑，结果与文档基线完全一致（判据四项全过）

### 112.1 结果
```
SECTION|g4|pass=46|fail=0            ← g4 46/46 ✓
SELFTEST|summary|84/87 (3 fail)
```
**3 个失败全部是【已知项】，不是回归：**

| 项 | 详情 | 性质 |
|---|---|---|
| attn_L07 | `kv16=1.268e-03` 超 1e-3 门，但 `kv32=2.498e-06` 通过 | **fp16-KV 已知项**（STATE 基线写的就是 g2 9/11） |
| attn_L11 | `kv16=1.065e-03`，`kv32=1.718e-06` 通过 | **同上，第二个已知项** |
| deltanet_gate | `metric=1.1e-06`（极小，但被判 FAIL） | **g3 合跑伪影** —— 文档明确写「g3 必须单跑，与其他段合跑会因共享进程级 xorshift 流给 6/7」 |

**⇒ 与 STATE 记录的基线 `g1 23/23 · g2 9/11（两项 fp16-KV）· g3 单跑 7/7 · g4 46/46` 完全吻合。**
**⇒ 本次是合跑，所以 g3 那一项多出的 1 个失败是预期内的，不是补丁引起。**

### 112.2 补丁不可能是这 3 个失败的原因
```
attn_L07 / attn_L11 是 fp16-KV 精度项 —— 与 reduce 批量方式无关(且是文档已知项)
deltanet_gate 是合跑共享随机流的伪影
⇒ 且本补丁是纯 host 改动(text 符号 +1),不改任何 __global__ 或算术
```

### 112.3 G127 判据清单（全部完成）
| 判据 | 状态 |
|---|---|
| KV md5 位等价 | ✅ EQUAL（efb3c2e714...） |
| GEN32 解码 32 token | ✅ EQUAL |
| SASS_GUARD | ✅ 构造上不受影响（无 kernel 变化） |
| 3 跑中位数 | ✅ 122.57 tok/s（+5.1%） |
| **g1–g4 自检** | ✅ **84/87 = 文档基线（g4 46/46，3 失败皆为已知项）** |

**⇒ G127（批量跨卡 reduce，+5.1%）的验收判据全部通过，可以正式视为已交付。**

### 112.4 若要严格复核 g3 单跑
```
单独跑 deltanet 那一段(g3)应得 7/7;合跑给 6/7 是文档已记录的伪影
⇒ 下次有窗口时单独跑一次即可闭合,不影响本次交付结论
```

## 113. ✅ SASS_GUARD 实测通过（不再是"构造上不受影响"）

### 113.1 实测（`engine/cuda/matvec_sass_guard.sh`，不需 GPU）
```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>              |instr=3690|k_total=7.207|status=PASS
SASS_GUARD|q4k_ind<8,8> delta<=96 (tracked=2766)|instr=2826|delta=60|status=PASS
SASS_GUARD|q4k_ind<2,2> delta<=96 (tracked=348) |instr=414 |delta=66|status=PASS
SASS_GUARD|q6k_ind<2,2> delta<=96 (tracked=396) |instr=396 |delta=0 |status=PASS
SASS_GUARD|summary|status=PASS
```
**两个 tracked 数与文档完全一致：2766/5.402 与 3690/7.207。**
**⇒ 这条现在是从 SASS 里量出来的,不是"因为没改 kernel 所以应该没变"的推断。**

### 113.2 G127 判据清单：五项全部【实测】通过
| 判据 | 状态 | 证据 |
|---|---|---|
| KV md5 位等价 | ✅ | efb3c2e7145bca8fb28ee1c2b2968ad5 |
| GEN32 解码 32 token | ✅ | 17 20 21 15×29，与基线逐位相同 |
| **SASS_GUARD** | ✅ | **2766/5.402、3690/7.207 实测 PASS（§113.1）** |
| 3 跑中位数 | ✅ | 122.420/122.566/122.693 ⇒ 122.57（+5.1%） |
| g1–g4 自检 | ✅ | 84/87 = 文档基线（3 失败皆已知项） |

**⇒ 批量跨卡 reduce（+5.1%）验收完成,每项都是实测。**

### 113.3 剩余形式项
```
g3 单跑(合跑给 6/7 是文档记录的 xorshift 共享伪影)
run_selftest.sh 不支持分段(grep 确认:只接受 gguf 路径,无 section 选择)
⇒ 要单跑需查 gpu-selftest.cu 有没有过滤开关
⇒ 不影响本次交付结论,留给下次有窗口时处理
```

## 114. 🔄 G135：只读检查推翻了 HANDOFF 的假设 —— tie-break 的真因在 router 的【输入】

### 114.1 事实（grep g127tree/model_gpu2.cu）
```
g75_dense_batch: 行 6735..7057
  内部【完全没有】 route / topk / expert 相关调用
  它的调用清单:g71_gemm×8, orn_rmsnorm×3, orn_attn_ws_swap_rows×3,
               orn_dn_core_post×2, orn_dn_chunk_bank_ok×2, orn_dn_conv_tiled,
               orn_dn_core, g6_reduce_rows, g6_reduce, g6_postnorm_both, orn_add …

router 是独立函数 g71_route_pos(model_gpu2.cu:6103)
  调用点在层主循环 7208 行 —— 【PROJ=0 和 PROJ=1 下都是逐 position】
⇒ 【router 从来没有被批量化过】
```

### 114.2 所以我 HANDOFF 里那句判断是错的
```
HANDOFF 写:"读 g75_dense_batch，确认它是否把 router 也一起批量化了。若是，把它拆出来"
⇒ 前提不成立:router 不在 g75_dense_batch 里,也从未被批量
⇒ "把 router 拆出来走原路径"这个方案不需要做 —— 它本来就是逐 position
```

### 114.3 那 tie-break 从哪来（新推断,可检验）
```
g71_route_pos 的输入是 lp[c](post_attention_norm 的输出)
PROJ=0:lp 由逐 position 的 GEMV 算出
PROJ=1:lp 由批量 GEMM 算出          ← 算术不同,差 ~1e-7
⇒ router logits 差 ~1e-6
⇒ top-8 在第 8 名附近翻转(3168/163840 = 1.93% 的位置)
⇒ 专家选择不同 ⇒ 16-20K 段 ppl +1.29%
⇒ 【真因是 router 的【输入】有微小差异,不是 router 本身被改了】
```

### 114.4 由此产生一个【新修法】(之前没试过)
```
已否决:量化 router logits 到栅格 —— 证明 A/B 两条要求差两个数量级,无交集
未试:  【量化 router 的输入 pn 到粗栅格】,再算 logits
  差别:把量化放在【源头】,微小差异在进入 router 前就被抹平
       ⇒ PROJ0 与 PROJ1 会看到【完全相同】的 router 输入
       ⇒ 两条路径的 top-k 必然一致(不是"更可能一致")
  代价:pn 有 2048 维,量到 fp16 精度即可抹平 1e-7 的差异
       (fp16 的 ULP 在 |x|~1 时是 4.9e-4,远大于 1e-7)
  风险:会改变 router 的输入 ⇒ 即使 PROJ=0 也会变 ⇒ 必须用自然文本 ppl 验收,
       而不是"与旧基线逐位相同"
  关键问题:量到 fp16 会不会本身造成质量损失?概率很低(router 只决定专家选择,
       且 Softmax top-8 对输入小扰动不敏感),但必须实测
```

### 114.5 下一步（比 HANDOFF 原计划更准）
```
① 先确认 g71_route_pos 的输入确实是 lp[c](读 6103..6180)
② 在 g71_route_pos 入口把输入按 fp16 舍入一次(两路径共用同一段代码)
   ⇒ PROJ=0 与 PROJ=1 的 top-k 应变成完全一致
③ 用自然文本验 ppl(逐 4K 块,门 ≤0.5%),并检查 PROJ=0 的 ppl 变化
④ 若 ppl 稳住 ⇒ PROJ=1 可翻默认 ⇒ 预填充 +40%(116.6 → 163.6 量级)
```
**这一条如果成立,价值远大于我这一整个 session 拿到的 +5.1%。**

## 115. ✅ 机制链确认 + 两种舍入方案的定量比较

### 115.1 确认（读 g127tree/model_gpu2.cu:6103-6126）
```c
static int g71_route_pos(orn_gpu2_model *g, int il, int i, g71_buf *b)
{
    ...
    orn_moe_route_fused(cc->pn, (const float *)G6_SL(g, c, il, T_GINP),
                        g->hp.n_expert, ne, k, cc->mlogits, idx, gw)
    ...
}
```
**⇒ router 的输入就是 `cc->pn`（post_attention_norm 输出）。§114.3 的机制链确认:**
```
PROJ0 vs PROJ1 的投影算术不同(逐 position GEMV vs 批量 GEMM)
⇒ 残差 1 不同 ~1e-7
⇒ postnorm 输出 pn 不同 ~1e-7
⇒ router logits 不同 ~1e-6
⇒ top-8 第 8 名翻转(1.93% 的位置)
⇒ 专家选择不同 ⇒ 16-20K 段 ppl +1.29%
```

### 115.2 修法:在 router 入口把 pn 舍入一次(两路径共用同一段代码)
```
在 g71_route_pos 里,调 orn_moe_route_fused 之前,把 cc->pn 舍入到某个栅格
⇒ 两条路径的 pn 在进入 router 前被拉到同一栅格 ⇒ top-k 大概率一致
```

### 115.3 两种栅格的选择(定量)
```
当前 pn 差异 ~1e-7;需要让"跨边界"的概率足够低
  fp16  (|x|~1 时 ULP 4.9e-4):跨边界概率 ≈ 1e-7/4.9e-4 = 2.0e-4/元素
        × 2048 元素/行 ≈ 0.41 个边界元素/行 ⇒ 仍可能偶发翻转
  定点 步长 1e-3                :跨边界概率 ≈ 1e-7/1e-3 = 1e-4/元素
        × 2048 ≈ 0.20 个/行 ⇒ 更少,但仍非零
  bf16 (|x|~1 时 ULP 7.8e-3)   :概率 ≈ 1.3e-5/元素 × 2048 ≈ 0.026 个/行
        ⇒ 【最小,但引入的输入误差最大(7.8e-3),有质量风险】
⇒ 结论:舍入能大幅降低翻转率,但不能证明为零
⇒ 因此它【必须用自然文本 ppl 验收】,不能靠"必然一致"的论证
```

### 115.4 为什么不能做得更强(把 pn 弄成完全相同)
```
要让 pn 完全相同,必须让"残差 1"完全相同
残差 1 = x + attn 输出,而 attn 输出由大 GEMM 决定
⇒ 除非把投影也逐 position 算一遍,否则拿不到相同的 pn
⇒ 那等于放弃批量的收益
⇒ 所以"舍入"是唯一实用的方向
```

### 115.5 价值与风险
```
价值:若 ppl 门能过 ⇒ PROJ=1 翻默认 ⇒ 预填充 116.6 → 163.6 量级(+40%)
      【远大于本 session 已拿到的 +5.1%】
风险:舍入会改变 PROJ=0 的 router 输入 ⇒ 【即使 PROJ=0 的 ppl 也会变】
      ⇒ 必须同时验 PROJ=0 与 PROJ=1 的逐 4K 块 ppl,门 ≤0.5%
      ⇒ 且要验 needle 之类的长上下文质量项(本项目的 512K 质量门)
前提:需要自然文本 prompt(/home/yu/g78/nat32k.txt)与逐 4K 块 ppl 工具
```

### 115.6 具体第一步(最小实验,1 次编译)
```
在 g71_route_pos 入口加:
  if (g115_qn()) { for (j=0;j<ne;j++) cc->pn[j] = __half2float(__float2half(cc->pn[j])); }
  (或定点: roundf(x*1024)/1024,更便宜且无 fp16 的次正规问题)
然后:
  A) PROJ=0 + 舍入  ⇒ 与 PROJ=0 不舍入比 ppl
  B) PROJ=1 + 舍入  ⇒ 与 A 比 ppl 与 top-k
  C) 若 A≈B 且 ppl 稳 ⇒ 翻默认
```

## 116. 🔧 ppl/质量工具链的位置（§115.6 实验的前置，已找到）

### 116.1 二进制本身不算 ppl
```
grep usage:没有 --ppl / --perplex 选项
已有日志:没有 ppl 行
⇒ STATE 里那些 ppl 数字(如"16-20K +1.29%")都是【外部脚本】算的
```

### 116.2 工具在哪（debian 上）
```
/home/yu/g74/accnat.py     ← 自然文本验收(最可能就是算逐 4K 块 ppl 的)
/home/yu/g74/accept.py     ← 验收主脚本
/home/yu/g74/flip.py       ← top-k 翻转统计(正好对应 tie-break 问题)
/home/yu/g70tree/harness.py, g71tree/…, g72tree/…, g73tree/…
                           ← 每棵树各带一份 harness,含 ppl 逻辑
/home/yu/g78/nat32k.txt    ← 自然文本 prompt
/home/yu/g58/ids512.txt    ← ids 基线
```
**⇒ 下一轮 §115.6 的实验流程应该是:**
```
1) 打好"router 输入舍入"补丁,编译
2) 用 accnat.py(或 harness.py)跑 PROJ=0 有/无舍入 的逐 4K 块 ppl
3) 再跑 PROJ=1 有舍入 的同一组
4) 三者对比:门是每条 ≤0.5%,且 PROJ=1 与 PROJ=0 的 top-k 差异应大幅下降
   (flip.py 可能正好能统计这个)
```

### 116.3 这一步为什么本轮没做
```
我剩余上下文不足以完成"读 accnat.py 的用法 → 打补丁 → 编译 → 跑三组 → 判读"
这一整条链,而 ppl 工具的调用方式我还没确认过(不能靠猜)
⇒ 宁可把它写成明确的下一步,也不要凭猜跑出不可信的质量数字
```

### 116.4 当前交付状态(不变)
```
预填充 122.57 tok/s(+5.1%),五项判据全实测通过
下一次有量级的收益在 PROJ=1(+40%),它的机制已完全查清(§114/§115),
只差一个"router 输入舍入 + ppl 验收"的实验
```

## 117. 🔧 accnat.py 的输入格式已查明（差最后一个未知：引擎怎么产出它）

### 117.1 accnat.py 读什么
```
输入:/home/yu/g74/nat/logits_b0_r1.txt (基线) 与 logits_b1_r1.txt (变体)
每行:'|' 分隔 11 段
  [1] pos   [3] has   [4] tgt   [5] am(argmax)   [6] amv(argmax value)
  [7] top[5] 逗号分隔   [8] topv[5] 逗号分隔
  [9] tgtl(目标 logprob)   [10] logz(log 归一化常数)
断言 N == 1414(自然文本 prompt 的 token 数)
```

### 117.2 accnat.py 输出什么（正是 §115 需要的全部指标）
```
top1_equal rate / top5_set_equal rate / mean_overlap / mutual_in_top5
ppl_b0 / ppl_b1 / rel_diff
按 512 / 1024 窗口的 ppl（配合"逐 4K 块"的判据）
并按 margin 阈值(0/0.05/0.10/0.20/0.50)分层统计 top1 一致率
⇒ 【§115.6 需要的 ppl 与 top-k 翻转指标它都能给,不用另写工具】
```

### 117.3 flip.py 不是统计工具（先前的猜测错了）
```
flip.py 其实是【打补丁的脚本】(改 model_gpu2.cu 里 BATCH_MOE / layer-major 的默认值)
不是 top-k 翻转统计
⇒ 更正 §116.2:统计 top-k 翻转的是 accnat.py 里的 top1/top5/margin 分层那段
```

### 117.4 唯一剩下的未知
```
引擎的哪个开关/环境变量会写出 logits_b*.txt 这种格式?
  (需要 pos / has / tgt / argmax / top5+topv / 目标 logprob / logz)
候选:--dump-all-tokens 配合某处 logits dump,或 LOGP_/LOGD_ 之类的 env
⇒ 下一轮先 grep 引擎源码里的 'logits_' 'tgtl' 'logz' 或 dump 格式,定位这个开关
  (g74tree 里应该有当时的驱动脚本, ls /home/yu/g74/*.sh 也能找到)
```

### 117.5 完整实验链(现在只剩一处未知)
```
[a] 找到 logits dump 开关   ← 唯一未知
[b] PROJ=0 无舍入 → dump b0
[c] 给 g71_route_pos 加 pn 定点舍入 → PROJ=0 舍入 → dump b0'
[d] PROJ=1 舍入 → dump b1
[e] accnat.py 比 b0 vs b0'（舍入本身的质量代价）与 b0' vs b1（批量的一致性）
[f] 全部 ≤0.5% 且 top1 一致率大幅上升 ⇒ PROJ=1 翻默认 ⇒ +40%
```

## 118. ✅ 实验链全部打通，零未知（PROJ=1 的 +40% 只差执行）

### 118.1 开关与格式（已核实到源码行）
```
开关:ORNITH_PF_LOGITS=<路径>          model_gpu2.cu:6743/6746
输出:fprintf(f, "P|%d|%d|%d|%d|%d|%.9e|%d,%d,%d,%d,%d|"
                "%.9e,%.9e,%.9e,%.9e,%.9e|%.9e|%.9e|%.9e|%.9e\n", ...)
      即 P|pos|nv|has_tgt|tgt|argmax|argmax_v|top5|topv5|tgtl|logZ|...
accnat.py 取 f[1]=pos f[3]=has f[4]=tgt f[5]=am f[6]=amv f[7]=top f[8]=topv f[9]=tgtl f[10]=logz
⇒ 【一一对应,格式完全吻合】
```

### 118.2 完整可执行流程（已无未知项）
```bash
# 0) 停服务
bash /home/yu/orith-bench/svc_stop.sh
export CUDA_VISIBLE_DEVICES=1,2
export ORNITH_PROMPT_FILE=/home/yu/g78/nat32k.txt ORNITH_PROMPT_TOKENS=4096
GG=/home/yu/models/ornith35b/ornith-q4.gguf
BIN=/home/yu/g1XXtree/engine/cuda/bin/ornith-gpu2

# 1) 基线:PROJ=0,无舍入
ORNITH_PREFILL_LAYERMAJOR=1 ORNITH_PREFILL_BATCH_MOE=1 ORNITH_PREFILL_BATCH_PROJ=0 \
  ORNITH_PF_LOGITS=$OUT/b0.txt $BIN $GG --gpu-only --prefill --n-ctx 4106 --n-predict 1 ...

# 2) PROJ=0 + pn 舍入(补丁后)
  ORNITH_G115_RND=1 ... ORNITH_PF_LOGITS=$OUT/b0r.txt ...

# 3) PROJ=1 + pn 舍入
  ORNITH_PREFILL_BATCH_PROJ=1 ORNITH_G115_RND=1 ... ORNITH_PF_LOGITS=$OUT/b1.txt ...

# 4) 判读(改 accnat.py 里的两个文件名,或用符号链接)
  比对 (b0 vs b0r) = 舍入本身的质量代价
       (b0r vs b1)  = 批量路径与逐 position 的一致性  ← 关键
```

### 118.3 补丁只有一处
```
在 g71_route_pos 入口(读完 ne/k 之后、调 orn_moe_route_fused 之前)加:
  if (getenv("ORNITH_G115_RND") && atoi(getenv("ORNITH_G115_RND"))==1)
      for (int j = 0; j < ne; j++)
          cc->pn[j] = roundf(cc->pn[j] * 1024.0f) * (1.0f/1024.0f);
放进行车循环里(每卡一份),因为 cc 是按卡取的
⇒ 两路径共用这段代码,所以 PROJ0 与 PROJ1 会被拉到同一栅格
```

### 118.4 判据
```
(b0 vs b0r):top1 一致率应 >=99.9%,ppl rel 应 <0.5%
(b0r vs b1):top1 一致率应【从 98.07% 大幅上升】(当前 3168/163840 翻转)
             ppl rel 应 <0.5%(当前 16-20K 段 +1.29%)
⇒ 若达成 ⇒ PROJ=1 可翻默认 ⇒ 预填充 116.6 → 163.6 量级(+40%)
⇒ 若 top1 仍不够 ⇒ 说明舍入栅格还不够粗,可再试 1/256 或 bf16
```

### 118.5 这个 session 的位置
```
已交付:122.57 tok/s(+5.1%),五项判据全实测通过
已查清:PROJ=1 收益的【全部机制与全部工具】(§114-§118),零未知
待执行:一次补丁 + 三次运行 + 一次 accnat 判读
```

## 119. G136 第一次实验：基线成功、舍入段错误 —— bug 已定位

### 119.1 结果
```
b0  (PROJ=0,无舍入)       rc=0   logits=423,676 字节   tok_s=96.974 (n=2048)  ✅
b0r (PROJ=0,+舍入)        rc=139 段错误                logits=0                ❌
b1  (PROJ=1,+舍入)        rc=139 段错误                logits=0                ❌
```

### 119.2 根因（很明确，不是玄学）
```c
// 我打的补丁(错):
if (getenv("ORNITH_G115_RND") && atoi(...)==1)
    for (int j = 0; j < ne; j++)
        cc->pn[j] = roundf(cc->pn[j] * 1024.0f) * (1.0f/1024.0f);
```
**`cc->pn` 是【device 指针】(GPU 上的 post_attention_norm 输出缓冲)。**
**g71_route_pos 是 host 函数,在 host 上解引用 device 指针 ⇒ 段错误。**

### 119.3 正确做法
```
需要一个小 kernel 在 device 上做舍入:
  __global__ void round_pn_kernel(float *p, int n) {
      int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i < n) p[i] = roundf(p[i]*1024.0f) * (1.0f/1024.0f);
  }
在 g71_route_pos 里、调 orn_moe_route_fused 之前,每卡发一次:
  round_pn_kernel<<<(ne+255)/256, 256>>>(cc->pn, ne);
⇒ 每 position 多 2 次发射(每卡一次)。对【质量实验】可接受;
  若将来要转正,可以把它融进 orn_moe_route_mv 的 prologue,零额外发射。
```

### 119.4 但这次也拿到了两样有价值的东西
```
① 【logits dump 通路确认可用】:b0.txt 423,676 字节,格式与 accnat.py 完全吻合
   文件名由 ORNITH_PF_LOGITS 指定,内容形如 P|pos|nv|has|tgt|am|amv|top5|topv5|tgtl|logZ|...
② 【基线 n=2048 的 tok_s = 96.974】—— 注意这比 g130 的 123.95 低很多,
   因为这次开着 ORNITH_PF_LOGITS(dump 有开销)且 n_ctx=2058 与之前不同
   ⇒ 带 dump 的运行不能当性能数(与 clean/instrumented 口径同一类问题)
   ⇒ 反过来:dump 开销 = 123.95-96.97 ≈ 27 tok/s 等价,约 22%
```

### 119.5 下一步(补丁改一行 → 重跑)
```
把 host 上的 for 循环换成 round_pn_kernel 的 launch(见 119.3)
然后重跑同样三条命令
⇒ 判读标准不变(§118.4)
⇒ 注意:这一次的 b0 不用重跑(已有 b0.txt),但为了同时序最好重跑
```

### 119.6 教训
**这是本项目"host/device 指针混淆"的第一次,但很典型:看到 `cc->pn` 就当成普通数组写。
host 函数里碰任何 device 缓冲都必须通过 kernel 或 cudaMemcpy。**

## 120. 🔴 G137：补丁打空了，但意外量出「PROJ=1 在 n=2048 已经合格」

### 120.1 补丁为什么没打上
```
G137 从 /home/yu/g127tree 复制,但 A2 那个 host 循环是 G136 插进 g136tree 的
⇒ g127tree 里没有它 ⇒ count=0 ⇒ 脚本在 write 之前 sys.exit ⇒ 【文件未被修改】
⇒ b0r / b1 都在未打补丁的树上跑,ORNITH_G115_RND 完全是空转
铁证:b0 vs b0r = top1 2048/2048 (100.000%)、ppl rel = 0.000e+00 —— 逐位相同
```

### 120.2 但 b0 vs b1 是有效数据(PROJ=0 vs PROJ=1,n=2048,自然文本)
```
top1    = 2044/2048 = 99.805%
top5set = 1990/2048 = 97.168%
ppl     = 40.526562 vs 40.550426  ⇒ rel = 5.888e-04 = 【0.059%】(门 0.5%)
margin>=0.20 :top1 = 100.000%
margin>=0.10 :top1 = 99.948%
margin>=0.05 :top1 = 99.849%
```

### 120.3 这说明什么(重要)
```
【PROJ=1 在 n=2048 上已经远低于 0.5% 的门】(ppl rel 0.059%)
⇒ 那个"16-20K 段 +1.29%"的问题是【随上下文长度增长的】,不是从头就坏
⇒ 两种可能:
  a) 长上下文时 router logits 的绝对尺度变大 ⇒ 同样的 1e-7 相对差被放大到更大的绝对差
  b) 长上下文时 top-8 第 8 名附近更拥挤(margin 更小)⇒ 更容易翻转
  c) 误差在层间累积(40 层 × 更多 position ⇒ 更多翻转机会)
⇒ 【所以质量门必须在目标上下文长度上评估,不能只测 2048】
  G76 当时就是这么做的(24K 逐 4K 块),那个做法是对的
```

### 120.4 下一步(两件事,顺序不能反)
```
① 修 G137 的补丁锚点:
   从 /home/yu/g136tree 复制(它已经有 host 循环),或者
   直接从 g127tree 复制 + 同时做 A1(kernel)和 A2'(在 g71_route_pos 里插入【新的】launch 调用)
   —— A2' 的锚点应该是 g127tree 里真实存在的行,比如
      float   *gw  = b[c].rw   + (size_t)i * (size_t)k;
   直接在它后面插入 kernel launch,不需要先有 host 循环
② 然后在 n=2048 与 n=16384 两个长度上各跑一遍三角对比
   ⇒ 若舍入把 16384 的 rel 从 ~1% 压到 <0.5%,就走通
```

### 120.5 顺带确认:logits dump 稳定可用
```
三次运行都产出 423,671-423,676 字节,格式一致
⇒ §118 的通路是可靠的,可以放心用在后续所有质量实验上
```

## 121. 🔴 G138 判决：router 输入舍入**失败**（有数字），但 PROJ=1 在 n=16384 实测 **+33%**

### 121.1 原始数据（n=16384 自然文本，1414→16384 token）
```
b0  (PROJ=0, 无舍入)   tok_s=91.849   logits=3,411,976 B
b0r (PROJ=0, 舍入)     tok_s=91.403   logits=3,412,078 B
b1  (PROJ=1, 舍入)     tok_s=122.173  logits=3,412,097 B
```

对比矩阵：
| 对比 | top1 一致率 | ppl | ppl rel |
|---|---:|---:|---:|
| b0 vs b0r（舍入本身的代价） | **88.544%** | 34.7296 / 34.8817 | **4.378e-03（0.438%）** |
| b0r vs b1（舍入后批量一致性） | **89.337%** | 34.8817 / 35.0035 | 3.493e-03（0.349%） |
| b0 vs b1（原始批量差距） | 88.428% | 34.7296 / 35.0035 | **7.886e-03（0.789%）** |

### 121.2 判决：舍入方案失败
```
① 舍入本身就要付 0.438% 的 ppl —— 几乎吃掉整个 0.5% 的门
② 它只把批量差距从 0.789% 降到 0.349%（2.3×），但扣掉自身代价后净收益很小
③ top1 一致率几乎没变（88.428% → 89.337%），远不是我们需要的"完全一致"
⇒ 【舍入法不行,不要再试】。原因很清楚:舍入把一个 1e-7 的差放大成了 1e-3 的差,
   而 1e-3 的输入扰动在 top-8 第 8 名附近造成的翻转,和 1e-7 造成的是同一量级
   (因为第 8 名附近的 margin 本身就极小)
```

### 121.3 但拿到了两个重要事实
```
① 【PROJ=1 在 n=16384 上是 122.17 vs 91.85 = +33%】
   这是长上下文下实测的收益,不是外推
   (n=2048 时 PROJ=1 的 ppl rel 只有 0.059%,几乎无损;n=16384 才涨到 0.789%)
② 【原始差距是 0.789%,不是之前记的 1.29%】
   1.29% 是 16-20K 那一个 4K 块的局部值;全体 16384 token 的平均是 0.789%
   ⇒ 仍然超 0.5% 的门,但只超 1.6 倍,不是 2.6 倍
```

### 121.4 质量门应该怎么定(重新审视)
```
现状:门 = 逐 4K 块 ≤0.5%,G76 当时报 16-20K 块 +1.29% ⇒ 拒
但如果用的是【全体平均】,16384 token 上是 0.789%
⇒ 这两个口径差 1.6 倍。到底用哪个?
   → 用户章程说"无质量损失"未量化到块级还是整体
   → 【建议:两档都报,并明确"最差 4K 块"是更严的判据】
⇒ 若采用"最差块"判据,则需要把 16-20K 那个块真的压到 0.5% 以下
```

### 121.5 下一步(方向必须换)
```
舍入法已死。剩下的可能:
① 【让批量投影的 pn 与逐 position 逐位相同】—— 即 PROJ=1 用与 GEMV 完全相同的累加顺序
   代价:批量 GEMM 每行独立、按 GEMV 的顺序累加 ⇒ 可能牺牲一部分 GEMM 效率
   (但这正是 llama.cpp "GEMM 与 GEMV 用同一套代数"的思路)
② 接受 0.789%:如果用户同意把门放宽到 1%,则 PROJ=1 直接可翻默认 ⇒ +33%
   (这是最快的路,但需要用户决策)
③ 混合:对 router 输入那一个 tensor 用逐 position 的 GEMV 重算 pn
   —— 但 pn 是 norm 的输出,由残差决定,残差由投影决定 ⇒ 做不到(§115.4 已论证)
⇒ 【最现实的是 ②(需用户拍板)或 ①(工程量大)】
```

### 121.6 顺带:三个 tok_s 的对照说明 dump 有开销但不影响相对比较
```
b0 91.849 / b0r 91.403 / b1 122.173
⇒ 前两者带 dump 且同为 PROJ=0,差 0.5%(噪声内)
⇒ b1 高 33%,差距远大于 dump 开销 ⇒ 结论稳健
```

## 122. 💡 第三条路：**margin-aware tie-break**（不扰动输入，只确定性地解近并列）

### 122.1 为什么舍入失败、而这条路可能成
```
舍入的问题:它【改变了输入】,把一个 1e-7 的差放大成 1e-3 的差 ⇒ 自己也引入 0.438% 的代价
新思路:【完全不碰输入】,只在 top-k 选择那一步加一条确定性的近并列规则

观察:PROJ0 与 PROJ1 的分歧几乎都是"第 8 名与第 9 名互换"
     (§120.2 的 margin 分层已暗示这点:margin>=0.20 时 top1 是 100%)
⇒ 如果在 |logit[8] - logit[9]| < eps 时,按【确定性的、与数值细微差异无关的规则】决定谁入选
   例如:并列时【取 index 较小者】,那么两条路径只要都落到同一个近并列集合里,
   就会选出同一个专家 ⇒ 一致
```

### 122.2 具体实现（极小改动）
```
在 orn_moe_route_topk 里,选出 top-k 之后加一步后处理:
  for (j = k-1; j >= 0; j--)
      if (|mv[j] - mv[j+1]| < eps)          /* 第 j 与第 j+1 名近并列 */
          按 index 排序这两者(小 index 在前)
其中 eps 取 logits 的绝对量级乘一个相对阈值(比如 1e-5 * |mv[0]|)
⇒ 不改变任何一个 logit 的数值,只改"近并列时谁入选"
⇒ 理论上 al:PROJ0 与 PROJ1 的 logits 差 ~1e-6,远小于 eps ⇒ 它们看到的近并列集合相同
   ⇒ 解出来的 top-k 相同
```

### 122.3 与"router 栅格化"的区别（那条已被否决）
```
栅格化:把 logits 量化到固定栅格 ⇒ 要求间距细到 2^-23.6 才不伤质量 ⇒ 无解(§G109)
本方案:不动数值,只在【已经近并列】时换一个确定性的取舍规则
       ⇒ 不需要任何栅格间距,A 与 B 两条要求不再冲突
⇒ 这可能是绕开 G109 那个"两个数量级"死结的正确方式
```

### 122.4 风险
```
① 会改变 PROJ=0 的专家选择(近并列时)⇒ 必须验 ppl,且可能引入新的质量偏差
② eps 的选取要试:太小则仍会不一致,太大则改太多
③ orn_moe_route_topk 是热路径(decode 也走)⇒ 改动要保证不拖慢解码
   (只是 k=8 个元素的局部比较,可忽略)
```

### 122.5 下一步
```
① 先量:PROJ0 与 PROJ1 的 top-8 分歧里,有多少是"集合相同、只是顺序不同"?
   —— accnat.py 已经输出了 top5 set equal(16384 时 97.168% vs top1 88.428%)
   ⇒ 【集合一致率 97.168% 远高于 top1 一致率 88.428%】
   ⇒ 说明大部分分歧其实是【顺序/身份】层面,不是"选了不同的专家集合"
   ⇒ 但 2.8% 的集合确实不同 ⇒ 那部分 margin-aware 规则【救不了】
② 所以本方案的上限是:把 top1 从 88.4% 提到接近 97.2%(集合一致率)
   还差的那 2.8% 需要别的办法(比如真正逐位一致的投影)
⇒ 结论:值得试,但预期只能吃掉大部分、不是全部
```
