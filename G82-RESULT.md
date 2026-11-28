# G82 RESULT — 两个便宜的判决实验（测量单，未落树）

树 `/home/yu/g82tree`（共享树逐字节拷贝；算术文件 md5 全等于共享树：
`model_gpu2.cu ecf916bc` `attn.cu c430eba5` `deltanet.cu 9098c603` `gemm_q4k.cu b5a90145`
`rope.cu 68977773` `Makefile.g6 d1ca4cb7`；唯一差异是 harness `main_gpu2.cu` 的
`G6_MAX_PROMPT 140000`，G79 留下的，非算术）。日志 `/home/yu/g82/`。

## 0. 一句话

* **实验一：PROJ=1 不是 T 依赖**。n=4096 与 n=8192 的公共前缀 0..4095 逐字节相同（含全部
  logit 字段），且两次运行的批量缓冲大小不同（489.5 vs 979.0 MiB/card）。
  G76 的 n=16000/24000 对也独立复验成立（行 0..15998 逐字节相同，1912 vs 2868 MiB/card）。
* **实验二：llama.cpp 的 GEMM 比我们准 ~6×**（mean rel 7.6e-07 vs 4.45e-06，同一批数值、
  同一 fp64 真值）。所以 2.9e-06 **不是**业界标准；差距来自**代数**（折 min 的双累加器），
  **不是**求和树深度。⇒ 判读表的第二支：抄它的代数，**不需要** warp-per-dot。

## 1. 实验一：批量投影是否随 prefill 长度 n 变

口径：同一自然文本 prompt `/home/yu/g76/nat32k.txt`（37858 tok，`ORNITH_PROMPT_TOKENS`
截断 ⇒ 四组输入是同一 token 序列的前缀），同一 binary，`LAYERMAJOR=1 BATCH_MOE=1
BATCH_PROJ=1`，`--gpu-only --prefill --kv-f16 --n-predict 1 --n-ctx n+64`，
`ORNITH_PF_LOGITS` 逐 position dump argmax/top-5/`tgt logit`/`logZ`/`Σlogit`/`Σexp`（%.9e）。
计时前 `pkill -9 -x ornith-gpu2`，`SMI_PRE` 已核 = 4 MiB。

| n | rows | dump 字节 | 批量缓冲 MiB/card | 结果 |
|---|---|---|---|---|
| 4096 | 4096 | 851,487 | 489.5 | 基准 |
| 8192 | 8192 | 1,704,645 | 979.0 | **行 0..4095 逐字节相同** |
| 16384 | — | — | 1958.0 | 两次被 G81 的 `pkill` 杀死（rc=137 @104 s），未出数 |
| 32768 | — | — | 3915.9 | 未跑（G76 证 32000 PROJ=1 已 OOM；滚动缓冲落地前无解） |

判定细节：行 0..4094 全字段逐字节相同；行 4095（最短那次运行的末行，构造上 `has_tgt=0`）
在撇开 `has/tgt/tgtl` 三个结构性字段后**也逐字节相同**（top-5 值、`logZ`、`Σlogit`、`Σexp` 全同）。

G76 旧数据独立复验（`/home/yu/g76/lg_p1_n16000.txt` vs `lg_p1_n24000.txt`，同配置、
两卡缓冲 1912 vs 2868 MiB）：前 2,000,000 字节 md5 相同 `ba89d1fc…`，`cmp` 行 0..15998
逐字节相同。⇒ 16K→24K（+50% 长度）前缀不变。

**跨树口径警告**：我这次是 `--kv-f16`，G76 那两次是 **f32 KV**（`orn_kv_new … f32`）。
两者不可比 —— 同一 prompt 的 row 0 logit 差 4.9e-05。两棵树的源码只差
`const int want = e ? atoi(e) : 1;`（默认值），所以这 4.9e-05 是 KV 类型，不是代码。
**G76 的 ppl 表不要和本次的 f16 数并排用。**

顺带（非计时，仅 sanity）：n=4096 `123.5 tok/s`、n=8192 `118.4 tok/s`；`head_ms`
4322/8637 ms 是 dump 开销（512 次 head GEMV/position），不参与任何判据。

## 2. 实验二：llama.cpp 的 Q4_K GEMM 对 fp64 的误差

探针 `/home/yu/g82/g82_probe.cu`（`-O3 -arch sm_60 + sm_86`，跑在 GPU0 = RTX 3050，
不占 G81 的两张 P100，无引擎依赖，无外部权重）。K=2048（NB=8）、16384 行。
x 按 ggml 规则量化成 **q8_1**（故 int 点积精确），**三个变体喂同一批数值**，fp64 真值也按
同一批 q8_1 值算 ⇒ 纯粹是求和代数误差，x 量化误差（~1e-3）不在其中。

```
ours_whole_K     mean_rel 4.4492e-06  med 7.32e-07  p99 2.85e-05   (我们的 GEMM：逐权重 b=d·sc·q−dmin·mn，单链)
llama_mmq_asc    mean_rel 7.5974e-07  med 8.68e-08  p99 3.92e-06   (vecdotq.cuh:533-558 块代数，块值升序合并)
llama_mmvq_tree  mean_rel 8.3059e-07  med 8.12e-08  p99 3.97e-06   (同代数，32 lane + shfl 树)
```

两点：① llama.cpp 的 GEMM 和 GEMV 的 **MMQ(asc) 与 MMVQ(tree) 几乎一样** ⇒ 树深度不是主项；
② 差距全在**代数**：它把 min 折成 `sumf_d/sumf_m` 双累加器（每 32 组两项），我们逐权重
materialize 减法项。与 G78 不矛盾：G78 把深度压到 64 得 7.5e-07（与 llama 同量级）说明
深度是次要项，代数才是主项 —— 但 G78 的形状仍是坏代数，端到端才不改善。

## 3. 判读与行动建议

判读表命中「实验一相同 + 实验二 llama.cpp 更准」 ⇒ **抄 llama.cpp 的双累加器（折 min）代数，
让 GEMM 与 GEMV 同代数**。

具体做法（成本很低，**不是** PROJ-REJECT 的 warp-per-dot 死路）：
GEMM 的 K 链里不要 materialize `b`，改为在同一个线程的 K 链内、每 32 值组留两个 fp32 累加器

```
dot  += q_k * x_k        (k = group 内 32 个)
sumx += x_k
块贡献 = d*(sc*dot) - dmin*(mn*sumx)      // 每 256 块 8 组，组内两个累加器，块间升序
```

即每权重 1 FMA + 1 ADD（现为 1 SUB + 1 FMA），量级 ~+10% 指令，**不需要** warp-per-dot
（那是为了与 GEMV **逐位**一致才要付的 1.5–2×）。预计精度 ~6e-07（GEMV 实测 6.4e-07，
llama 7.6e-07）。

⇒ **PROJ-REJECT 的「批量投影此支终结」应重开**，重开前必须先测：
(a) 端到端 4K 块 ppl/top-1 是否回到判据内（探针 6× 精度 ≈ 端到端放宽 6× 误差，delta-net 的
4.8e4 放大链仍在），(b) 顺带量 `2LVL`/深累加是否变成冗余。

## 4. 纪律

* 未改任何算术文件、未落树、未导出 `ORNITH_DUMP_DIR`、未下载任何外部权重。
* 本单没有二进制落树动作 ⇒ `SASS_GUARD` / `BARE 32 ×3` 不适用；唯一编译产物是诊断探针。
* 未跑 g1–g4 门；`launch=0` 是没插桩，不当指标用。
* 未做的事：n=16384 / n=32768 的 leg（GPU 被 G81 占满，两次被其 `pkill` 打断；已确认
  `SMI_PRE`=4 MiB 才起跑，没有制造"抢卡污染"）。
