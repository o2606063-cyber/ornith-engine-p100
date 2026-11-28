# G108 — decode 基线 11.76 vs 13.55：那 1.3 ms 在哪

结论先行：**1.3 ms 不存在。** 11.76 不是 wall 速率，而是一个**字段**（`G6 RESULT|ms_per_token`，由 `gpu_s=0.44 s` 除 37 tok 得出）；
同一个 G85 日志里的 wall 行是 **12.1 ms/token**。把"设备时间字段"和"墙钟数"相减，得到的就是那个 1.3 ms。

四条 binary 在同一窗口实测**完全一样**（n=128 时离散 0.1 ms）。

## 1. 为什么不用 build：三个 md5 全部对上

| 树 | binary md5 | mtime |
|---|---|---|
| `/home/yu/orith-bench`（共享） | **ac76dc06** | 17:22:20（已存在，无需 build） |
| `/home/yu/g89tree`（G89） | **bf7a7ea2** | 16:24:03 |
| `/home/yu/g78tree` | **4468f951** | 15:17:00 |
| `/home/yu/g85tree`（11.76 的产出树） | **d30d3e55** | 16:46:27 |

`Makefile.g6` 四树同一份 `d1ca4cb7`（已含 `gemm_q4k.cu` 与 `moe_batch.cu`），未改任何源码。

## 2. 判据 1：四条基线（同机同时刻同 prompt，3 跑，弃首跑取中位）

命令：`--ids 760,6511,314,9338,369 --gpu-only`，`env -i` 清空环境；每跑前 free=16006~16266 MiB（单租户），clock=1328/1328，57~59 °C。
12 跑的 `gen_ids` md5 全为 `e47402ba`（同一计算）。

| | binary | r1 / r2 / r3 (ms/token, n=32) | 中位 |
|---|---|---|---|
| A 共享树 | ac76dc06 | 19.2 / 16.5 / 16.5 | **16.5** |
| B G89 树 | bf7a7ea2 | 18.1 / 16.7 / 16.4 | **16.7** |
| C g78 树 | 4468f951 | 16.7 / 16.5 / 16.6 | **16.6** |
| D G85 树 | d30d3e55 | 16.5 / 16.8 / 16.5 | **16.5** |

n=128（摊销每跑固定成本，2 跑）：

| A | B | C | D |
|---|---|---|---|
| 13.9 / 13.8 | 13.8 / 13.8 | 13.8 / 13.8 | 13.8 / 13.8 |

⇒ **A≈B≈C≈D，差异 0.1~0.2 ms，小于跑间离散。G89 的私有改动没有带来任何 decode 差异。**

## 3. 那 1.3 ms 落在哪个字段：落在"记账窗口"，不在任何段

`last step` 字段在 **12 跑里逐字相同**，并且与 G89 基线行逐字相同：

```
wall=12.4 ms  dense=0.7 moe=0.8 sync=0.1 head=10.7 | reductions=80 wire=2560.0 KiB gemv=242 launch=960
```

- G89 基线行：`13.5500  12.4000 ... 80 2560.0 242 960` ← wall 12.40，一模一样。
- G85 那次（11.76 的同一份日志）：`wall=11.1 head=9.4`，wall 行 `=> 82.8 tok/s (12.1 ms/token)`，而 `G6 RESULT|...gpu_s=0.44|cpu_s=12.63|tok_s=85.05|ms_per_token=11.76`。

`=> X ms/token` 是 **总墙钟 ÷ n_gen**，因此把"每跑固定成本"摊进每个 token。同一 binary D、同一 prompt、同一分钟的 n 扫描直接量出这个固定项：

| n | ms/token | last-step wall |
|---|---|---|
| 8 | 24.0 | 12.9 |
| 32 | 16.3 | 12.5 |
| 64 | 14.7 | 12.6 |
| 128 | 14.0 | 12.6 |

拟合 `mpt(n)=a+b/n`：**b≈90~98 ms（每跑固定成本），a≈12.6 ms（真·每 token，= last-step wall）**。
11.76/13.55/16.5 三个数的差别 = 各自那次吃到的 b（约 32 / 37 / 90~130 ms），不是 kernel。

`head_ms=10.7` 在**四条 binary（含 11.76 的产出者）里完全相同** ⇒ 它不可能承载这个差（再次确认 G89 的"head 吞 backlog"判断）。

## 4. A vs B 源码差异（1.3 ms 的来源候选 → 全部排除）

`engine/cuda` 38 个 TU + Makefile.g6 逐 md5 比对，**只有 3 个文件不同**：

| 文件 | 共享树 | G89 树 | 性质 |
|---|---|---|---|
| `main_gpu2.cu` | ce682159 | e26b6797 | +10/−2，2 hunk，**纯 host**（argv / `--parity-out` 接线） |
| `model_gpu2.cu` | ecf916bc | dbf5ba72 | +182/−8，16 hunk |
| `gemm_q4k.cu` | a532ce63 | b5a90145 | **−411 行**：删掉未使用的 BF/bf-accum 段（decode 走 `orn_launch`/`gemv=242`） |

另：共享树 vs g85tree **只有** `main_gpu2.cu` 不同（b451fb1c→ce682159，2 hunk，G76 的 prompt-file/argv 管道），device 代码零差异 —— 而 A 与 D 实测同为 16.5/13.8，印证 host-only 差异不可测。

## 5. 判据 5：真实基线是 11.76 还是 13.55

**都不是。** 在同一窗口、同一 binary 集下：

- 按 G85/G89 的 n=32 口径：**16.5 ms/token（每条 binary 都一样）**
- 摊销固定成本（n=128）：**13.8 ms/token**，稳态每 token = **12.6 ms**（last-step wall）

11.76 是**设备时间字段**（`gpu_s` 派生的 `ms_per_token`），不是墙钟；13.55 是 G89 17:48 的墙钟数，而**同一 binary bf7a7ea2 今天 17:53~17:56 是 16.5**，其 `last step wall` 与 G89 的 12.40 逐字相同。
⇒ 今天的绝对数被每跑固定成本 + 机器状态漂移（G85 会话 wall=11.1 → G89 12.40 → 今天 12.6~12.7）主导，**1.3 ms 的白捡不存在**；G89 的相对份额（各组 Δ 占 token 的比例）不受影响，但其绝对基线 13.55 不可再当作今天的 0 点。

## 6. 附带发现（建议另开单）

两张 P100 的 PCIe 链路是 **width.x4 / max.x16（gen3）**，而每 token 跨卡 wire=2560 KiB、reductions=80 —— 若链路曾降到 x4，逐次 reduce 的握手延迟会等比例变差，正好落在"wall 字段之外"的那部分。这是今天 12.6 vs 16:40 时 11.1 的可疑解释，需单独验证（`nvidia-smi --query-gpu=pcie.link.width.current`）。

## 7. 纪律核对

- 取卡：`flock -n /home/yu/gpu.lock`（17:52:39 拿到）+ 每跑前 memory.free ≥15000 MiB（实测 16006~16266），`--dry-run` rc=0 后才开跑。
- 未 pkill 任何进程；G106 的 `g106_go.sh` 17:53:01 `ALL DONE` 之后才占卡，且 18:02 另有一单在跑时我是等卡而非抢卡。
- 未改任何源码（只写 `/home/yu/g108/*.sh`、日志在 `/home/yu/g108/`）。
