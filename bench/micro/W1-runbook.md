> ⚠️ **必读（2026-11-26 两轮实测教训）**
> 1. 目标机有 3 张卡：`0=RTX 3050(8G)`、`1=Tesla P100`、`2=Tesla P100`。**不钉卡 = 测到 3050 的数**（sm_86 走 PTX JIT，k 与带宽全部不适用）。所有命令都要 `export CUDA_VISIBLE_DEVICES=1`（或 2）。
> 2. Q4_K 内核曾有真 bug（两次，都是 `bad>0`）：① 高 nibble 组 min 项误乘 1/16；② 6-bit scale 无分支解码两处（`j≥4` 的高 2 位取自 `C` 应为 `A`；以及误以为 `j<4`/`j≥4` 共用公式）。**以后任何 `bad>0` 都当"内核错"处理，不许当成噪声。**
> 3. W1-R 起：**变体 0（`I2F`）是默认**，`R` 缺省 = 8（一 warp 处理 8 行）。
> 4. **变体 1（half 魔数）精度不合格**：`1024+n` 魔数靠 `t'=dmin·m+1024·d·sc` 抵消，抵消比 ~136×，固有丢 2–3 位十进制；实测 `--rows 512 --variant 1` → **bad=18/512**（rel 9.4e-4）。**它的任何 GB/s 都不许进门口径**，只能作"该路径理论 IPC 上界"参考。

# W1-R 开窗执行清单（Router 批准后照抄）

机器：`192.168.50.127`　目录：`/home/yu/orith-bench/w1/`　ssh 别名：`debian-ip`

## 0. 开窗前准备（不跑 CUDA，任何时候都能做）

```bash
ssh -o BatchMode=yes debian-ip "cd /home/yu/orith-bench/w1 && bash build.sh"
```
**预期（W1-R 版，权威）**
```
== nvcc: Cuda compilation tools, release 12.9, V12.9.86
   ptxas info : Used 95 registers, used 0 barriers, 32768 bytes smem, 348 bytes cmem[0]   <- q4k_gemv_rILi0ELi8EE
       0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads                   <- 必须 0 spill
== written q4k_gemv.sass
== instruction counts (k = instr / (64*R))
   _Z10q4k_gemv_rILi0ELi8EEvPK10block_q4_KPK6float4Pfi   instr=2766  R=8  k_total=5.402   <- 门口径
   _Z10q4k_gemv_rILi1ELi8EEvPK10block_q4_KPK6float4Pfi   instr=2526  R=8  k_total=4.934   <- 变体1，精度不合格，仅参考
```
**判据**：`spill stores/loads` 必须是 `0`；`v0/R=8` 的 `k_total` 必须复现 **5.402**（±0.005）。

## 1. 正确性自检（必须先过，耗时 ~1 s）

```bash
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --rows 512"
```
**预期（2026-11-26 实测）**
```
device: Tesla P100-PCIE-16GB  SM=56  clock=1328 MHz  L2=4.0 MiB  [device guard: PASS]
config: rows=512  variant=0  R=8  working_set=0.56 MiB (0x L2)
check: rows_sampled=512 max_abs_err=2.289e-05 max_rel_err=1.967e-05 bad=0 -> OK
```
**判据**：`bad=0 -> OK` **且**出现 `[device guard: PASS]`。
若出现 `REFUSED: device 0 is 'NVIDIA GeForce RTX 3050' (compute 8.6), not a Tesla P100 ...` → 没钉卡，**本次运行作废**（程序 `exit 3`）。

## 2. 三条主命令（顺序执行；2026-11-26 全部实测通过）

```bash
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --rows 131072"                 # 主判据
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --rows 131072 --probe stream"  # 归因
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --rows 32768"                   # 第二档
```

**实测基线（回归时对账用）**

| 命令 | bad | ms/iter | eff_bw |
|---|---|---|---|
| `--rows 131072` | 0 | 0.3719 | **406.0 GB/s**（正式值） |
| `--rows 131072 --probe stream` | 0 | 0.3544 | 426.0 GB/s（复测上界，+5% 波动） |
| 同上 stream 探针 | — | 0.2561 | **589.6 GB/s**，`stream_vs_peak=0.805`，`gemv_over_stream=0.723` |
| `--rows 32768` | 0 | 0.0998 | 378.2 GB/s |

**判据**
- 门 = **300 GB/s**（`eff_bw`，HBM 档）；当前 **406.0**，余量 +35%。
- 任一条 `bad>0` → **立刻停手回报**，后面的数全部作废，不许跳过继续测。
- `eff_bw_L2_only=...` 那行绝对不能喂 gate。

## 3. R 扫描（**已定格，非必要不跑**）

离线已定：k_total R=1/2/4/8 = 7.031 / 6.094 / 5.625 / **5.402**（v0），R=8 最优（0 spill，smem 32 KB 刚好允许 2 blocks/SM）。
若怀疑 R=8 的 25% 占用率压了带宽，可用 `--r 4` 对照一条，但**必须写明理由**。

## 4. 变体对比（**不要跑，除非做精度讨论**）

`--variant 1` 的 k 更低（4.934）但 `bad=18/512`。它的 234.0 GB/s / IPC 1.278 只作理论 IPC 上界，**不入门**。

## 5. 归因探针 `--probe stream`（**只用于归因，不参与门判定**）

背景：W1 时 IPC 只有峰值的 29%，"在等指令"还是"在等内存"分不开，而两者处方相反。探针用**完全相同的线程/块布局、相同的 144 MiB 范围**做纯流式读取（`LDG.128` + 原始位模式 FADD，不做反量化），给出同布局内存天花板。

**实测结论**：`gemv_over_stream = 426.0 / 589.6 = 0.723` ⇒ **发射/依赖链受限**（不是内存受限）：
GEMV 只吃到天花板的 72%，k 再降 28% 即可贴顶。与静态估算（延迟隐藏 ~9× 余量）一致。

**判据**
1. `eff_bw_stream` = 同一布局的纯读上限（本机 589.6 GB/s = HBM2 峰值的 80.5%）；
2. GEMV 的 `eff_bw`；
3. 比值：**≈1（>0.85）** → 内存受限，砍指令无用，要改并行结构；**明显 <1** → 发射/延迟受限，砍指令有效。

> ⚠️ `eff_bw_stream` **禁止**写进 `bench/gates.yaml`。探针唯一输出是 `sink[rowbase & 1023]`（防 DCE）。

### 设备守卫（代码层堵死，不靠人记得设环境变量）
`bench.cu` 在 `cudaGetDeviceProperties` 之后、任何分配/启动之前检查：设备名必须含 `P100` **且** compute capability = 6.0，否则打印三行 `REFUSED:` 并 `exit 3`。有效运行一定有 `[device guard: PASS]`。

## 6. 门槛口径（`bench/gates.yaml` → `w1_gemv`，本 agent 不改该文件）

| 项 | 值 |
|---|---|
| 指标 | `eff_bw` GB/s（HBM 档，`--rows 131072`，钉卡 P100） |
| 门 | **300 GB/s** |
| **W1-R 实测** | **406.0 GB/s**（复测 426.0）→ **过** |
| 上一版（W1） | 213.6 GB/s（变体 1：234.0，精度不合格）→ 未过 |
| 不许用 | `eff_bw_L2_only`、`eff_bw_stream`、任何 3050 上的数、任何 `--variant 1` 的数 |

## 7. 纪律（写死，不许绕）

- 只用 `CUDA_VISIBLE_DEVICES=1`（或 2）跑；`--rows < 32768` 的数一律不进 gate。
- `bad>0` 就是内核 bug，不许调 tolerance 掩盖、不许跳过继续测。
- 不 `sudo`、不碰 8080 / strata / `engine/`、不改 `gates.yaml`、不混编 sm_86。
- 一个窗口只跑一次 `--rows 131072`（R=8）；所有复测都要先说明理由。

## 8. 带宽公式与 IPC（开窗前先记下来，回来对账）

```
BW ≈ 1.3386e12 × IPC / k_total
实测 IPC（反解，权威）: 406.0e9 × 5.402 / 1.3386e12 = 1.638
                        426.0e9 × 5.402 / 1.3386e12 = 1.719
旧的 1.152 只对"1 行 + 单累加器"的串行内核成立，不可外推。
纯 4-IPC 上限（不现实，仅标尺）: 5.355e12 / 5.402 = 991 GB/s
同布局内存天花板（实测）: 589.6 GB/s  ← 真正该追的目标
```

---

# 实测结果总表（Tesla P100-PCIE-16GB，钉卡 `CUDA_VISIBLE_DEVICES=1`）

| 配置（`--rows 131072`，144 MiB，HBM 档） | eff_bw | k_total | 实测 IPC | bad |
|---|---|---|---|---|
| W1 变体 0（1 warp = 1 行） | 213.6 GB/s | 7.219 | 1.152 | 0 |
| W1 变体 1（magic） | 234.0 GB/s | 7.219 | 1.278 | **18/512（不合格）** |
| **W1-R 变体 0 / R=8（默认，门口径）** | **406.0 GB/s** | **5.402** | **1.638** | **0** |
| W1-R 变体 1 / R=8 | 未测（不可用） | 4.934 | — | 18/512 |

**两个杠杆都兑现了**：`k_total 7.219 → 5.402（-25%）` × `IPC 1.152 → 1.638（+42%）` ⇒ **213.6 → 406.0 GB/s（1.90×）**。
瓶颈已定性为**发射/依赖链**（`gemv_over_stream = 0.723`），下一步若还要提速，方向是继续降 k 或改并行结构，而不是查内存。

---

# 探针段（W1-P：三个归因探针，**不产生门口径**）

判据统一：每个探针必须打印**一行** `probe=<名字> key=value ...`，且自检字段为 `OK`
（`reads_ok` / `launches_ok` + `persistent_sum_ok` / `integrity`）。
**这些数只用于归因：`eff_bw=` 那一行仍然只由 `--rows` 打印，探针任何时候都不许喂 `gates.yaml`。**

## P.0 编译（不跑 CUDA）

```bash
ssh -o BatchMode=yes debian-ip "cd /home/yu/orith-bench/w1 && bash build.sh"
```
**判据**：`== built bench`；`spill 0`；`v0/R=8 k_total=5.402`；探针 kernel 已在二进制里
（`gather_read` / `k_empty` / `k_persistent`，38 / 6 / 11 寄存器）。不钉卡跑 `./bench --probe bogus` 应打印三行 `REFUSED:` 并 `exit 3`（守卫）。

## P.1 `--probe gather`（最重要：散点专家的纯读代价）

**256 slab × 576 KiB = 144 MiB 专家池**，每次迭代随机挑 **8 个不同 slab**（seed 4242，索引在 host 生成 ⇒ 可复现、期望字节数已知），读 8×576 KiB = **4.5 MiB**；再自动跑一档 **24 slab = 13.5 MiB**（≈一层 8 专家 × 3 矩阵）。全部纯读（`LDG.128` + xor），不做反量化。

```bash
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --rows 131072 --probe gather"
```
（必须带 `--rows 131072`：这样同一次运行里 GEMV 的 406 GB/s 才是**同机同日**的对照值。）

**预期输出（两行 `probe=gather`，前面还有 GEMV 的 `eff_bw=` 一行）**
```
probe=gather slabs=8  bytes_per_iter=4718592  blocks_per_iter=144 ms_per_iter=~0.014 eff_bw_gather=~330 GB/s dense_stream=~590 dense_gemv=~406 ratio_gather_over_stream=~0.56 ratio_gather_over_gemv=~0.81 ticks=144 want_ticks=144 reads_ok=OK
probe=gather slabs=24 bytes_per_iter=14155776 blocks_per_iter=432 ms_per_iter=~0.031 eff_bw_gather=~450 GB/s dense_stream=~590 dense_gemv=~406 ratio_gather_over_stream=~0.76 ratio_gather_over_gemv=~1.11 ticks=432 want_ticks=432 reads_ok=OK
```
**判据**
- `reads_ok=OK`（每块 32 KiB，块数正好对上）是硬条件；
- `ratio_gather_over_gemv ≥ 0.8` ⇒ **散点不是问题**，406 在真实 MoE 访问下基本保得住 ⇒ 继续优化 GEMV 值得；
- `slabs=8` 明显低于 `slabs=24` ⇒ 差额是**启动/尾部摊销**，不是带宽（顺手又量了一次启动开销，指向持久化内核）；
- 两者都远低于 `dense_stream`（<0.5）⇒ 才是真散点惩罚（TLB / DRAM 行局部性），那要改 slab 内访问顺序。

## P.2 `--probe launch`（内核启动延迟 vs 持久化内核）

空 kernel（`atomicAdd` 一次防 DCE）**连续 launch 10000 次**，对照"1 次 launch 内循环 10000 次"。

```bash
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1 && cd /home/yu/orith-bench/w1 && ./bench --probe launch"
```
**预期输出**
```
probe=launch launches=10000 us_per_launch=~3.0 total_ms=~30.0 persistent_iters=10000 us_per_inner_iter=~0.005 persistent_total_ms=~0.05 launch_speedup=~600x launched=10100 want_launched=10100 launches_ok=OK persistent_sum_ok=OK
```
**判据**
- `launches_ok=OK`（10100 = 100 warmup + 10000）与 `persistent_sum_ok=OK`（`Σi` 闭式校验）是硬条件；
- `us_per_launch` 在 **2.5–4.0 µs** ⇒ 引擎预算 0.90 ms / 240 次 ≈ **3.75 µs 被证实**；
- `launch_speedup` ≥ 100× ⇒ 持久化内核能把这块开销压到可忽略 ⇒ **方向转向"持久化内核 + 设备端同步"**。

## P.3 `--probe allreduce`（跨卡往返延迟，host bounce，**不开 P2P**）

两张 P100 各 16 KiB buffer，`cudaMemcpyAsync` D2H + H2D 往返 **100 次**；再测 1 MiB 一档看是否随尺寸线性。

```bash
ssh -o BatchMode=yes debian-ip "export CUDA_VISIBLE_DEVICES=1,2 && cd /home/yu/orith-bench/w1 && ./bench --probe allreduce"
```
**预期输出（两行）**
```
probe=allreduce trips=100 bytes=16384   us_per_trip=~20.0 eff_gb_s=~0.82 implied_82_trips_ms=~1.6 merge82to2_ms=~0.04 integrity=OK peer_access=off
probe=allreduce trips=100 bytes=1048576 us_per_trip=~210  eff_gb_s=~5.0  implied_82_trips_ms=~17  merge82to2_ms=~0.4  integrity=OK peer_access=off
```
**判据**
- `integrity=OK`（0→host→1→host 全字节校验）是硬条件；出现 `status=SKIP` = 没给两张卡；
- **1 MiB / 16 KiB 的 `us_per_trip` 比 ≈ 8–12×（而不是 64×）** ⇒ 16 KiB 档**延迟主导**，印证"0.37 GB/s 不是带宽、是往返延迟"；
- `implied_82_trips_ms` 与引擎推算的 2.10 ms/token 对比：同量级 ⇒ 归约与启动是同一件事，合并 82→2 能省掉绝大部分；
- 这是 **host bounce 的下界**：真实 NCCL 还要多一层 ring + kernel 启动，不会更快。

## P.4 纪律

- 三个探针**都是归因**：`eff_bw_gather` / `eff_bw_stream` 不许写进 `gates.yaml`；
- 不许开 P2P、不许 `-ncmoe`、不许碰 8080 / strata / `engine/`；
- 一次窗口只跑这三条（P.1 带 `--rows 131072`，P.2/P.3 用默认 rows）。

## P.5 实测基线（2026-11-26 第三窗口，Tesla P100-PCIE-16GB；自检全 OK）

| 探针 | 关键输出 | 说明 |
|---|---|---|
| `--probe gather`（8 slab） | `eff_bw_gather=411.0 GB/s`，`ms_per_iter=0.0115`，`ratio_over_gemv=1.013`，`ratio_over_stream=0.698`，`reads_ok=OK` | 随机散点读**比 405.6 的 GEMV 还快 1.3%** |
| `--probe gather`（24 slab） | `eff_bw_gather=514.5 GB/s`，`ms_per_iter=0.0275`，`ratio_over_gemv=1.269`，`ratio_over_stream=0.874`，`reads_ok=OK` | 13.5 MiB/次，启动摊薄后接近流式上限 |
| `--probe launch` | `us_per_launch=1.782`，`us_per_inner_iter=0.01845`，`launch_speedup=96.6x`，`launches_ok=OK`，`persistent_sum_ok=OK` | 背靠背**独立** launch 的吞吐成本；依赖链上的单次 launch 更贵 |
| `--probe allreduce` 16 KiB | `us_per_trip=26.94`，`implied_82_trips_ms=2.21`，`integrity=OK` | 引擎推算 2.10 ms，**实测 +5%，坐实** |
| `--probe allreduce` 1 MiB | `us_per_trip=652.08`，`eff_gb_s=1.61`，`integrity=OK` | 时间比 = 24.2×（字节比 64×），次线性但更偏带宽 |

**两个可直接引用的结论**

1. **散点不罚钱**：`ratio_gather_over_gemv = 1.013`（8 slab）/ **1.269**（24 slab）。8 vs 24 的差额可精确归因到启动：
   8 slab 的 11.5 µs 里，按 514.5 GB/s 折算纯内存只需 9.17 µs，**差额 2.33 µs ≈ P.2 实测的 1.78 µs 启动 + 尾部**（两个探针互证）。
   ⇒ GEMV 的 **405.6 GB/s 已是该访问模式的真实上限**（散点可达 514.5、纯流式 588.5），持续抠 GEMV 收益有限。
2. **跨卡往返模型**：`t ≈ 17.0 µs 固定延迟 + 6.06e-4 µs/byte`（边际 ≈1.65 GB/s 往返；单向有效 **~3.2 GB/s**，
   比常见假设的 8–10 GB/s 低 3 倍）。82 次归约 = **2.21 ms/token**（与引擎预算 2.10 ms 一致）；
   合并 82→2 且**保持总载荷**（2 × 672 KiB）≈ **0.85 ms ⇒ 省 ~1.36 ms（-62%）**，而不是全抹掉 ——
   大传输会撞 ~3.2 GB/s 的天花板，合并时不能把 1.3 MB 一次性怼过去。

> 记法：`--probe launch` 的 1.782 µs **不能**直接否掉引擎的 0.90 ms（3.75 µs/次）——那是**无依赖流水**的吞吐成本，
> 真实 token 路径 kernel 间有依赖，单次延迟更高。引用时必须带这个限定。
