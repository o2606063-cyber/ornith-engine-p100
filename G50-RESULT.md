# G50-RESULT — 批量 MoE（expert-batched, token-gathered）

Date 2026-11-28 07:18-08:10 +08:00. Cards: 2 x Tesla P100-PCIE-16GB (sm_60),
all probe runs single-card `CUDA_VISIBLE_DEVICES=1`. Binary
`engine/cuda/bin/g50-moe-selftest` (new, not linked into `ornith-gpu2`).
Logs `/home/yu/g50/`. strata stays stopped (`prod=000` is the expected state;
`svc_restore.sh` was NOT run).

## 1. 做法

**新增文件**（引擎其余部分零改动，`ornith-gpu2` 未重编译）：
`engine/cuda/moe_batch.{cuh,cu}`、`engine/cuda/g50_moe_selftest.cu`；
`engine/cuda/gemm_q4k.{cuh,cu}` 仅**追加** token-gathered 变体
（`orn_gemm_q4k_rows` / `orn_gemm_q6k_rows`），G49 的四个入口一行未动。

**token → expert 分组（计数排序，device 侧 3 个 launch）**
1. `moe_count_kernel`：扫 `idx[M*8]`，本卡专家区间 `[e0,e0+128)` 内的 pair
   对 `cnt[e]` 做 `atomicAdd`；
2. `moe_offsets_kernel`（1 线程，128 项）：前缀和 → `off[e]`（连续段起点）
   与 `cursor[e]`；
3. `moe_scatter_in_kernel`：`pos = atomicAdd(cursor[gi],1)`，
   `tok[pos]=token`、`w[pos]=routing weight`；
4. `moe_slot_fill_kernel`：`slot[off[e]+r] = e*cap + r` ——
   **第二级 GEMM 的 A 是"专家槽位行"而不是"token 行"**，这张映射必须
   独立重算（见 §5 的 bug）。

**grid 结构（一个 grid 覆盖全卡 128 个专家）**
`dim3 grid(Ntiles, mtiles, ne=128)`；block (bx,by,bz) 负责专家 `bz` 的
第 `by` 个 128-行片、第 `bx` 个 64-列片。A 行由 `tok[off[e]+by*128+m]`
gather（越界行置零），权重按专家基址 `+e*N*stride` 偏移，
所以**每个专家每层只被 stream 一遍/每个 M-tile**。
每层/每卡 6 个 launch：group / gate / up / swiglu / down / scatter
（逐 expert 路径是 3×128 = 384 个 + 1）。

**shared expert**：直接吃 G49 的稠密入口，3 个 launch
（gate N=256 K=2048、up 同、down N=2048 K=256），替掉每层 ~120 次调用。

## 2. 正确性（真实权重）

权重 = `blk.0.ffn_{gate,up,down}_exps.weight` 的**真实** 128 个专家 slab
（Q4_K/Q6_K，expert-major，与 g6 arena 同布局，共 261 MB）。
routing：合成 top-8（256 专家均匀，权重 −log U 归一），本卡管 `[0,128)`。
对照 = **现有逐-expert 顺序路径**（每 expert：gather → `orn_gemm_q4k`
→ swiglu → `orn_gemm_q6k`，128 次串行）。

| batch | pairs (每专家均值/最大) | mtiles | rel_l2 | max_abs |
|---|---|---|---|---|
| 512 | 2038 (15.9 / 29) | 1 | **0.000e+00** | 0 |
| 4096 | 16398 (128.1 / 157) | 2 | **0.000e+00** | 0 |

两条路径**逐位相同**（不是"接近"）：同样的 tile、同样的 dequant、同样的
fp32 累加顺序，只有行索引来源不同。门是 `< 1e-5`，实际 0。

## 3. 权重流量与时间（batch=4096, 单卡, 真实权重）

| 项 | ms/layer | 说明 |
|---|---|---|
| group（计数排序） | 0.038 | 32768 个 pair |
| gate + up + down（3 个 launch） | **31.06** | 103.2 GFLOP 有用功 |
| swiglu | 0.437 | 8.4 M 元素 |
| scatter（含 memset） | 2.186 | 67 M 次 atomicAdd |
| **MoE 合计** | **33.74** | |
| shared expert（3 launch） | 3.408 | 替掉 ~120 launch |
| **单层合计** | **37.15** | 不含 attention/route |

流量（每卡每层）：
* 唯一权重 261.1 MB（128 专家 × (2×589,824 + 860,160) B）；
* mtiles=2（≈一半专家 cnt>128，第二个 tile 几乎空）⇒ **实发 522.2 MB**；
* 实测 **15.5 GB/s（实发）/ 7.7 GB/s（唯一）**。

**这个块不是带宽受限的**：强度约 455 FLOP/B（103 GFLOP / 0.52 GB 实发
≈197 FLOP/B，仍远高于 P100 的 ~13 FLOP/B 平衡点），所以 33.7 ms 花在
GEMM 发射上（有用功 3.32 TFLOPS），不是 HBM 上。GB/s 低是结论，不是缺陷。

**对比 decode 的"每 token 一份权重"**：每 token 本卡读 4 专家 × 2.04 MB
= 8.2 MB ⇒ 4096 token 要 **33.4 GB**；本实现一层 **0.52 GB** ⇒ **64×**。
流量红利兑现了，但红利换来的是"不再等 HBM"，不是"更快"。

## 4. 与 GEMM 26.7 ms 的关系、prefill 估算

G49 的 26.7 ms 是"假定 M=4096 稠密效率（3.78/4.03 TFLOPS）"的估算；
真实 MoE 每专家 M_e≈128，实测 3.32 TFLOPS（有用功）+ mtiles=2 的浪费，
所以 **31.1 ms 而不是 26.7 ms**。二者不相加——26.7 就是 MoE 的 GEMM 那部分。

单层 = 37.15 ms（MoE 33.74 + shared 3.41）⇒ 40 层 = **1.49 s**
⇒ **prefill 合成口径 ≈ 2760 tok/s**（batch=4096，只算 MoE+shared，
**不含** attention / route / elementwise）。

batch=512 的点：MoE 21.38 ms（mtiles=1，权重只读一遍，261 MB/21.4 ms
= 12.2 GB/s），+ shared 1.14 = 22.52 ms/层 ⇒ 40 层 0.90 s
⇒ **569 tok/s**（合成）。512 慢在"权重读一遍就要 261 MB，而 token 只有
512 个"，即 M 太小、算不下沉。

逐-expert 路径对照（同权重、同 routing）：512 → 126.2 ms，4096 → 140.0 ms
⇒ 本实现 **5.90× / 4.15×**。

## 5. 抓到的一个真 bug（值得记下来）

第一版把第二级 GEMM 的 A 行映射也写成 `slot[pos] = gi*cap + (pos-off[gi])`
（在 scatter 内核里用原子票号推）。**batch=512 逐位正确、batch=2048 起
rel_l2≈1.0**：原子票号推出来的 `pos - off[gi]` 在 pair 数变大后不再等于
该 pair 在本专家段内的序号（同一位置上 tok 与 slot 互相错位），
而 gate/up/swiglu 三个阶段仍逐位正确，只有 down（用 slot 映射）开始错。
修法：`slot[]` 由 `moe_slot_fill_kernel` 在分组后用 `off/cnt` **独立重算**
（8130/8130 项校验通过，之后 512/4096 全部 0.000e+00）。
教训：**A 是 token 行还是槽位行，必须由不同的映射显式表达，不能靠推导**。

## 6. 回归与纪律

* `SASS_GUARD`：**PASS**，`q4k_matvec_r<8,8>` instr=2766 k_total=5.402、
  `q6k_matvec_r<8,8>` instr=3690 k_total=7.207 一字未动；ind deltas 60/66/0 PASS。
* **`BARE 32 token EQUAL` ×3**（补上 G49 缺的门禁）：bare1/bare2/bare3 全部
  `EQUAL`，gen_ids 与参考串逐字相同（58.1 / 67.8 / — tok/s 为整轮含首 token）。
* `g1 23/23`、`g2 9/11`、`g4 46/46`，`SELFTEST.summary 78/80`
  （与 G47/G48 基线完全一致的 2 个 `attn_L07/L11` vec_rel case）；
  `VERIFY|RESULT=PASS|204 files, md5 204/204`，dump 目录 0555 未写。
* 只新增 3 个文件 + 向 G49 的两个文件追加函数；`matvec.cu`/`moe_fused.cu`/
  `attn.cu`/`deltanet.cu`/`kvcache.cu`/`g21_rsel.cuh`/`model_gpu2.cu` 未触碰
  ⇒ decode 路径零影响（BARE 三次 EQUAL 即证据）。
* 全程单卡、无 dump、无 P2P；结束无残留 `g50-moe-selftest`，
  三卡显存 24/4/4 MiB；**未运行** `svc_restore.sh`。

## 7. 下一步（按收益排序）

1. **杀掉 mtiles 的浪费**：把 cap 按 `max_cnt` 而不是 `round_up(128)` 分档，
   或对 `cnt>128` 的专家用 64 行的第二 tile —— 4096 上可省 ~1/3 的 GEMM 时间。
2. **scatter 的 2.19 ms** 是第二大项（67 M atomicAdd）；改成"按 token 桶排序
   后规约"或 per-token 有序写入可省 1.5 ms 以上。
3. gate/up 合并成一个 launch（BN 方向拼 512+512），省一次权重扫描的启动开销。
4. 把 batch=4096 的 MoE 接进真正的 prefill 路径（现在引擎还没有 batched
   prefill），并把 attention 的账补上，才能给出**非合成**的 prefill tok/s。
