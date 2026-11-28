# G25 — `leg_ind` MoE 专家 GEMV 装仪表（诊断优先，未改任何默认值）

状态：**代码就绪、编译过（BUILD_RC=0）、恒等式离线自测 9/9 PASS、等 GPU 窗口**。
本机无 GPU（strata 占两张 P100 各 15.3 GB），未跑任何设备侧测量。

## 1. 改了什么（只改 `engine/cuda/model_gpu2.cu`）

md5 三方对比：

| 位置 | md5 | 行数 |
|---|---|---|
| 本地（改前） | `08d4e513230ea7ef7a28369f19e8a0d6` | 4378 |
| 本地（改后） | `86389b43307738871365c2ebce47041e` | 4500 |
| 目标机 `~/orith-bench/engine/cuda/model_gpu2.cu` | `86389b43307738871365c2ebce47041e` | 4500 |

`matvec.cu` / `moe_fused.cu` / packer / `SASS_GUARD` 阈值 **一个字节未动**（`matvec.cu` 仍是
`e078e4b397b13f0c20e753d154dd31d0`）。CRLF 全程保持：4378 → 4500 行，`CRLF=4500 / bare_LF=0`
（补丁脚本 `tmp/g25/patch_g25.py` 逐条断言 `hits==1`，并断言改写后仍是纯 CRLF）。

改动的函数（点名前逐条 grep 确认唯一命中的行）：

1. `TA_*` 枚举尾部 + `ta_name[]` —— 新增 6 段：
   `moe_x_dispatch` / `moe_x_gate` / `moe_x_up` / `moe_x_act` / `moe_x_down` / `moe_x_wacc`。
2. `g6_moe()` 的 **`leg_ind` 分支**（原 3793-3858）—— 6 个 `ta_begin/ta_end` 窗口，全部包在
   `if (g->ta_on)` 里；gate / up / act 三段严格 begin-end 成对，`rc != 0` 时也不会留半开窗口。
3. 新增 `g25_force_nslab()`（在 `g6_moe` 之前）+ `leg_ind` 里的 `nslab` 覆盖，
   `ORNITH_FORCE_NSLAB=1..8`，只改 `grid.y`，**首次触发时打印
   `INFO|g25_force_nslab|...|accuracy=NOT_GUARANTEED|diagnostic_only`**。
4. `g8_lin_hit()` / `g8_lin_mark()` / `g8_lin_reset()` / `g8_lin_report()` + `LIN_MAX`
   —— 见 §3（`--launch-inventory` 少算 80 次的根因）。

### 为什么**没有** `moe_x_zero`
`moe_zero`（`TA_ZERO`）已经存在，且在**两个分支共用的** `cudaMemsetAsync` 上，已经在 `busy` 里。
再开一个 `moe_x_zero` 会把同一区间记两遍，直接破坏 `Σ段 == busy`。G25 缺的是那 6 个，不是第 7 个。
装完后 `moe_zero → moe_x_dispatch` 之间剩下的是"memset 结束到第一个 launch"的真实 host 间隔。

## 2. 恒等式离线自测（`tools/g25_ta_identity.c`，目标机 gcc 编译运行）

纯 host C、无 CUDA。merge 循环逐行照抄 `ta_flush` 的 `---- (b) timeline merge`。
合成轨迹的 BEFORE 版本**精确复现 G23**：`gap moe_zero→moe_shexp = 10.834 ms/token, n=40`
（顺带复现 `moe_zero 0.246 / moe_shexp 0.802`，与 G23_SEG 一致）。

```
G25_ID|before|gap=moe_zero->moe_shexp|ms_per_token=10.834|n=40
G25_ID|check=before_gap_moe_zero_to_shexp_is_G23|10.834|PASS
G25_ID|check=before_identity_sum_seg_eq_busy|0.000000|PASS
G25_ID|check=before_busy_excludes_the_expert_block|10.834|PASS
G25_ID|check=after_identity_sum_seg_eq_busy|0.000000|PASS        <- 装完新段恒等式仍成立
G25_ID|check=after_idle_eq_span_minus_busy|0.000000|PASS
G25_ID|check=after_gap_moe_zero_to_shexp_is_zero|0.000000|PASS   <- 那条 gap 消失
G25_ID|after|largest_gap=moe_zero->moe_x_dispatch|0.339         <- 无 gap 再超过 2 ms
G25_ID|check=after_x_plus_between_equals_the_old_gap|0.000000|PASS <- 账全平
G25_ID|check=after_busy_grew_by_exactly_the_new_segments|0.000000|PASS
G25_ID|after|pre=0.003|span=19.359|busy=17.560|idle=1.799|post=0.212|resid_pct=0.00|busy_frac=0.907
G25_ID|check=after_resid_under_2pct|PASS
G25_TA_IDENTITY|cases=9|fails=0|status=PASS
```
（绝对时长是**合成**的，只证明记账不变式；真实切分只有 P100 能测。）

## 3. `G23_INV|total=1200 vs counter=1280` 的 80 次——查清了

**不是 7 个 site 漏算，是第 8 个 site 被行号上限吞掉了。**

`LIN_MAX` 原来是 **4200**，而 `model_gpu2.cu` 有 **4378 行**，`--launch-inventory` 的 site id
就是 `__LINE__`。`g8_prof_cnt()` 照常给 `launch=` 加数，`g8_lin_hit()` 对 `line >= LIN_MAX`
直接 `return`，于是：

> `g6_moe:4259` `G8_CNT(g, G8B_REDUCE, 2)` —— **2 × 40 层 = 80**。正好是差额。

算术闭合：7 个 site 每层 30 次（memset 1 + dispatch 1 + GU 3 + down 1 + wacc 1 = 7/卡 ⇒ 14，
route 2/卡 ⇒ 4，shexp 6/卡 ⇒ 12）× 40 = **1200**；加 reduce 2×40 = **1280** 全部对上 `launch=1280`。

修法（`model_gpu2.cu` 内，3 处）：
- `LIN_MAX` 4200 → **8192**；
- `lin_drop` 计数器：超界的 site 现在**自报**，`LAUNCH_INV|` 行尾追加
  `|lin_max=8192|dropped=%ld`，且 `dropped != 0` ⇒ `status=FAIL`，另打一条
  `LAUNCH_INV|WARN|dropped=...`。以后再涨过上限，缺的 launch 会自己喊，而不是变成 6% 的哑谜；
- `lin_reset` 从"整表 6 个 memset"改为只清 `[lin_lo, lin_hi]` 用过的行号区间（`LIN_MAX` 翻倍后
  每 token 的 memset 成本仍与原来同量级，不破坏注释里"one 100 KiB memset"的承诺）。

## 4. 对 24 GB/s 的预判（待裁决，不是结论）

先把已有数字摆平（G23_INV 的 `dev_us` 是每个窗口的平均设备时间，窗口=相邻两个 site 之间）：

| 窗口 | 每层每卡 dev | ×80 |
|---|---|---|
| `g6_moe:3828` gate+up+swiglu | 46–49 µs | 3.7 ms |
| `g6_moe:3844` down | 27.9 µs | 2.2 ms |
| `g6_moe:3810` dispatch | 37.7 µs | **3.0 ms** |
| `g6_moe:3580` memset | 31.5 µs | **2.5 ms** |
| `g6_moe:3854` wacc | 7.5 µs | 0.6 ms |

两个反常：a) gate+up（两份 590 KB × 4.08 专家 ≈ 4.8 MB）只用 46 µs ⇒ ≈105 GB/s，**比
micro-bench 的 S1 prodr8w8 48.8 GB/s 还快**；b) 一个 `<<<1,32>>>` 的 dispatch 和一个 8 KB 的
memset 各占 37.7 / 31.5 µs 设备时间。⇒ **那 10.8 ms 里大约有一半不是 GEMV 的内容。**

**预判排序：候选 3（每 launch 固定成本 / 串行链）领跑，候选 2 次之，候选 1 最不像。**
- 480 次专家 launch/token（6 × 80）。若真 GEMV 内容只有 ~5.9 ms，剩下的 ~4.9 ms / 480 ≈
  **10 µs 每次 launch 的固定开销**——正好解释 10.8 ms 而不是 24 GB/s 的带宽故事。
- 候选 2 只能解释 **2 倍**（micro S1 prodr8w8 48.8 → 最优 r2w2 118 = 2.4×），而实测 24 比 48.8
  还低一半，所以几何顶多是次要项。另注：`_ind` 的 (r, wpb) = (`--rows-per-warp` 默认 **8**, 编译期
  `WARPS_PER_BLOCK=8`)，S1 最优 r2w2 / S3 最优 r4w1（G22）**都拿不到**，因为 r 可调、wpb 不可调；
  且 gate/up 与 down 共用同一个 `opt.rpw`，而它们的 micro 最优本来就不一样。
- 候选 1（8 个 slab 空跑）：废块在 `slot >= nslab || slot >= d_cnt[0]` 处一次 load 就退，每层每卡
  ~4 个废块 vs ~33 个活块；**最多 30% 量级，撑不起 2 倍**。

## 5. 窗口里怎么裁决（三条命令，全部只读 + 只测量）

```bash
B=~/orith-bench/engine/cuda/bin/ornith-gpu2
export CUDA_VISIBLE_DEVICES=1,2

# (a) 装好的仪表本身：新 6 段 + 恒等式 + gap 表
$B --model ... --tokens 20 --time-account=2 2>&1 | tee /tmp/g25_ta.log
#   判据：Σ段==busy（TIME_ACCT|check=OK, resid<2%）、
#         gap moe_zero->moe_shexp 从 10.834 掉到 <2 ms、
#         Σ(moe_x_*) ≈ 10.834 - Σ(小 gap)
grep -E 'TIME_ACCT|TIME_ACCT_GAP|moe_x_' /tmp/g25_ta.log

# (b) 候选 1：8 个 slab vs 4 个 slab，唯一变量是死块数
ORNITH_FORCE_NSLAB=8 $B ... --time-account=2   # 现状
ORNITH_FORCE_NSLAB=4 $B ... --time-account=2   # 差 = 死块成本
#   若 moe_x_gate/up/down 几乎不变 ⇒ 候选 1 排除
#   注意 FORCE_NSLAB<实到专家数会丢专家（准确率不保证），只看时间，不取输出

# (c) 候选 2：r 轴（wpb 固定 8，这是 `_ind` 的编译期常数）
for R in 8 4 2 1; do $B ... --rows-per-warp=$R --time-account=2; done
#   逐段看 moe_x_gate/up（S1 形）与 moe_x_down（S3 形）各自的最优点
#   —— 若两者最优点不同，就证明"一个 opt.rpw 服务两个形状"是设计缺陷

# (d) 候选 3：直接读新段的 starv 列（TA 表的 host/dev/starv）
#   starv 大 ⇒ host 晚了（发射受限，CUDA graph / 融合有效）
#   host ≈ dev 且 Σ(moe_x_*) 明显小于 Σ(launch 数 × ~10 µs) ⇒ 卡在忙、纯串行链
#   最省事的交叉验证：--launch-inventory 的 dev_us（现在 dropped=0 了）逐 launch 平均
```

另：`--launch-inventory` 的 `LAUNCH_INV|total` 现在应当 = `counter` = 1280（`status=PASS`,
`dropped=0`）。**这条也是本次改动的判据**：若窗口里还看到 `dropped != 0`，说明文件又涨过 8192 行。

## 6. 目标机证据三件套

```
# 1) 远端 md5（与本地逐字节一致）
86389b43307738871365c2ebce47041e  ~/orith-bench/engine/cuda/model_gpu2.cu
e078e4b397b13f0c20e753d154dd31d0  ~/orith-bench/engine/cuda/matvec.cu      <- 未动
ec6a58f330b55a31a18d3780428f174e  ~/orith-bench/tools/g25_ta_identity.c

# 2) make -f Makefile.g6 -j4 all  →  BUILD_RC=0（14:10 重建 ornith-gpu2）
总计 86404
-rwxrwxr-x 1 yu yu  9155992 11月27日 13:18 g14-selftest
-rwxrwxr-x 1 yu yu  9234760 11月27日 13:18 g15-selftest
-rwxrwxr-x 1 yu yu 19024768 11月27日 13:18 g20-scan
-rwxrwxr-x 1 yu yu  1030680 11月27日 03:11 g7_reduce_probe
-rwxrwxr-x 1 yu yu 19071104 11月27日 13:18 g8-selftest
-rwxrwxr-x 1 yu yu  6112232 11月27日 08:55 gpu-selftest
-rwxrwxr-x 1 yu yu  4462088 11月27日 02:07 ornith-gpu
-rwxrwxr-x 1 yu yu 20360152 11月27日 14:10 ornith-gpu2          <- 新

# 3) SASS_GUARD（静态，无需 GPU）
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|q4k_ind<8,8> delta<=96 (tracked=2766)|instr=2826|delta=60|status=PASS
SASS_GUARD|q4k_ind<2,2> delta<=96 (tracked=348)|instr=414|delta=66|status=PASS
SASS_GUARD|q6k_ind<2,2> delta<=96 (tracked=396)|instr=396|delta=0|status=PASS
SASS_GUARD|summary|status=PASS
```

**没做的**：g1 23/23、g4 46/46、BARE 32-token EQUAL——都要 P100，窗口里才能跑
（`ORNITH_DUMP_DIR=/tmp/dump-g2`）。P100 一直被 strata 占着（1、2 号卡各 15.3/15.4 GB）。
