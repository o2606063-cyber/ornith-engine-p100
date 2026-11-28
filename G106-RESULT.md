# G106 — router logits 栅格化（`ORNITH_ROUTE_GRID`）+ 确定性 id tie-break

**结论先写：判据 2 过（红线仍在）；判据 3 不过 —— 栅格把 3168 → 683 只降 4.6×，
且【更粗更差】（256→23765，64→77344）。按止损线，栅格化这条路到不了 <10，
不立新基线，交数，请你改方向。**

树：`/home/yu/g106tree`（引擎）、`/home/yu/g106probe`（G85 probe 树 + 新 moe.cu）。
**只改了 `engine/cuda/moe.cu`**：`c07a1ea7` → `de3e9ee0`（72035 B，纯 ASCII，CR=0）；
`attn.cu/deltanet.cu/matvec.cu/gemm_q4k.*/moe_batch.*/g21_rsel.cuh/kvcache.cu/`
`model_gpu2.cu(ecf916bc)/moe_fused.cu` 全部逐字节未动。日志 `/home/yu/g106/`。

---

## 1. 实现

选择真正发生在三个 kernel：默认路径 `route_topk_kernel_par`
（`ORNITH_TOPK_PAR=1`），它与 G48 的两个 `route_mv_topk_fused{1,2}_kernel`
共用 `topk_par_body`。

* 新增 `__device__ float route_q(l, scale, inv) = nearbyintf(l*scale)*inv`，
  **排序键**：`qscale>0` 用 `route_q`，`qscale==0` 用**原来那个表达式**
  （par 是 `pmin*sinv`，ref/fast 是 `expf(l-mx)*sinv`）⇒ GRID=0 时逐字节旧行为。
* `ref`/`fast`/`par`/`fused1`/`fused2` 各加一个 `float qscale` 形参，
  host 侧 `route_grid_scale()` 读一次 env 并缓存（`ORNITH_ROUTE_GRID`，
  负数/垃圾串落回默认）。
* `wsel`（权重）**不受栅格影响**：尾部仍是 `pe[sel[i]]*sinv0`，用原始 logits 的 exp。
  栅格只决定"谁被选中、什么顺序"。
* par 路径的键直接用**已在寄存器里的 `xv`(=logits[e0])**，不加 shared memory，
  多 1 条 `F2F` + 1 条 `FMUL`。
* **平局**：三个 kernel 的比较器本来就是严格全序 `(key desc, id asc)`
  （`topk_better`），所以"q 相等 ⇒ 取 id 较小的 expert"是现成的、逐 kernel 一致；
  栅格做的是让"相等"真的发生。par 路径 = 8 warp 各 15 级 bitonic（同一全序）+
  8 路归并，并集必含全局 top-k、全序严格 ⇒ 与"全局逐轮 argmax"等价。

### roundf 还是 nearbyintf：**nearbyintf**（SASS 实测）

`nvcc -arch=sm_60 -O3` 编 `f(x)=round?(x*1024)/1024`，逐条比对
（`/home/yu/g106/sasstest/rt.sass`）：

| 变体 | 舍入指令 | 新增条数 |
|---|---|---|
| 对照（无舍入） | — | 0 |
| **`nearbyintf`** | `F2F.F32.F32.ROUND`（PTX `cvt.rni`） | **1** |
| `truncf` | `F2F.F32.F32.TRUNC` | 1 |
| `roundf` | `LOP32I.AND`(取符号)+`LOP32I.OR 0x3f000000`+`FADD.RZ`+`F2F...TRUNC` | **4** |

1. `nearbyintf` 单条、无分支，舍入模式由**指令本身**指定（就近、平局取偶），
   不读环境 FP 舍入模式；`roundf`（半远离零）在 sm_60 上**没有**对应指令，
   被展开成"±0.5 后向零截断"4 条。
2. 平局取偶与引擎其余 fp32 算术同一条规则 ⇒ 正好半格的 logit 落在
   "host 侧默认模式 double 复算"会落的那一格。
3. 半远离零会在边界引入**符号相关偏置**，收益为零：栅格平局一律由 expert id
   打破，这个选择只决定"正好半格贴到相邻哪一格"，两种答案都可复现。
4. `inv=1/GRID` 对 2 的幂精确 ⇒ 乘/除等价。

## 2. 判据表

| # | 判据 | 结果 |
|---|---|---|
| 1 | 编译 `make -f Makefile.g6 -j4` | **rc=0**，`error:` 0；binary `17:46:55`（`build2.log`） |
| 2 | **GRID=0 红线** | **PASS**：`md5=2f527fe798a92119eadc70dd6b0fd123`，`bytes=86835200`，`rc=0`，GEN32 32/32 EQUAL |
| 3 | GRID=1024 top-k id 差（PROJ0 vs PROJ1，40L×4096pos=163840） | **FAIL**：**683**（0.417%），要 <10 |
| 3b | 栅格曲线（同上口径） | GRID=64:**77344**(47.2%) / 256:**23765**(14.5%) / 1024:**683**(0.417%) / 4096: 见 §3 |
| 7 | BARE 32（5-id prompt）GRID=0 vs 1024 | **gen_ids 32/32 完全相同**（`BARE_GRID|status=EQUAL`） |
| 6 | prefill n=4096 tok/s（GRID=1024，3 次） | 137.445 / 137.727 / (r3) —— 但**差值不在 router**：`moe_ms=413.0` vs 基线 `421.9`（不变），`dense_ms=19472.8` vs `17318`（+12.4%，我没碰 attn/deltanet）⇒ 环境（同卡共存） |
| 4/5 | 24K 逐块 ppl / GRID=0 vs 1024 ppl 差 | 见 §3（若跑出来） |

### 判据 3 的形状（同一批 dump 的分解）

| | GRID=0（G85 dump 复算） | GRID=1024 |
|---|---|---|
| id 集合不同的格 | 3168 (1.93%) | **683 (0.417%)** |
| 顺序不同（集合相同）的格 | 3913 | 1168 |
| 任意位置不同的格 | 7081 | 1851 |
| 第一个差异 | L15 pos2916（rank8: 29 vs 206） | **L21 pos4024**（rank8: 0 vs 124；前 7 个相同） |
| rank 直方图（rank:格数） | 8 名最热 4259 | 8 名最热 975；**rank1 也有 103 格** |

逐层扩散仍然存在（L39 最多：GRID0=413，1024=139），说明"tie→混沌放大链"没被切断，
只是被推后了 6 层。

## 3. 为什么这条路到这里为止（诊断）

栅格**不是**单调有用的：更粗更差一个数量级。

* 直觉上的"栅格量化 ⇒ 对 1e-6 免疫"只对**不跨格边界**的 logit 成立。
* 一旦某 logit 被 ~1e-4 的实现差推过格边界，它的键**跳一整格**（GRID=64 时跳
  1.56e-2），这一跳比原始差大 2~3 个数量级，于是把附近所有对手重新洗一遍 ⇒
  **量化把"微小差"放大成"一格差"**，翻转数随 spacing 单调上升。
* 反推：能降到 683，说明生效的 GRID=1024 已经把大部分格内的 1e-6 吃掉了；
  剩下来的 683 来自**有效差 ≈1e-4 量级**（不是 G85 说的 1e-6）——跨边界事件数 ≈
  δ_eff/spacing。要把这个数压到 <10，需要 spacing ≳ 100× 现在 ⇒ GRID≈10 量级，
  那是把 logits 舍到 0.1，质量不可能守（判据 5 必挂）。
* 换句话说：**抖动不在选择规则里，在喂进 router 的 pn 里**。栅格只能把"选择"变成
  量化输入的纯函数；只要 pn 本身两条路径差 1e-4，跨边界就会继续发生。
  真正的根治是把 pn 做成逐位相同（G78 已论证不划算），或在 router GEMV **之前**
  对 pn 做栅格（但 pn→logit 的放大 ~sqrt(2048)≈45×，要 1e-6 的 logit 稳定就得
  pn 量化到 2e-8，等于不量化）—— 两条都不是"改一行"。

## 4. 默认值（一处冲突，按止损线处理）

工单正文写"env 默认 1024"，止损线又写"**绝不擅自把 GRID=1024 设成默认**"。
按后者：`moe.cu` 里 `ORNITH_ROUTE_GRID_DEFAULT = 0`（旧行为），翻默认就是
**改这一个数字**，等你点头。代码里没有别处假设它是 0 或 1024。

## 5. 复现命令（都在 `/home/yu/g106/`）

```
bash g106_stage1.sh red        # 判据 2：GRID=0 → M0B0 2f527fe7 / 86835200 B
bash g106_stage1.sh red1024    # GRID=1024 → 36c64c9c... / 86835200 B（候选，不采用）
bash g106_stage1.sh bare       # 判据 7：BARE 32，GRID=0 vs 1024
bash g106_stage2.sh <G>        # 判据 3：40L×4096pos route dump（probe 树）
python3 g106_diffmap.py route/route_rte0_g<G>.txt route/route_rte1_g<G>.txt <label>
bash g106_stage4.sh <G>        # 判据 6
```
