# G24: MTP (`blk.40`) feasibility audit —— 只审计，不写内核

**范围**：只回答"能不能做、做出来多快、正确性靠什么保证、怎么分阶段"。本文不改任何
`.cu/.cuh`，不碰 `matvec.cu` / `moe_fused.cu` / packer / `SASS_GUARD`。

**一句话结论**

> **技术上可行**：没有一条硬约束把 MTP 拦死。显存够（每卡 +0.33 GiB / 余 4.6 GiB），
> delta-net 状态可以按要求串行推进（0.90 ms/位置），`blk.40` 是 full-attn 块因而
> **草稿侧完全没有循环状态**。
> **但经济性只有一半把握**：k=4 一趟在我的保守账上是 **62–83 tok/s**，最好情况
> **71–107 tok/s**，基线是 **66.2**。胜负完全由**接受率 τ** 决定，而 τ 是我们
> **一个数都没有**的。所以：**最大的风险不是工程，是 τ**。它可以在**零新内核**的
> 前提下用两天测出来，必须先去测，再决定是否动 kernel。

**审计结论分级**

| 项 | 判定 | 依据 |
|---|---|---|
| `blk.40` 是 full-attn 还是 delta-net | **full-attn**（几何与 L3/7/…/39 完全一致） | §1.4 |
| 草稿侧有没有循环状态 | **没有**（无 `ssm_*`），草稿链就是 1 层 KV 解码 | §1.4 |
| 验证趟能否做成 k 行批处理 | 能，但 delta-net 有**两段必须串行**（conv、state） | §2.1 / §3(h) |
| 状态回滚 | **必须处理**，KV 无代价、delta-net 状态有代价（0 ~ 2.4 ms） | §3(h) |
| 位等价能否达到 | 能，但要守住 **8 条**不再断言里没有的东西 | §3 |
| 显存 | **够**：每卡 +0.33 GiB，余量 4.6 GiB | §2.6 |
| 硬约束（拦死项） | **无**。唯一"软拦死"是 τ < 1.6(k=3)/2.2(k=4) 时净亏 | §5 |

---

## 1. 算法：Qwen/NextN 式 MTP 的确切前向

### 1.1 记号

| 符号 | 含义 | 值 |
|---|---|---|
| `ne` | `n_embd` | 2048 |
| `nv` | `n_vocab` | 248320 |
| `h_p` | 主模型第 p 个位置**最后一层输出的 hidden**（residual 流，进 `output_norm` 之前） | `[2048]` fp32 |
| `e_t` | `token_embd[t]`（F32 gather 后） | `[2048]` fp32 |
| `W_head` | 共享 `output.weight` | `[248320, 2048]` Q6_K |

`h_p` 的取点很关键：它是 `model_gpu2.cu:4292`（`g->n_used = pos+1`）之后、`orn_rmsnorm(x,
d_outnorm, ...)`（`:4302`）**之前**的 `dc->x`，也就是 `--dump-cuda` 的 `L39_h`。
不是 `output_norm` 之后。

### 1.2 一步 MTP 的 6 个 stage（形状逐条）

设输入是「主模型 hidden `h_in` `[2048]`」+「下一个 token 的 embedding `e_in` `[2048]`」：

| # | 运算 | 形状 | 说明 |
|---|---|---|---|
| M1 | `eu = RMSNorm(e_in; enorm_w, eps)` | `[2048]` | **`nextn.enorm` 作用在 embedding 那一半**（名实相符） |
| M2 | `hu = RMSNorm(h_in; hnorm_w, eps)` | `[2048]` | **`nextn.hnorm` 作用在 hidden 那一半**（名实相符） |
| M3 | `c = concat(eu, hu)` | `[4096]` | 顺序：**embedding 在前，hidden 在后**（前 2048 = `enorm(e)`，后 2048 = `hnorm(h)`），即 Qwen3-Next 的 `cat([e, h])`<br>⚠️ **G33 实测（n=100/段×3 段）：本表此前的写法是错的。** 四格对照：`[hnorm(h),enorm(e)]`=3/300、**`[enorm(e),hnorm(h)]`=234/300（唯一正确）**、`[enorm(h),hnorm(e)]`=5/300、`[hnorm(e),enorm(h)]`=133/300。 |
| M4 | `x = eh_proj · c` | `[2048, 4096]·[4096] -> [2048]` | Q4_K，`[ne_out, ne_in]` = `[2048, 4096]` |
| M5 | 一个**完整 decoder block**（与 L3/7/…/39 同构）：`attn_norm -> full-attn(GQA 16/2, hd=256, IMRoPE) -> +resid -> post_attention_norm -> MoE(256 选 8 + shared expert) -> +resid` | `[2048]` | 位置 = 该 token 在主序列里的位置 |
| M6 | `o = RMSNorm(x_out; shared_head_norm_w, eps)`；`logits = W_head · o` | `[248320]` | **共享** `output.weight`，不新增权重 |

命名容易搞反：**`enorm` 这个张量实际作用在 hidden 那一半，`hnorm` 实际作用在 embedding 那一半**
（张量名与直觉相反，但**这是 G32 实测确认的**：norm 归属按 M1/M2 接，只把 M3 的顺序改成
embedding 在前，`a` 就从 0.0075 跳到 0.6753）。反过来接在这套权重上是"自洽但错误"的——张量
都对得上、loss 都算得出，只是接受率会掉到接近 0。§4 S1 有一条专门抓这个的判据。

> ⚠️ **G32 教训（2026-11-27）**：本节 M3 的顺序最初写反，导致 G32 第一轮测出 `a=0.0075`
> 并据此误判"MTP 头太弱、路线放弃"。**根因是文档，不是模型。**
> 以后凡"接受率接近 0 但张量形状全对"的现象，**先怀疑 concat 顺序/norm 归属，再怀疑模型能力**。

### 1.3 k 个 token 的递归关系

草稿链（drafting）是**严格串行**的，因为第 j 步的输入依赖第 j−1 步的输出 token：

```
state:  h^mtp_0 = h_p                     (主模型最后一个已接受 token 的 hidden)
        t_1     = argmax(logits_p)         <- 复用主模型已经算过的 logits，免费
for j = 2 .. k:                            <- 需要 k-1 次 MTP 前向
        h^mtp_{j-1} = MTPblock( h^mtp_{j-2}, e_{t_{j-1}} ) @ pos = p+j-2
        logits      = W_head · RMSNorm(h^mtp_{j-1})
        t_j         = argmax(logits)
输出候选:  d_1 = t_1, d_2 = t_2, ..., d_k = t_k
```

三个必须写死不靠猜的细节：

1. **第 2 步起的 hidden 输入是上一 MTP 步输出的 hidden**，不是主模型的 `h_p` 反复用。
   用错的话第一步对、第二步往后全错，accept 曲线会呈现"只有第 1 个位置接受"的怪形状。
2. **`e_in` 一定是"当前草稿 token"的 embedding**：第 j 步喂 `e_{t_{j-1}}`（预测 `t_j`），
   所以第 j 步的 attention 位置是 `p+j-2`（因为 `t_{j-1}` 在序列里占位置 `p+j-2`）。
3. **MTP 块有自己的 KV cache**（1 层，`[n_ctx][2*256]` fp16）。它 attention 的是
   **MTP hidden 序列**，不是主模型的 KV。这条不影响正确性（见 §3.4），只影响 τ。

### 1.4 `blk.40` 是 full-attn 层，不是 delta-net 层

判据（四条独立、互相印证，全部来自张量集本身）：

1. 有 `attn_q [2048,8192]` + `attn_k [2048,512]` + `attn_v [2048,512]` + `attn_output
   [2048,4096]`——这正好是 `model.c:107-113`（full-attn 分支）的完整张量集。
   delta-net 层走 `model.c:116-122` 分支，用的是 `attn_qkv [2048,8192]`（q2048+k2048+v4096
   拼接，**语义完全不同**）+ `attn_gate` + `ssm_conv1d/ssm_a/ssm_dt.bias/ssm_alpha/ssm_beta`。
2. **没有任何 `ssm_*` 张量**，也没有 `attn_qkv`/`attn_gate`。而 delta-net 层的
   `ssm_a / ssm_dt.bias / ssm_norm` 是**未量化 F32 向量**，GGUF 里一定存在，缺了就是
   缺了，不是量化掉了。
3. 几何：`attn_q` 的 8192 = `2 × n_head(16) × head_dim(256)`（q + output-gate，
   **head-interleaved**，见 `attn.cuh:9-13`）；`attn_k/v` 的 512 = `n_head_kv(2) ×
   head_dim(256)`。与 `hp`（`ornith.h:104-106`）的 16/2/256 逐位吻合，与 10 个
   full-attn 层的 GQA 8:1 完全一致。
4. `attn_q_norm`/`attn_k_norm` 是 `[2048]`（= per-head RMSNorm 的 weight 按 head 复制），
   只有 full-attn 层和前 3 个 stage 的 delta-net 才没有 per-head norm；delta-net 的
   q/k norm 是 `1/sqrt(sum v^2 + eps)` 的裸公式、没有 weight（`deltanet.cuh:101-105`）。

**推论（很重要）**：草稿侧**完全没有循环状态**。`blk.40` 的 attention 是 KV cache
（`kv.cu` 的 `(layer,pos)` 寻址），MoE 是无状态的。所以 §3(h) 的"状态回滚"问题
**只存在于主模型的验证趟**，草稿链一行回滚代码都不需要。

---

## 2. 成本模型：k=4 一趟的确切时间与显存

### 2.1 标定：把 61 GB/s/卡 对准实测 15.1 ms

你的要求是用 **61 GB/s/卡**（有效带宽，不是峰值 406）而不是"bytes/峰值"。我先用
这一条把模型标定到实测上，标不住的模型后面所有结论都不用看。

每卡每 token 的实际搬运（G18 §26.2 实测分解 + lm_head）：

| 段 | 每卡 MB/token | 来源 |
|---|---|---|
| dense（40 层 attn/dn 投影、GEMV 权重） | 411.2 | G18 §26.2 `TOTAL 474.64` − `dn_state 63.41` |
| 主模型 lm_head（`nv/2` 行） | 208.6 | 417.18 MB / 2 |
| 活跃专家（8/256 × 40 层 + shared） | 260.0 | 0.52 GB / 2 |
| **`dn_state` 状态流量（不是权重，**每个位置都重复**）** | 63.4 | G18 §26.2 |
| 合计 | **943.2** | 943.2 / 61 = **15.46 ms** vs 实测 **15.1 ms** |

标定结论：**61 GB/s/卡 的字节模型比实测保守 +2.4%**（或者说实测有效带宽是
62.5 GB/s/卡）。可用。下面把 `dn_state` 换成 STATE7 的实测值（0.556 ms，不是按字节算
的 1.04 ms）后：

```
T_verify(k) = (620 + 260·k) / 61  +  0.90·k     [ms，每卡字节 / 61 MB/ms]
              ^^^^^^^^^^^^^^^^^^     ^^^^^^
              "读一次"的项            "每位置都重复"的串行项
  k=1: 14.43 + 0.90 = 15.33 ms   （实测 15.1，模型 +1.5%）
```

其中 `620 = 411.2 (dense) + 208.6 (lm_head)` 是**一趟只读一遍**的部分（k 行批处理
复用同一份权重），`260·k` 是专家（每个位置路由不同，**不能复用**），`0.90·k` 是
delta-net 的**两段串行**：

- `dn_state` 0.556 ms/token（STATE7 实测，30 层 × 18.5 µs）——必须串行，理由见 §3(h)
- `dn_conv` 0.339 ms/token（G18 §26.2）——**这条你漏了**：`conv_state` 也是循环状态
  （`deltanet.cu:1255` 把 `cache->conv_state` 同时当输入和输出，原地移位），所以
  causal conv1d 也必须按位置串行推进。

### 2.2 草稿成本：每次 3.8 ms，且它**几乎全是 lm_head**

单次 MTP 前向的每卡字节：

| 项 | 每卡 MB | 备注 |
|---|---|---|
| MTP dense（`attn_q 9.0 + k 0.56 + v 0.82 + out 4.5 + qn/kn + eh_proj 4.5 + shexp/gate_inp 3.2 + norms`） | 11.9（TP2 切） / 23.7（复制） | 22.6 MiB |
| MTP 活跃专家 8/256 | 8.2 | 498 MiB × 8/256 = **16.3 MB**（总量），不是 30 MB |
| **共享 lm_head（全量重读）** | **208.6** | 417.18 MB |
| 合计（TP2） | **228.6** | **3.75 ms** |

> **对账**：你在任务书里写"每次 MTP 层 8/256 专家（~30 MB）"。按 GGUF 表算
> `(144+144+210) MiB × 8/256 = 15.56 MiB = 16.3 MB`。30 MB 大概是把它当成 16/256 或者
> 三段重复计了一次。**这个修正对结论无害**（3.75 → 3.94 ms，1%），但顺手对一下。

**真正的成本杀手不是 MTP 层，是 lm_head**：456 MB 里有 417 MB 是 lm_head。草稿是
自回归的，第 j 个草稿 token 的 argmax 必须在第 j−1 个 token 定下来之后才能算，所以
**k 次草稿 = k 次 417 MB 的 Q6_K GEMV**，无法合并。这一条是下面和你的 93 tok/s
对不上的头号嫌疑（§2.5）。

**一个免费的减项**：`d_1` 不需要 MTP 前向——它就是主模型最后一个位置已经算好的
`argmax(logits_p)`（同一份 logits，已经在 15.1 ms 里付过钱了）。所以**只需付 k−1 次**
草稿。两条账都列在下面（A = `d_1` 免费 + 状态乒乓，B = k 次全付 + 回滚按最坏算）。

### 2.3 `T_verify(k)` / `T_draft(k)`

| k | `T_verify` ms | 其中 dense 一次 | 专家 ×k | delta-net 串行 ×k | `T_draft` A (k−1 次) | `T_draft` B (k 次) |
|---|---|---|---|---|---|---|
| 1 | **15.33** | 10.16 | 4.26 | 0.90 | 0 | 3.75 |
| 2 | **20.49** | 10.16 | 8.52 | 1.80 | 3.75 | 7.50 |
| 3 | **25.65** | 10.16 | 12.79 | 2.70 | 7.50 | 11.25 |
| 4 | **30.81** | 10.16 | 17.05 | 3.60 | **11.25** | **15.00** |

`T_rollback`：0 ms（状态乒乓，§3(h) 方案①）/ **+2.4 ms**（快照-恢复-重推，方案②）。

```
T_iter(k=4) = 30.81 + 11.25 = 42.1 ms  ... A
T_iter(k=4) = 30.81 + 15.00 + 2.4 = 48.2 ms  ... B
```

### 2.4 等效 tok/s（`tokens/iter = τ + 1`，贪心下"最后一个位置的白送 token"是必然的）

基线 **66.2 tok/s = 15.1 ms/token**。粗体是跑赢基线的格子。

| k | τ=2.0 A / B | τ=2.5 A / B | τ=3.0 A / B | τ=3.5 A / B |
|---|---|---|---|---|
| 1 | τ≤1 | — | — | — |
| 2 | **123.5** / **98.4** (T=24.3/30.5) | — (τ>k) | — | — |
| 3 | **90.2** / 76.0 (T=33.3/39.5) | **105.3** / **88.7** | **120.3** / **101.4** | — (τ>k) |
| 4 | **71.1** / **62.2** (T=42.1/48.2) | **82.9** / **72.6** | **94.8** / **83.0** | **106.6** / 93.4 |

读法：

- **k=4 在 τ=2.5 是 72.6–82.9 tok/s，不是 93。** 93 要么意味 k=3（我的 k=3/τ=2.5
  给出 88.7–105.3，93 正好落在带里），要么意味 k=4 且 τ=3.5。
- **k=4/τ=2.0 的保守账是 62.2 tok/s —— 比基线还慢。** MTP 在 k=4 上是"要么 +25%，
  要么 −6%"的赌注。
- **k=2 是被低估的甜点**：同一份 τ 下永远比 k=4 快，因为第 3、4 次草稿的 3.75 ms 是
  **无条件支付的**（拒绝了也照付），而它只在一半的时候换回一个 token。

**N 之下的盈亏平衡（B 账）**：

| k | 平衡 τ | 等价"每步接受概率" p（iid，τ=Σp^i） |
|---|---|---|
| 2 | **1.02** | p ≈ 0.62 |
| 3 | **1.61** | p ≈ 0.70 |
| 4 | **2.19** | **p ≈ 0.77** |

公开的 NextN 类实现在同规模 MoE 上的首 token 接受率大致 70–85% ⇒ **k=4 的 77% 门槛
是踩在线上**，k=2/k=3 才是安全区。

### 2.5 交叉验证：你的 93 和我差在哪

要把 τ=2.5 做成 93 tok/s，需要 `T_iter ≤ 3.5/0.093 = 37.6 ms`。我的两个边界是
**42.1（A）** 和 **48.2（B）**。缺口正好是下面三项之一或之几，按嫌疑排序：

| # | 可能的口径差 | 影响 |
|---|---|---|
| 1 | **草稿的 lm_head 被当成"一趟读一次"**（记 417 MB/iteration 而不是 417 MB/draft） | −11.3 ms（k=4）→ 落在 30.8+4.4=35.2 ms ⇒ **103 tok/s**。这是唯一能一下把数拉过 93 的单项 |
| 2 | 专家活跃切片用 ~30 MB 而不是 16.3 MB | +0.8 ms（无害） |
| 3 | delta-net 的**回滚**没计 | −2.4 ms |
| 4 | `dn_conv` 没算进"每位置串行" | −1.2 ms（k=4） |
| 5 | 把"接受率 2.5"当成"每趟出 2.5 个 token"而不是 3.5 个 | 这个方向相反，会把数**压低** |

**我的判断**：你的 93 最可能是 **k=3 的账**（88.7–105.3）或者 **k=4 但把草稿 lm_head
只算了一次**。这两条都不是算术错误，是**口径定义**问题——所以在开工前必须先把
"k 到底指几个验证位置、草稿付几次、τ 数不算白送 token"这四件事定死，否则后面所有
性能承诺都是空的。

### 2.6 显存：够，余量很大

每卡新增（TP2 切专家，dense 复制，与主模型同一套 128/128 切法）：

| 项 | 每卡 MiB | 说明 |
|---|---|---|
| MTP 专家 128/256 | 249.0 | 498 MiB / 2，与主模型 MoE 同切法 ⇒ 复用同一套 reduce 顺序 |
| MTP dense（含 eh_proj、4 个 norm） | 22.6 | 复制（TP2 也可以，11.3） |
| MTP 自己的 KV（1 层 × n_ctx × 1 kv-head/card × K+V fp16） | 32.0 | n_ctx=32768 时 |
| delta-net 状态**乒乓**（30 层 × 1 MiB × 2） | +30.0 | 见 §3(h) 方案① |
| delta-net `conv_state` 乒乓 | +3.0 | 96 KB/层 |
| k=4 的激活 + logits（k × 124160 × 4 B） | ~3 | 可忽略 |
| **合计** | **≈ 340 MiB = 0.33 GiB** | |

```
10.05 GiB + 0.33 = 10.38 GiB / 16 GB        （判据：< 15 GiB，STATE.md:907）
余量 ≈ 4.6 GiB
```

`lm_head` 已经常驻（每卡半张，`model_gpu2.cu:1806` `d_lmhead`），**MTP 不新增一个字节**。
**结论：显存不是约束，差了一个数量级。** 就算 MTP 完全不切（512 MiB 全放卡 0）也够。

---

## 3. 拒绝采样：位等价的确切条件

### 3.1 目标命题

> `--mtp=1` 与 `--mtp=0` 的 token 流**逐位相同**，当且仅当：验证趟第 j 个位置的
> 248320 维 logits 与**顺序解码**走到第 j 步时的 logits **32 位全等**（不是 1e-5）。

因为贪心接受判据是 `argmax(verify_logits_j) == draft_{j+1}`，而 `argmax` 是全序函数：
logits 逐位相等 ⇒ argmax 相等 ⇒ 接受/拒绝序列与"顺序解码自己生成的序列"完全一致 ⇒
接受的那些 token 就是顺序解码会生成的那些 token ⇒ 输出流相同。**这个蕴含是严格的，
没有概率成分**（采样下才有分布修正的问题，见 §3.6）。

### 3.2 你列出的 (a)–(d)：都成立，但都还不够细

| 你的条目 | 判定 | 补充到"可执行"的精度 |
|---|---|---|
| (a) k 个 query 用因果掩码，KV 只含 `prefix + 前 j−1 个候选` | ✅ 必要 | 注意 `attn.cu:626` 是 `nt = pos+1`，**含自身**。所以验证趟必须**先写全部 k 行 KV 再算 attention**，且第 j 行的 `nt = p+j+1`——与顺序解码的 `nt` 逐个相同。掩掉自身的写法会立刻错 |
| (b) delta-net 状态必须顺序串行推进，不能并行 | ✅ 必要，且**实测可承受** | 不止 `state`：`conv_state` 也是循环的（`deltanet.cu:1255` 原地别名）。两段都串行 = 0.90 ms/位置 |
| (c) RoPE 位置与顺序解码一致 | ✅ 必要 | `rope.cu` 的 table 支持 `n_tok=k`（`orn_imrope_table` 的 `n_tok` 参数），但要传 `pos4[sec*k + j] = p+j` 的 **k 列**；文本场景 4 个 sector 同值，仍必须是 k 列而不是 1 列复用 |
| (d) MoE 路由逐位置独立且与顺序解码一致 | ✅ 必要 | `route_topk` 给定相同 logits 是确定性的；但**批处理后的 router GEMV 必须每行累加序不变**（见 (e)），否则 logits 差 1 ulp → top-8 可能换人 → 后续全变 |

### 3.3 (a)–(d) 之外你可能会漏的项 —— 这些才是真正会漏的

**(e) 批处理 GEMV 的"逐行独立性"（最高风险项）**
`matvec.cu` 的 kernel 家族按 `ncols` 派发（`r<1,8>` / `r<2,4>` / `q6x` 等），
**行的索引会进入 block/thread 映射**。把 `nrows=1` 变成 `nrows=k` 时，如果为了填满
56 个 SM 而把 **K 维**再切一块、或者换了 tile，**求和顺序就变了**，得到的是 1e-6 级
差、不是 0。这正是 `dn_state` 当年"i 轴一开就改求和顺序"的同一类坑（STATE.md §26.5）。
**判据**：新 kernel 只能把 `k` 放在 `grid.y`/行循环的外层，**每行的 `(tile, lane,
accumulator)` 映射必须与 1 行版逐字相同**。这条不需要证明，只需要 A/B：同输入、
`nrows=1` vs `nrows=4`，取第 0 行 `memcmp`。

**(f) TP2 跨卡归约的逐行顺序**
`g6_reduce`（`model_gpu2.cu:2391`）把两卡 fp32 partial 相加。k 行时必须**逐行**做、
且加法树与 1 行版一致（`card0 + card1` 的顺序不能因为批处理变成树形）。MoE partial、
dense partial、shared-expert partial 三处都是。

**(g) KV 的 fp16 舍入与写入时机**
`ORN_KV_F16`（`attn.cuh:41`）意味着候选 K/V 落盘时被舍入一次。顺序解码里第 j 个
位置的 KV 也是这么舍入的 ⇒ 只要验证趟先写后算，数值逐个相同。**但**：如果为了
"k 行批处理"把 K/V 临时留在 fp32 直接算 attention，就绕过了这次舍入 ⇒ 非位等价。
必须走 `orn_kv_append` 同一条路径。

**(h) delta-net 循环状态**不是 `pos` 寻址的 ⇒ **回滚不免费**（这可能是全篇最容易被漏的一条）
KV cache 是 `(layer,pos)` 寻址（`kvcache.cu`），拒绝的候选行下一趟直接覆盖，**回滚成本 0**。
但 `cache->state`（`[v_heads][128][128]` fp32）和 `cache->conv_state` 是**原地累加器**：
验证趟推进了 k 个位置，实际只接受 A 个，必须把状态**倒回第 A+1 个位置的状态**。
两个可行方案：

| 方案 | 代价 | 备注 |
|---|---|---|
| ① 状态**乒乓缓冲**（S_prev/S_next 交替） | 显存 +30 MiB/卡、时间 **0** | 需要 `deltanet.cu` 新增一个 out-of-place 变体（**新导出函数，默认路径不动**）。逐元素算术不变 ⇒ 天然位等价 |
| ② 快照 → 恢复 → 重推 | 快照 30 MiB/卡往返 ≈ 0.5 ms + 重推 (A+1)×0.556 ms ≈ **2.4 ms** | 零新 kernel，纯 host 编排。作为方案①的兜底 |

**陷阱**：接受 A 个之后要保留的是"处理完位置 `p+A` 之后"的状态（因为白送的 bonus
token 占位置 `p+A+1`，它下一趟才需要被消费）。**保留 A+1 次推进，不是 A 次。**

**(i) delta-net 的 kernel 变体必须与顺序解码同一个 mode**
`ORNITH_DN_STATE2` 默认 7。验证趟如果为了 k 行另写一个 state kernel，即使算术"看起来
一样"，只要累加链/共享内存分块不同就是 1e-6。**必须复用 `orn_dn_state_var()` 原函数，
按位置调用 k 次**（这也正好是 (b) 的要求）。

**(j) 贪心 argmax 的并列规则**
`engine/src/sampling.c:9` `argmax_f32`：`if (v[i] > bv)`，**首个最大值胜出**。接受判据
**必须调用同一个函数**，不能"两卡各取 argmax 再在 host 比较"（那样并列时的语义取决于
比较多写法）。248320 维 fp32 里精确并列不常见，但"本来就该逐个相同，不该靠概率"。

**(k) `output_norm` 与 `shared_head_norm` 的行独立性**
`norm.cu` 的 `rmsnorm_kernel` 是"一个 warp 一行"、`row = blockIdx*8 + warp`，行之间
无交互 ⇒ `nrows=k` 天然逐位等价。**这条是免费的好消息**，不需要额外工作。

**(l) 位置/记账**
`model_gpu2.cu:4033` 有 `pos != g->n_used` 的硬闸，`g6_moe` 每层 route 回读、
`write_parity` 一行一个 token、`--dump-cuda` 的 `L%02d_h` 一行一个位置。验证趟会
一次产生 k 行，**这些记账与 dump/parity 的入口都要一起改**，否则 `--dump-cuda` 出来的
对拍文件会错位，而错位的对拍文件会让位等价测试**假通过**。这是最容易做出"看起来全绿"
的陷阱。

**(m) 候选 token 的 embedding**
主模型对候选 token 走 `g6_embed`（两卡同一份 dequant）。验证趟喂候选 token 时**必须
走同一函数**，不能为了抄近路用 host 侧 dequant float 上传。

**(n) `n_used` 与 KV 容量的前置条件**
`pos + k < n_ctx`（KV 与 `attn_ws` 都按 `n_ctx` 分配，`attn.cu:605-612`）。在 32768
上限跑满上下文时要留 k 的余量，否则验证趟最后几个位置会返回 `-14/-15`。
这不是正确性问题，是**会在长上下文里才炸的可用性坑**。

### 3.4 反向的一条"免死金牌"

**只有验证趟需要位等价。草稿可以任意不准。** 这是拒绝采样的全部力量：草稿函数好坏
只影响 τ，不影响输出分布。所以：

- MTP 的 KV 从空开始（不喂 prompt）⇒ 合法，只是 τ 掉一点。
- MTP 的 `eh_proj` 接错了半、`enorm/hnorm` 搞反 ⇒ 合法，只是 τ 掉到接近 0。
- 甚至"草稿 = 主模型上一轮 logits 的 argmax 重复 k 次"（一个纯 tail-copy 草稿）⇒
  合法，且 k=1 时接受率 100%。

**推论**：`blk.40` 的语义正确性**无法**用"与 CPU oracle 逐位相同"来证明（oracle 也是
我们自己写的，只能证明自我一致）。它唯一的验收口径是 **τ**。这直接决定了 §4 的阶段
排序。

### 3.5 可执行的判据（用现有工具）

现有工具盘点：CPU fp32 oracle（`--cpu-only`，`ormith-run`/`main.c`，`ngl=0`）、
`--dump-cuda DIR`（G0 tag 集：`embd`、`L%02d_norm/attn/postnorm/moe/h`、`L39_h`）、
`--dump-all-tokens`（默认**总是**写，`main_gpu2.cu:153`）、`--parity-out` + 
`tests/parity_compare.py`（L3 = 逐 token 全等是 gate）、`--ids`（直接喂 token id，
绕过分词器，`06-parity-contract.md` 的要求）、`bench/micro` 的 memcmp 自测框架。

四条判据，按"便宜 → 强"排列：

| 判据 | 做法 | 通过条件 | 抓什么 |
|---|---|---|---|
| **J1 k 不变性** | 同一 prompt，`--mtp-k=1/2/4` 各跑 32 token | 三条 token 流**逐 token 相同**，且 `--parity-out` 的 JSONL 除耗时字段外字节相同 | 绝大部分排序/掩码/回滚 bug，**最便宜** |
| **J2 全拒绝不变性** | 强制草稿全错（把 `d_j` 换成 `(d_j+1) % nv`） | 输出仍与 `--mtp=0` **32 token 全等** | 专杀 §3(h) 状态回滚 + (l) 记账错位 |
| **J3 中间态逐位** | 两条路径在同一批位置上 `--dump-cuda`，比 `L39_h`、每个 `L%02d_h` | 2048 个 float `memcmp == 0` | 定位到"哪一层开始不等"，比 J1 强一个量级（J1 只告诉你结果错，J3 告诉你层号） |
| **J4 端到端 32/32** | 现有 BARE 32-token ≠ CPU fp32 oracle 的位等价流程 | `EQUAL` ×32，且 `tests/parity_compare.py` L3 PASS | 唯一可以对外承诺的判据 |

注意 J1 有一个已知盲区：k=1 的验证趟与顺序解码**同构**，所以 J1 通过只说明了"k>1
没引入变化"的下半部分；**必须和 J4 一起看**。

### 3.6 只要贪心是否安全：安全，但有三个前提

**结论：先只做贪心是安全的，而且这是正确的工程选择。** 理由：

1. 贪心下"接受条件 = argmax 相等"是**确定性**的，没有随机数、没有分布比较，
   位等价 ⇒ 输出等价（§3.1），不需要任何概率论证。
2. 采样下要做标准 speculative sampling（`min(1, p/q)` 接受 + 拒绝时从
   `norm(max(0, p−q))` 重采样），它**要求 p 和 q 是同一套 logits 算出的概率**。
   一旦我们允许验证趟有 1e-6 偏差，`p−q` 的符号都可能翻，分布修正在数值上就不再
   严格成立——所以**采样版必须等位等价先立住**。

三个前提（都必须写进接口约定）：

- 与环境变量/默认绑定的**只有 `--mtp=0`（默认关）**，与 `--moe-fused` 同待遇。
- 贪心路径下**不允许**任何形式的温度、top-p、repetition penalty 与 MTP 同时开——
  一旦有 logits 后处理，接受判据就必须改成"后处理之后相等"，而我们的后处理是在
  host 上做的，语义会漂。
- EOS：拒绝采样下 EOS 可能作为草稿出现在被拒位置，必须**只在被验证接受的位置**触发
  停止（否则少生成 token 而"看起来"只是短了）。这条目前 `main_gpu2.cu:369` 的
  `--stop-at-eos` 逻辑要跟着改。

---

## 4. 分阶段计划与判据

每个阶段都有：**一条可执行判据**、**回退方式**、**是否触碰默认值**。全部阶段默认关。

### S0 —— 装载与几何（半天，无 kernel）
把 `blk.40` 的 20 个张量读进来（`model.c:72` 已经知道 `block_count - nextn`，
`gguf_meta.py:159` 已经把它单列成 0.509 GiB），加 `ornith_mtp_layer` 结构、TP2 切分
上传两卡，`--dry-run` 打印。

- **判据**：`--dry-run` 输出的 20 个张量 `(name, shape, type, bytes)` 与
  `tools/gguf_meta.py` 的 MTP 行**逐字节一致**（521.38 MiB），且 `g6_chk_mat`
  对 20 个张量全部通过；`eh_proj` 从显存读回 host 与文件 `memcmp == 0`。
- **回退**：`--mtp` 默认 0，结构体与上传代码无副作用。

### S1 —— **`blk.40` 单层验证**（1 天）
给定 CPU oracle 算出的**正确前缀 hidden** `h_p`（`--dump-cuda` 的 `L39_h`，位置 p）
和**正确 embedding** `e_t`（`embd` 行），跑一次完整 MTP 前向（M1–M6），logits 与
CPU 参考逐位比较。这是任务书要求的阶段 1。

- **判据（两条，缺一不可）**：
  1. **自一致**：`MTP_SELFTEST|logits_bitexact=1|n=248320|argmax=...`
     ——GPU MTP 前向与 `forward.c` 里新增的 `layer_mtp()` **32 位全等**（复用
     `bench/micro` 的 memcmp 框架，与 G15 的 7 个 mode 同一套打印）。
  2. **语义冒烟**：这段 32 位的自一致**不能**证明 `enorm/hnorm` 没接反。加一条：
     在 ≥64 个真实位置上，`argmax(MTP logits at p)` 与**实际第 p+2 个 token**的
     一致率必须 ≥ 15%（接反时这个数会塌到 0–3%）。这条抓的是"张量都对、语义反了"。
     *（更狠的做法：与 llama.cpp/官方实现里 `nextn` 的输出对拍；如果拿不到，就用上面
     这条 + S2 的 τ 兜底。）*
- **回退**：整个 S1 是一个独立 selftest 二进制，不参与引擎构建。

### S2 —— **τ 测量（零新内核，GATE）**（1 天）
这条是我建议**插在一切 kernel 工作之前**的。做法：用现有 `orn_gpu2_eval_token`
（单 token 顺序）当"验证器"，MTP 头当"草稿器"，跑真实生成：

```
loop:  draft k tokens (serial, k-1 MTP forwards)   <- 只用到 full-attn 已有的算子
       verify serially with eval_token x k         <- 复用现成函数，慢但没错
       accept prefix, measure τ
```

- **判据**：在 ≥3 个 prompt × ≥256 生成 token 上测出 `τ(k=2,3,4)`，并给出
  "每步接受概率 p"（`τ = Σ_{i≤k} p^i` 拟合）。**同时必须跑 J2（全拒绝不变性）**：
  强制草稿全错时输出与 `--mtp=0` 逐 token 相同。
- **GATE（这是本审计的拦截线）**：`τ(k=4) < 2.2` 或 `τ(k=3) < 1.6` ⇒ **停**。
  按 §2.4，这两个阈值以下 MTP 不可能跑赢 66.2 tok/s，任何 kernel 工作都是白给。
- **为什么可以"顺序验证"**：τ 只取决于草稿质量，与验证趟是否批处理**无关**。
  顺序验证得到的接受前缀与批处理验证**完全相同**（这正是位等价的目标）。所以 τ
  可以在一个 k 行 kernel 都不写的前提下测准。**这是全项目最便宜、信息量最大的一步。**
- **回退**：纯实验代码，不进引擎。

### S3 —— k 行验证趟（含全部 8 条位等价条件）（3–5 天，最大工程量）
四块新东西：①`attn` 的 `q_len=k` 因果路径；②`GEMV/路由/norm` 的 `nrows=k` 外壳
（逐行映射不许变）；③delta-net 的 `conv`/`state` 顺序串行外壳（复用原函数逐位置调用）；
④状态乒乓或快照回滚 + 记账（`n_used`/dump/parity）。

- **判据**：**J1 + J3 + J4 同时通过**。
  `--mtp-k=1/2/4` 三条 token 流逐 token 相同；每个位置的 `L39_h` 与
  `--mtp=0` 逐位相同（`memcmp == 0`）；BARE 32-token 与 CPU fp32 oracle 仍
  **32/32 EQUAL**。
- **回退**：k 行 kernel 全部是新入口（`orn_attn_layer_decode_k()` 之类），
  `q_len=1` 路径一行不动 ⇒ `SASS_GUARD` 不动，`--mtp=0` 位等价不变。

### S4 —— 集成与性能（2–3 天）
接受/回滚循环、k 的自适应（按实测 τ 选 k）、optional CUDA-graph 化（见
`09-g17-cuda-graph-audit.md` 的 7 个 ILLEGAL 站点，MTP 只是又加了几个 D2H）。

- **判据**：≥128 token 稳态 **≥ 76 tok/s**（基线 ×1.15），且同时 **J4 仍 32/32
  EQUAL**、J2 仍通过。
- **回退**：`--mtp=0` 默认；`--mtp-k` 可设 1（等价于"关"，可作为线上降级位）。

---

## 5. 硬约束审计：有没有一条能拦死 MTP

我按"能不能拦死"逐条查了，**结论是一条都没有**。但有三条"软拦死"，写在这里给
决策用：

| # | 项 | 会不会拦死 | 依据 |
|---|---|---|---|
| 1 | delta-net 状态无法顺序串行推进 | **不会** | `deltanet.cu:1273` 的 `orn_dn_state()` 本来就是逐 token 原地推进；验证趟按位置调 k 次即可，位等价**由构造保证**（同一函数）。实测 0.556 ms/token ⇒ k=4 只 +2.2 ms |
| 2 | 显存不够 | **不会** | §2.6，+0.33 GiB/卡，余 4.6 GiB |
| 3 | `q_len=1` 的 attn 无法批处理 | **不会**，但要新写 | `attn.cu` 全部按 `nt=pos+1` 单 query；k 行是**新 kernel**（不是改默认值），KV 已是 `(layer,pos)` 寻址，天然支持候选覆盖 |
| 4 | 位等价达不到（1e-6 而非 0） | **可能**，是本项目的老敌人 | STATE.md §26.5 已经因为"i 轴一开就改求和顺序"放弃过 `dn_state` 的优化。MTP 要求的是**行方向**并行，理论上不碰求和序，但必须用 S3 的 J3 逐层 memcmp 证明，不能靠论证 |
| 5 | **τ 不够（经济性）** | **会，而且最可能** | §2.4 的盈亏平衡：k=3 需 τ>1.61、k=4 需 τ>2.19。这是**唯一**能真正把项目判死的量，且它**现在完全没测过** |
| 6 | `--moe-fused` 端到端有分歧 | 不影响 | 默认关，MTP 走 legacy 路由。但注意 MTP 的 MoE 也必须走同一条 legacy 路径，否则验证趟的 partial 求和序会变 |

**给决策者的一句话**：真正该问的不是"`blk.40` 能不能跑"，是"**τ 有没有 2.2**"。
在 S2 拿到这个数之前，任何 kernel 排期都是猜的；拿到之后，S3/S4 就是一个
"已知工程量、已知判据"的活儿。

---

## 附录 A：本文用到的实测锚点

| 量 | 值 | 出处 |
|---|---|---|
| 基线 | 66.2 tok/s、15.1 ms/token、32/32 EQUAL | STATE.md §27 |
| 每卡每 token dense 设备 | 474.64 MB / 7.172 ms（含 dn_state 63.41 MB / 1.490 ms，STATE3） | STATE.md §26.2 |
| `dn_state`（STATE7） | 0.556 ms/token = 18.5 µs/层 | STATE.md §27 |
| 每卡显存 | 10.05 GiB，判据 < 15 GiB | STATE.md:907 |
| 有效带宽 | 61 GB/s/卡（标定后 62.5，模型保守 +2.4%） | §2.1 |
| `blk.40` | 20 张量、521.38 MiB、`nextn_predict_layers=1` | `tools/gguf_meta.py:159,179` |
| 层型表 | full-attn = 3,7,11,…,39（10 层），其余 30 层 delta-net | `model_gpu2.cu:109` |

## 附录 B：代码锚点索引（审计依据）

| 主题 | 位置 |
|---|---|
| 层类型判定 | `model_gpu2.cu:109` `g6_is_full_attn` |
| 单 token 入口 + `pos == n_used` 闸 | `model_gpu2.cu:4024`，`:4033` |
| `n_used` 推进 | `model_gpu2.cu:4292` |
| `L39_h` 取点 / output_norm | `model_gpu2.cu:4299-4302` |
| lm_head 半张卡 GEMV | `model_gpu2.cu:4317` |
| TP2 跨卡归约 | `model_gpu2.cu:2391` `g6_reduce` |
| MoE 派发 | `model_gpu2.cu:3552` `g6_moe`，调用点 `:4242` |
| attn：`nt=pos+1`、causal、单 query | `attn.cu:320-330,626` |
| attn 契约（head-interleaved、scale 1/16） | `attn.cuh:7-25` |
| KV `(layer,pos)` 寻址、可原地重写 | `attn.cuh:59-77` |
| delta-net 单 token 全流水（顺序） | `deltanet.cu:1205-1290` |
| 状态 step 语义 + mode 表 | `deltanet.cuh:107-133` |
| `conv_state` 原地别名（循环） | `deltanet.cu:1255-1257` |
| IMRoPE 支持 `n_tok=k` | `rope.cu` `orn_imrope_table` / `orn_imrope_apply` |
| RMSNorm 一行一 warp（行独立） | `norm.cu` `rmsnorm_kernel` |
| 贪心 argmax 并列规则 | `engine/src/sampling.c:9` |
| `nextn` 层数来自 metadata | `engine/src/model.c:72` |
| dump / parity / ids 工具 | `main_gpu2.cu:107-160,321-336`；`tests/parity_compare.py` |
