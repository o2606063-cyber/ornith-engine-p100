# 01 — 计算图与数值契约（qwen35moe / Ornith-1.5-35B-A3B）

状态：契约草案（分析完成，未做实现验证）
权威架构来源：`docs/design/arch-inventory.txt`（753 张量）。
语义确认来源（只读）：目标机 `/home/yu/src/llama.cpp`
- `src/models/qwen35moe.cpp`（741 行，本机 qwen35moe 唯一实现）
- `src/models/delta-net-base.cpp`（606 行，GDN 前向）
- `src/llama-graph.cpp`（MoE / attn / rope / inp_pos）
- `src/llama-hparams.cpp`、`src/llama-model.cpp`、`ggml/src/ggml-cpu/ops.cpp`

记号：形状一律写 `[in_features, out_features]` 表示 GGUF 里的 `dims`（ggml 列主序，`ne[0]` 是输入维），
激活写 `[dim]`/`[dim, n_tok]`。dtype 写权重存储类型；激活默认 `f32`（残差流，见 §4.1），
进入 GEMM 前 cast 到 `f16`（P100 无 bf16）。

---

## 1. 层类型总览

`arch=qwen35moe`，`block_count=41`，`n_embd=2048`，`n_vocab=248320`，
`head_count=16`，`head_count_kv=2`，`key_length=value_length=256`，
`rms_eps=9.999999974752427e-07`（即 F32 的 1e-6），`context_length=262144`，
`expert_count=256`，`expert_used_count=8`，`expert_ff=512`，`expert_shared_ff=512`，
`nextn_predict_layers=1`，`rope.dimension_count=64`，`rope.dimension_sections=[11,11,10,0]`，
`rope.freq_base=1e7`。

三种块模板（`arch-inventory.txt:69-127`）：

| 模板 | 层号 | 数量 | 注意力 | FFN |
|---|---|---|---|---|
| A 线性注意力（Gated DeltaNet） | 0,1,2,4,5,6,8,…,38（3/7/…/39 之外） | 30 | delta-net + short conv | MoE（路由 256/8 + 共享专家） |
| B 全注意力（GQA） | 3,7,11,15,19,23,27,31,35,39 | 10 | 16 头 / 2 KV 头，IMRoPE 64 维 | MoE（同上） |
| C MTP 头 | 40 | 1 | 与模板 B 完全同构 | MoE（同上）+ nextn.* |

- 层 40 在清单里同时被计入 “full-attn=11 layers”（`arch-inventory.txt:64`），
  但**主前向不执行**（`qwen35moe.cpp:179`：`for (il = 0; il < n_layer; ++il)`，`n_layer=40`），
  只在 `LLM_GRAPH_TYPE_DECODER_MTP` 图里单独跑（`qwen35moe.cpp:148-152, 553`）。
- 每层（含 MTP）都有 `attn_norm` 与 `post_attention_norm`，都是 `[2048] F32` RMSNorm。
- `is_recr` 判定：缺 `attention.recurrent_layers` 键时用
  `is_recr[i] = (i < n_layer) && ((i+1) % full_attn_interval != 0)`，interval 默认 4
  （`qwen35moe.cpp:24-31`）→ 与清单一致：每 4 层一个全注意力层，MTP 层非递归。

全局张量：`token_embd.weight [2048,248320] Q4_K`、`output_norm.weight [2048] F32`、
`output.weight [2048,248320] Q6_K`（注意 LM head 与 embedding **不共享**，Q6_K≠Q4_K）。

---

## 2. 每层逐步算子表

### 2.1 模板 A：线性注意力层（30 层）

权重（`arch-inventory.txt:41-49`）：
`attn_qkv [2048,8192] Q4_K/Q6_K`、`attn_gate [2048,4096] Q4_K`、
`ssm_conv1d [4,8192] F32`、`ssm_a [32] F32`、`ssm_dt.bias [32] F32`、
`ssm_alpha [2048,32] Q4_K`、`ssm_beta [2048,32] Q4_K`、`ssm_norm [128] F32`、
`ssm_out [4096,2048] Q4_K`。

超参（源码 `qwen35moe.cpp:362-370`）：`d_inner=ssm_d_inner=4096`、`head_k_dim=head_v_dim=ssm_d_state=128`、
`num_k_heads=ssm_n_group=16`、`num_v_heads=ssm_dt_rank=32`、`head_v_dim=d_inner/num_v_heads=128`、
`key_dim=128*16=2048`、`value_dim=128*32=4096`、`conv_dim=key_dim*2+value_dim=8192`。

**8192 拆分的结论（问题 1，已确认）**：

```
attn_qkv 8192 = q(2048 = 16 k-head × 128) | k(2048 = 16 k-head × 128) | v(4096 = 32 v-head × 128)
                 offset 0                    offset 2048                    offset 4096
attn_gate 4096 = 32 v-head × 128   ← 这是 z（门），不是 q/k 的一部分
```
证据：`qwen35moe.cpp:83-84`（`wqkv {n_embd, key_dim*2+value_dim}`、`wqkv_gate {n_embd, value_dim}`）、
`qwen35moe.cpp:421-445`（conv 之后按 `head_k_dim*num_k_heads`=2048、`2*head_k_dim*num_k_heads`=4096
两个偏移 view 出 q/k/v，`v` 长 4096）。
→ 任务书里的初判「线性层 8192 = q(4096)+k(4096)」**不成立**：k-head 维度是 128 不是 256，
v 是独立通道块（4096），v≠k。

| # | 算子 | 输入 → 输出形状 | dtype | 备注/证据 |
|---|---|---|---|---|
| A1 | `attn_norm` = RMSNorm(2048) | `[2048,n] → [2048,n]` | 权重 F32，算 fp32，输出 f32 | `qwen35moe.cpp:183` |
| A2 | `wqkv` GEMM | `[2048,n] @ [2048,8192] → [8192,n]` | 权重 Q4_K/Q6_K，累加 fp32，输出 f32 | `qwen35moe.cpp:255-259` |
| A3 | `z` = `attn_gate` GEMM | `[2048,n] @ [2048,4096] → [4096,n]` | 同 A2 | `qwen35moe.cpp:261-262`；**与 A2 共用同一输入，可合并成一次 [2048,12288] 合批** |
| A4 | `beta` GEMM + sigmoid | `[2048,n] @ [2048,32] → [32,n]` | Q4_K → f32，sigmoid 在 fp32 | `qwen35moe.cpp:382-386`；`beta∈(0,1)` |
| A5 | `alpha` GEMM | `[2048,n] @ [2048,32] → [32,n]` | Q4_K → f32 | `qwen35moe.cpp:389-391` |
| A6 | 衰减 `g`：`softplus(alpha + ssm_dt.bias) * ssm_a` | `[32,n]` | F32 全程 | `qwen35moe.cpp:393-399`。**`ssm_a` 直接乘，不做 `-exp(A_log)`**（见 §6-2） |
| A7 | 合并 conv 输入：`concat(conv_state[3,8192], qkv^T)` | `[3+n, 8192]` | f32 | `delta-net-base.cpp:449-478`；conv_state 每序列每层 3 行（`n_embd_r = (d_conv-1)*(d_inner+2*n_group*d_state) = 3*8192 = 24576`，`llama-hparams.cpp:233-236`） |
| A8 | `ssm_conv1d`：因果 depthwise conv，kernel=4，stride=1 | `[n,8192] @ [4,8192] → [n,8192]` | 权重 **F32**（不可量化，见 §4.6） | `qwen35moe.cpp:409-416`、`delta-net-base.cpp` 的 `ggml_ssm_conv`；无 bias |
| A9 | SiLU（conv 输出） | `[8192,n]` | f32 | `qwen35moe.cpp:418` |
| A10 | 切 q/k/v | q `[128,16,n]`、k `[128,16,n]`、v `[128,32,n]` | f32 | `qwen35moe.cpp:421-445`（view，不拷贝） |
| A11 | q、k 的 per-head L2 归一 | 见 §4.4 | f32 | `qwen35moe.cpp:453-454`，`build_gdn_l2_norm`（`src/models/models.h:14-19`） |
| A12 | k-head 广播到 v-head（16→32） | `[128,16,n] → [128,32,n]` | f32 | `qwen35moe.cpp:461-465`，`ggml_repeat_4d` = **平铺**：v_head `j` 用 k_head `j % 16`。见 §6-1 |
| A13 | delta 状态更新 + 输出（decode 路径） | state `[128,128,32,n_seq]` | **F32**（`n_embd_s = ssm_d_state*ssm_d_inner = 524288`/层/序列，`llama-hparams.cpp:236-259`；默认 cache 类型 F32，`llama-memory-recurrent.cpp:102-103`） | `delta-net-base.cpp:289-371`，逐步公式见 §2.3 |
| A14 | 门控归一 `ssm_norm(·) * silu(z)` | `[128,32,n] ⊙ [128,32,n]` | 权重 F32，f32 计算 | `qwen35moe.cpp:475-480` + `build_norm_gated` (`qwen35moe.cpp:265-274`)。**z（即 attn_gate）作用在 ssm_norm 后、输出维 4096 上，用 SiLU 不用 sigmoid** |
| A15 | reshape `[4096,n]` → `ssm_out` GEMM | `[4096,n] @ [4096,2048] → [2048,n]` | Q4_K | `qwen35moe.cpp:485-487` |
| A16 | 残差：`h = h + attn_out` | `[2048,n]` | f32 | `qwen35moe.cpp:203-204` |
| A17 | 进 MoE（§3） | 见 §3 | — | `qwen35moe.cpp:210-218` |

### 2.2 模板 B：全注意力层（10 层）

权重：`attn_q [2048,8192] Q4_K`、`attn_k [2048,512] Q4_K`、`attn_v [2048,512] Q4_K/Q6_K`、
`attn_output [4096,2048] Q4_K`、`attn_q_norm [256] F32`、`attn_k_norm [256] F32`。

**8192 拆分的结论（问题 1，已确认）**：`attn_q` 的 8192 = q(4096 = 16 头 × 256) + 输出门(4096)，
且**不是「前半 q、后半 gate」的块状排列，而是按头交织**：

```
行布局（8192 行，每行 2048 个权重）：
  head h 占 [h*512, h*512+512)：前 256 行 = q_h，后 256 行 = gate_h
  h = 0..15
```
证据：`qwen35moe.cpp:74`（`create_tensor_qkv(..., n_embd_head*n_head*2, ...)` = 512/头）、
`qwen35moe.cpp:284-296`（q 用 `nb1 = elem*256*2`、offset 0 的 view；gate 用同 stride、offset `elem*256` 的 view）。
`wo = {n_embd_head*n_head, n_embd} = {4096,2048}` → 注意力输出只有 4096，门是**逐元素乘法**，不是拼接到输出。

| # | 算子 | 形状 | dtype | 备注/证据 |
|---|---|---|---|---|
| B1 | `attn_norm` RMSNorm(2048) | `[2048,n]` | F32 权重 | `qwen35moe.cpp:183` |
| B2 | QG 合并投影 | `[2048,n] @ [2048,8192] → [8192,n]` | Q4_K，累加 fp32 | `qwen35moe.cpp:277-286` |
| B3 | 拆 q / gate（按头交织，见上） | q `[256,16,n]`、gate `[4096,n]` | f32 | `qwen35moe.cpp:288-302` |
| B4 | `attn_q_norm`：per-head RMSNorm(256) | `[256,16,n]` | F32 权重、f32 计算 | `qwen35moe.cpp:305` ← **在 RoPE 之前** |
| B5 | K 投影 | `[2048,n] @ [2048,512] → [512,n]` → `[256,2,n]` | Q4_K | `qwen35moe.cpp:278-284` |
| B6 | `attn_k_norm`：per-head RMSNorm(256) | `[256,2,n]` | F32 | `qwen35moe.cpp:308-310` ← **在 RoPE 之前** |
| B7 | V 投影 | `[2048,n] @ [2048,512] → [256,2,n]` | Q4_K/Q6_K | 不做 norm |
| B8 | IMRoPE（q、k 各一次） | 只作用于每头**前 64 维** | 位置 `I32`，cos/sin 表 f32 | `qwen35moe.cpp:318-333`；详见 §2.4 |
| B9 | GQA 注意力：scale `1/sqrt(256)=1/16`（`f_attention_scale=0` 时） | q16 头 / kv2 头，8:1 | KQ、softmax、PV 全 fp32 累加 | `qwen35moe.cpp:336-343`；`llama-graph.cpp:2632,2639`（`GGML_PREC_F32`）、非 FA 路径 `2681-2694` |
| B10 | 门控：`attn_out ⊙ sigmoid(gate)` | `[4096,n] ⊙ [4096,n]` | sigmoid 在 f32 | `qwen35moe.cpp:345-349` |
| B11 | `wo` GEMM | `[4096,n] @ [4096,2048] → [2048,n]` | Q4_K | `qwen35moe.cpp:351` |
| B12 | 残差 + post-norm + MoE | 同 A16/A17 | — | §2.5 |

KV cache：每层每 token `K 2×256 + V 2×256`，建议 f16，但见 §4.2 的 NaN 约束。

### 2.3 delta-net（Gated DeltaNet）逐步公式（问题 2 的完整前向）

decode（n_tokens=1）路径 `delta-net-base.cpp:289-371`，q/k/v 已 reshape 成 `[S=128, H, tok, seq]`：

```
scale = 1/sqrt(128)                                   # S_k = 128
q ← q * scale                                          # fp32
s ← s * exp(g)          # g = softplus(alpha+dt_bias)*ssm_a ≤ 0 → 指数衰减
sk ← sum_rows(s * k)                                  # [1,128,H]
d  ← (v − skᵀ) * beta                                 # beta 是每 (v-head, token) 标量
s  ← s + k ⊗ dᵀ                                       # rank-1 外积，[128,128,H]
o  ← sum_rows(s * q)                                  # [128,H]
```

> **⚠️ 2026-11-26 语义澄清（E2 实测踩坑，必须按这个写）**
> 上面 `sum_rows(...)` 的收缩轴**有歧义，写反了不会报错、只会全错**。E2 按字面理解成"沿第 1 轴"时，top-1 是垃圾 token（`"nm"`, logit 10.14）；改对后立刻变成 `" Paris"`（17.14）。**显式索引如下（s 的两个轴都参与，但 sk 与 o 的收缩方向相同）**：
> ```
> s[i][j]        # i 走 k/q 的维度(128)，j 走 v 的维度(128)；H = 32 个 v-head
> sk[j]  = Σ_i s[i][j] * k[i]        # 沿 i 收缩  -> [128, H]
> d[j]   = (v[j] - sk[j]) * beta     # 逐 j，无收缩
> s[i][j] += k[i] * d[j]             # rank-1 外积
> o[j]   = Σ_i s[i][j] * q[i]        # 沿 i 收缩，**与 sk 同轴**  -> [128, H]
> ```
> 一句话记法：**`o` 与 `sk` 必须沿同一根轴（第 0 轴 / 索引 i）收缩**。若把 `o` 写成 `Σ_j s[i][j]·q[j]`（沿 j），形状还能对上，但数值全废。这是本文件最容易写错的一处。

形状/dtype：`s` `[128,128,32,n_seq]` F32（每层每序列 128*128*32*4 B = 2 MiB，30 层 ≈ 60 MiB/序列）；
`g` `[1,32,n]`、`beta` `[1,32,n]`、`o` `[128,32,n]` 全 f32。**状态全程 fp32**，
`exp(g)`/外积若降到 f16 会在长上下文累积误差（DESIGN.md §8 风险 8 已列）。

prefill 有两条等价路径（`delta-net-base.cpp:425-447`）：chunking（`build_delta_net_chunking`，
含 `g_cum` clamp max=50，`delta-net-base.cpp:192-193`）与 fused CUDA kernel
（`ggml/src/ggml-cuda/gated_delta_net.cu`），结果应逐位接近但不保证。首版建议**只实现 AR 路径用于 decode，
prefill 用 chunking 的数学等价形式**（WY 表示），需与 AR 路径做 1e-4 级回归。

### 2.4 IMRoPE（问题 4）

- 只转每头**前 64 维**（`n_rot=rope.dimension_count=64` == 256 的 0.25），剩下 192 维原样拷贝
  （`ggml-cpu/ops.cpp:6219-6240` 的 “fill the remain channels” 分支）。
- 旋转对是 **NEOX 半劈**：`rotate_pairs(n_dims=64, n_dims/2=32, ...)` → 第 `i` 维与第 `i+32` 维配对
  （`ggml-cpu/ops.cpp:6213-6217`），**不是相邻两维**。这是最常见的实现 bug 点。
- 三段方式（`ggml-cpu/ops.cpp:5991-6036`）：`sect_dims = 11+11+10+0 = 32`（= 32 个频率对）。
  对频率对下标 `j = 0..31`，`sector = j % 32 = j`，然后交错分配：
  `sector%3==1 → theta_h`（j=1,4,…,31 → 11 个）、`sector%3==2 → theta_w`（j=2,5,…,29 → 10 个）、
  `sector%3==0 → theta_t`（j=0,3,…,30 → 11 个）；第 4 段（`sections[3]=0`）为空。
- 位置输入张量是 `[4, n_tok]`（`n_pos_per_embd=4`，`llama-hparams.cpp:295-297`，
  `llama-graph.cpp:2452`），4 行依次为 `t / h / w / e`（`ggml-cpu/ops.cpp:6178-6186`）。
- **纯文本下三段退化**：`t=h=w=e=pos` → 等价于对 32 个频率对的普通 NEOX RoPE，theta=1e7。
  即数值上等价、但实现上仍建议按 4 路 pos 输入 + 交错 sector 表实现（一次算 32 对表即可），
  否则将来接多模态/图片输入要重写。
- `rope_type = LLAMA_ROPE_TYPE_IMROPE`（`llama-model.cpp:3066-3071`），
  且 `rope_multi` 走的是 `GGML_ROPE_TYPE_IMROPE` 分支，不是 `MROPE`。

### 2.5 残差结构（问题 6）

**是「post-norm + 第二条残差」，不是 pre-norm**。`qwen35moe.cpp:200-218`：

```
x = inpL
a = attn(attn_norm(x))
x = x + a                      ← 残差 1（用 attn_norm 之前的 x）
r = x                          ← 存一份
f = moe(attn_post_norm(x))     ← post_attention_norm 归一后再进 FFN
x = x + f                      ← 残差 2（加到 r，即 post-norm 之前的值）
```
注意 `residual = x` 是在 `attn_post_norm` **之前**取的，因此 FFN 的残差基准就是注意力输出后的 hidden。
与 Qwen3 系列的 pre-norm 结构不同，`attn_post_norm` 是名字容易误导的点。
逐层无 `input_layernorm` 之外的额外 norm；`build_cvec`（`qwen35moe.cpp:216`）在本模型是 no-op（无 control vector）。

---

## 3. MoE 子模块（问题 5，全部 41 层）

张量：`ffn_gate_inp [2048,256] F32`、`ffn_gate_inp_shexp [2048] F32`、
`ffn_gate_exps [2048,512,256] Q4_K`、`ffn_up_exps [2048,512,256] Q4_K`、
`ffn_down_exps [512,2048,256] Q4_K（部分 Q6_K）`、
`ffn_gate_shexp [2048,512] Q4_K`、`ffn_up_shexp [2048,512] Q4_K`、`ffn_down_shexp [512,2048] Q4_K/Q6_K`。

| # | 算子 | 形状 | dtype | 备注 |
|---|---|---|---|---|
| M1 | 路由 logits：`x @ ffn_gate_inp` | `[2048,n] @ [2048,256] → [256,n]` | 权重 **F32**，累加 fp32（`llama-graph.cpp:1929` 仅在 SQRT_SOFTPLUS 时强制，此处需自行保证） | **无 bias**（`gate_inp_b = nullptr`，`llama-graph.cpp:1969-1993` 的 20 参重载） |
| M2 | softmax（全 256 专家） | `[256,n]` | f32 | `llama-graph.cpp:2043`，`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX` |
| M3 | top-8 | `[8,n]` idx | — | `llama-graph.cpp:2110`；**无 expert bias**（`exp_probs_b=nullptr`）、**无 group 路由**（`n_expert_groups`=1） |
| M4 | 取权重 + **renormalize** | `[8,n]` | f32 | `norm_w=true` → `sum_rows` 后 `clamp(min=6.103515625e-5)` 再相除（`llama-graph.cpp:2134-2147`）。**必须 renormalize** |
| M5 | `w_scale = expert_weights_scale` | — | — | `qwen35moe.cpp:520`；GGUF 无 `expert_weights_scale` 键时为 0 → 乘子为 no-op |
| M6 | 专家 SwiGLU：`down(silu(gate(x)) ⊙ up(x))` | `[2048]→[512]→[2048]`，每 token 8 个 | Q4_K，累加 fp32 | `LLM_FFN_SILU` + `LLM_FFN_PAR`（`llama-graph.cpp:2259-2270`） |
| M7 | 加权求和 8 个专家输出 | `[2048,n]` | f32 | `llama-graph.cpp:2178-2190` |
| M8 | 共享专家 SwiGLU | `[2048]→[512]→[2048]` | Q4_K | `qwen35moe.cpp:518-527` |
| M9 | 共享专家标量门：`sigmoid(x @ ffn_gate_inp_shexp)` | `[2048,n] @ [2048] → [1,n]` | F32，f32 计算 | `qwen35moe.cpp:529-536`；**单向量 → 每 token 一个标量**，sigmoid（不是 softmax、不参与 top-k） |
| M10 | `ffn_out = moe_out + shexp * gate` | `[2048,n]` | f32 | `qwen35moe.cpp:537-545`。共享专家**始终计算**（不受路由影响） |

→ 回答：gate_inp **无 bias**；top-8 之后 **要 renormalize**（且分母 clamp 下限 2^-14）；
共享专家门是 `sigmoid(·)` 标量门；专家确实是 SwiGLU（gate/up/down 三矩阵，激活 SiLU，`LLM_FFN_PAR` = gate 与 up 并行）。

---

## 4. 数值陷阱

### 4.1 精度分级（P100，无 bf16）
- 权重源是 **bf16**，落地必须转 **f16**；残差流建议 **全程 f32**（hidden 2048，成本可忽略，DESIGN.md §7）。
- 强制 fp32 累加（`GGML_PREC_F32` 对应点）：
  1. 注意力 `KQᵀ` 与 `softmax`（`llama-graph.cpp:2639, 2681-2694`）；
  2. MoE 路由 logits 与 softmax（`llama-graph.cpp:1929` 附近的 prec 设置）、top-8 权重归一；
  3. LM head（248320×2048，Q6_K）：输出 logits 必须 f32，否则 top-1 抖动；
  4. GDN 状态 `s` 与 `exp(g)`（全程 f32，见 §2.3）。

### 4.2 fp16 注意力 NaN
CUDA 12.8 + fp16 GEMM 的 FA 路径在 KV ≥ 4096 后出 NaN，且 NaN 会**写进 KV cache**
（DESIGN.md §7）。契约层面要求：attention 精度必须是可配置项，默认 fp32 累加，
`GGML_CUDA_FA_GEMM_PREC=32` 可对齐；不要在 f16 路径上做 silent fallback。

### 4.3 RMSNorm eps
- 普通层/输出层：`eps = 9.999999974752427e-07`（GGUF 里的 F32 1e-6，**用这个 bit 值，不要用十进制 1e-6**）。
- GDN 的 q/k 归一**不是**普通 L2：`rms_norm(x, eps/n)` 再乘 `1/sqrt(n)`，`n=128`
  （`src/models/models.h:14-19`）→ 等效 `x / sqrt(mean(x²) + eps/n) / sqrt(n)`。
  `eps/n = 7.8125e-9`。若写成标准 L2 normalize，结果差 O(1e-4) 相对误差，长上下文会放大。

### 4.4 RoPE
- 只转 `n_rot=64`（`llama-graph.cpp:1463` 用 `hparams.n_rot()`），其余 192 维**原样拷贝**。
- NEOX 半劈配对（`i` ↔ `i+32`），见 §2.4；整维旋转或相邻对旋转都是 bug。
- 交错 mrope：`sect_dims=32`，`sector%3` 决定 t/h/w；第 4 段为 0
  → `theta_e` 永不使用（`ggml-cpu/ops.cpp:6027-6036`）。
- `freq_base=1e7`，`freq_scale` 默认 1.0；YaRN 按需（`ext_factor=0` 时等价关闭），
  **不要**对短文本默认开静态缩放。
- pos 张量 `[4, n_tok] I32`，文本下四行相同（§2.4）。

### 4.5 softmax / 门控
- 注意力 scale = `1/sqrt(256)` = 1/16（`qwen35moe.cpp:339`）；无 alibi、无 softcap（`f_attn_logit_softcapping=0`）。
- mask：因果 + padding，f16 用 `-inf` 表示时注意 `-inf` 进入 `KQᵀ` 产生 NaN 的经典路径，用 `-FLT_MAX/2`。
- MoE：softmax(256) → top8 → **renormalize**（`llama-graph.cpp:2134-2147`）；
  softmax 分母含全部 256 个专家（不能只对 top-8 做 softmax）。
- 共享专家门 sigmoid 标量（`qwen35moe.cpp:529-536`）；线性层的 z 门是 **SiLU**（`qwen35moe.cpp:270`），
  全注意力层的门是 **sigmoid**（`qwen35moe.cpp:345`）——两者不可混用。

### 4.6 量化格式
- `ssm_conv1d [4,8192]`、`ssm_a [32]`、`ssm_dt.bias [32]`、`ssm_norm [128]`、
  `attn_q_norm/attn_k_norm [256]`、全部 `*_norm`、`ffn_gate_inp [2048,256]`、
  `ffn_gate_inp_shexp [2048]` 都是 **F32**，不要试图量化（路由与前缀 norm 对量化极敏感）。
- `attn_qkv/attn_q` 是 Q4_K 或 Q6_K 混合（清单 `types=Q4_K,Q6_K`），内核需同时支持两种 block 格式。
- `attn_v` 同样 `Q4_K,Q6_K` 混合。

### 4.7 其它
- `n_vocab=248320`：LM head 行数不是 2 的幂，tile 化时余量必须处理（248320 = 2048*121.25）。
- 41 块但主图只跑 40 块；任何“按 block_count 循环”的调度都会多跑一层 MTP。
- `conv_state` 是 `[3, 8192]`/层/序列（24576 f32 = 96 KiB），30 层 ≈ 2.9 MiB/序列；
  与 `ssm_state` 2 MiB×30 一同计入长上下文预算（DESIGN.md §8 风险 8）。

---

## 5. MTP 头（blk.40，问题 7）

图：`qwen35moe.cpp:553-741`（`graph_mtp`），`n_layer_nextn` 必须 ==1（`:554`）。

```
输入： h  = 主干最后一层 output_norm 之后的 hidden（`res->t_h_nextn`，`qwen35moe.cpp:231-233`）  [2048] f32
       e  = embed(下一个 token)（`nextn.embed_tokens` 不存在时用 tok_embd，`:583-586`）        [2048] f32

h_norm = RMSNorm(h, nextn.hnorm[2048])          :604
e_norm = RMSNorm(e, nextn.enorm[2048])          :607
cat    = concat(e_norm, h_norm, dim=0)  → [4096] :610   ← e 在前、h 在后（顺序敏感）
cur    = cat @ nextn.eh_proj [4096,2048] Q4_K    :613   → [2048]

── 之后与模板 B 完全同构 ──
attn_norm(2048) → QG(8192, 按头交织) → q_norm/k_norm → IMRoPE(64维) → GQA attn(scale 1/16)
→ ⊙sigmoid(gate) → wo[4096,2048] → +inpSA
→ attn_post_norm → MoE(路由+共享专家) → +residual      :612-726

out    = RMSNorm(cur, nextn.shared_head_norm[2048])   :721-731
logits = out @ output.weight [2048,248320] Q6_K       :733-737   ← 共享主干 LM head
res->t_h_nextn = 上述 norm 之后的状态                  :727-728
```

- `nextn.shared_head_head` 在本 GGUF 中**不存在**（清单只有 `shared_head_norm`）→ 一定复用主干的 `output.weight`。
- `nextn.enorm/hnorm` 必须是两个独立的 RMSNorm 权重，`concat` 顺序是 `[e_norm; h_norm]`。
- **draft=1 的用法**（契约层面）：主干对位置 `t` 出 logits 并采样出 `x_{t+1}` → 用 `h_nextn`（主干 output_norm 后）
  与 `embed(x_{t+1})` 跑 blk.40 → MTP logits 即 `x_{t+2}` 的 draft 分布 → 与主干下一轮真实 logits 比对接受。
  `h_nextn` 与主干 logits 共用同一 norm/head，因此不存在额外的 head 权重开销。
- 注意 `inp_out_ids`/`embeddings_nextn_masked` 的裁剪逻辑（`qwen35moe.cpp:197-200, 235-238`）：
  主干最后一个位置的 `t_h_nextn` 必须保留未裁剪版本，否则 MTP 输入错位。**【假设】**
- MTP 层的 `is_recr(40) = false`（`qwen35moe.cpp:24-31` 的 `i < n_layer` 条件），
  所以它走全注意力分支、需要自己的 KV cache 槽位。

---

## 6. 未确认项（5 条）

| # | 未确认 | 影响 | 验证方法 |
|---|---|---|---|
| 1 | **k-head → v-head 的映射是「平铺」还是「相邻重复」**：`ggml_repeat_4d` 是 tiling，故 v_head `j` 用 k_head `j%16`（`qwen35moe.cpp:457-463`）；若参考实现是 `repeat_interleave`（v 头 `2i,2i+1` 用 k 头 `i`），llama.cpp 侧就是一个 bug，而我们要跟谁一致需要裁决。 | 30 层线性注意力的 q/k 配对全部错位，困惑度明显恶化但不会崩，容易被忽略。 | 用同一权重跑 1 token 前向，与 HF `transformers` 的 gated-delta-net 实现（或 llama.cpp `--fused-gdn`）逐元素对比 `s_v`；也可对比 `q_conv` 在 32 头视角下的通道顺序。 |
| 2 | **`ssm_a` 是否需要取 `-exp()`**：代码直接 `alpha_softplus * ssm_a`（`qwen35moe.cpp:398`），注释写 “-A_log.exp() * softplus”，即假定 GGUF 里存的已经是 `-exp(A_log)`（SSM_A_NOSCAN）。 | 若误做 `-exp()`，衰减门全部错，输出完全垃圾。 | 只读导出 `blk.0.ssm_a` 的 32 个 F32 值：应全为负、量级约 1e-2~1e1；若出现正数则说明需要再变换。 |
| 3 | **`h_nextn` 在 `--embeddings-nextn` 之外是否与主干 logits 完全等价**：契约要求 MTP 的输入 hidden 是 `output_norm` 之后、`get_rows` 裁剪之前（`qwen35moe.cpp:229-238`）。 | 若取错（取裁剪后或 norm 之前），MTP 接受率会显著低于预期，浪费 1 次前向。 | 用同一 token 对比「主干 logits」与「h_nextn 直接过 LM head」是否逐位一致。 |
| 4 | **prefill 路径的 delta-net 数值等价性**：AR（逐 token）与 chunking/fused（WY 表示）理论上等价，但 `g_cum` 有 `clamp(max=50)`（`delta-net-base.cpp:192-193`）、且 chunk 内累加顺序不同。 | prefill 与 decode 分布不一致 → prefix cache 命中后 PPL 跳变，A/B 测量被污染。 | 同一 prompt：chunked prefill 的 `h_nextn` vs 逐 token AR 的 `h_nextn`，要求 max|Δ| < 1e-3（f32 状态）；不达标就先只上 AR 路径。 |
| 5 | **MTP draft 的接受/回滚规则**（不在 llama.cpp 图里，由 server 决定）：greedy 还是采样比对、`draft=1` 时是否允许部分接受、draft KV 是否与主干共享 slot 布局。 | 决定投机解码的收益上限与 KV 内存布局（DESIGN.md §5 有 kill 条件）。 | 用主干 logits 与 MTP logits 在真实 trace 上算接受率；若 <40% 按 DESIGN.md §5 直接 kill。 |

其它已确认但值得在实现时复核的常量：`n_embd_r=24576`、`n_embd_s=524288`、
`conv_kernel=4`（state 保持 3 行）、`attention scale=1/16`、`ffn` 全 `1/2048` 归一化。
