# GPU 化路线（G 阶段计划）

> 前提：CPU fp32 参考实现已通过 W2 对拍（c3 512/512 逐 token 与 llama.cpp 全等）。
> **它是我们自己的 oracle** —— 从此所有 GPU 内核以它为准，不再需要 llama.cpp 参与日常迭代。

## 0. 为什么现在的 oracle 更好用

| | llama.cpp | 我们自己的 CPU 参考实现 |
|---|---|---|
| 能 dump 中间层吗 | 不能（只有 logits） | **能，随便加** |
| 速度 | 快（GPU） | 慢（635 ms/token）但**本地、无依赖、可改** |
| 用途 | 一次性验证"整体等价" | **逐层定位 GPU 内核的错误** |

→ GPU 化阶段改用 CPU 参考实现当 oracle。llama.cpp 的 512/512 结论作为**上游保证**保留。

## 1. 验证契约：激活 dump 格式

CPU 引擎新增 `--dump-dir <dir>`，对指定 prompt 逐层写出 fp32 原始数据：

```
<dir>/<tag>.f32      纯 float32 little-endian，行优先连续
<dir>/manifest.jsonl 每行 {"tag":"...","shape":[rows,cols],"note":"..."}
```

**必须的 tag（每层都写，L%02d）**

| tag | 形状 | 含义 |
|---|---|---|
| `embd` | [n_tok, 2048] | token embedding 之后 |
| `L%02d_norm` | [n_tok, 2048] | attn_norm 之后 |
| `L%02d_attn` | [n_tok, 2048] | 注意力/delta-net 子层输出（**残差相加之前**） |
| `L%02d_postnorm` | [n_tok, 2048] | post_attention_norm 之后（MoE 输入） |
| `L%02d_moe` | [n_tok, 2048] | MoE 输出（**残差相加之前**） |
| `L%02d_h` | [n_tok, 2048] | 该层最终 hidden（残差加完） |
| `final_norm` | [n_tok, 2048] | output_norm 之后 |
| `logits` | [n_tok, 248320] | lm_head 输出（**只写最后一行**，省空间） |

**只写最后一个 token 的行也允许**（`n_tok=1`），阶段 1 建议如此——省磁盘省时间。
若要查"多 token 时状态推进"，再开 `--dump-all-tokens`。

**判据**：GPU 实现对应 tag 的 `max_abs_diff / max(1e-3, max|ref|) < 1e-3`，且**逐层**通过。
不允许"整体过了但某一层错得离谱"——每层都要单独过。

## 2. 分阶段与并行划分

| 阶段 | 内容 | 依赖 | 判据 |
|---|---|---|---|
| **G0** | CPU 引擎加 `--dump-dir` | 无 | dump 文件能被独立 Python 读回，形状/数值自查 |
| **G1** | 基础内核：Q4_K/Q6_K 反量化+matvec、RMSNorm、IMRoPE、SwiGLU/门控 | G0 的格式 | 逐 tag 与 CPU 对比 < 1e-3 |
| **G2** | 全注意力（decode q_len=1）+ KV cache | G1 | `L03_attn` 等 10 层通过 |
| **G3** | delta-net（conv1d / 门控 / 状态更新） | G1 | `L00_attn` 等 30 层通过 |
| **G4** | MoE（路由 softmax/top8/renormalize、专家 gather、共享专家） | G1 | `L%02d_moe` 全部通过 |
| **G5** | 单卡整模型跑通 | G1-G4 | 与 CPU 逐 token 等价（短 prompt，≥32 token） |
| **G6** | 双卡 TP2 + 持久化内核 | G5 | 实测 tok/s，与 llama.cpp 53.9 对比 |

**并行原则**：G1 是所有阶段的基础，先做。G2/G3/G4 互不依赖，可三路并行，各自只碰自己的 kernel 文件。

## 3. 已有的可复用资产（别重写）

- **W1 的 Q4_K GEMV 内核**：`bench/micro/q4k_gemv.cu`，实测 **406 GB/s**、k_total=5.402、IPC 1.638、`bad=0`、有设备守卫。**这是核心算力，直接搬。**
- W1 的 SASS 分析与消融经验：`bench/micro/W1-sass.md`（无分支 6-bit scale 解码、`j<4`/`j≥4` 是**两个不同公式**、half 魔数变体**精度不合格**不可用）
- 设计契约：`docs/design/01-compute-graph.md`（算子级，含 delta-net 收缩轴澄清）
- 切分定稿：`docs/design/03-memory-split.md`（EP2+TP2、3050 不用）

## 4. 硬约束（每个 GPU Worker 都要知道）

- `-arch=sm_60`，**不许混编 sm_86**（红线 §7.6）
- **不许开 P2P**（红线 §7.3，实测 10.7× 回退；本机 Gen3 ×4）
- **不许用 `-ncmoe` / 专家落 DDR4**（红线 §7.4）
- **设备守卫必须内置**：启动查设备名含 "P100"，否则 `exit 3`。W1 期间曾误跑在 RTX 3050 上，k 与带宽全不可用
- CUDA 12.9（`/usr/local/cuda-12.9`），`compute_60` 在支持列表内
- **GPU 默认被生产服务占用**。编译不需要 GPU；**只有计时/正确性运行需要窗口**，窗口由 Router 开关（`tools/svc_stop.sh` / `tools/svc_restore.sh`）。**Worker 绝不可自己停/起 strata**

## 5. 精度策略（已由实测确定，不要重议）

- **累加一律 fp32**。half2 顺序累加会引入 2.2% logit 误差（`04-longctx-verify.md` §2.4）
- half 魔数变体（`1024+n`）**精度不合格**（`bad=18/512`，抵消比 136×），**禁止用于门口径**
- KV 用 ggml `q8_0` 兼容 int8（`04-longctx-verify.md` §1）
- delta-net 状态 **fp32**，不改 fp16
