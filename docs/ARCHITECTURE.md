# 引擎架构

---

## 1. 模型

```
Ornith-1.5-35B-A3B（GGUF arch = qwen35moe）
40 层 = 10 层 full-attention（il ∈ {3,7,11,...,39}）+ 30 层 delta-net（门控线性注意力）
34.66B 总参数 / ~3.2B 激活
Q4_K 量化（4.890 bpw），20.212 GiB
词汇 248,320 / embd 2048 / 门控 8 选 256 专家 / 共享专家 ff 512
delta-net: ssm 4096, state_size 128, group_count 16（Hk=16, Hv=32）, conv_kernel 4, dt_rank 32
```

---

## 2. 切分

**EP2 + TP2**（专家并行 2 × 张量并行 2，两张卡）：

```
权重      9.79 GiB/卡（全部常驻，无流式）
KV        只在 10 个 full-attn 层，从不禁用
递推态    dn_state[30][32][128][128] 全层常驻 device（约 31.5 MB/卡）
跨卡      Gen3 x4，P2P 禁用（开启后退化 10.7×）
```

**关键设计取舍**：**全驻留换速度。** 对照 Strata 用流式（`--kv-resident`、`--expert-cache`）换容量，
它的 decode 是 53 tok/s，我们全驻留是 79 tok/s。

---

## 3. 关键路径

### 3.1 解码（batch = 1）

```
每层：
  1. rmsnorm
  2. full-attn 层：qkv 投影 → RoPE → KV append → scores → softmax → PV → wo 投影
     delta-net 层：qkv 投影 → conv → q k norm → 核心递推（逐 position）→ gate → out 投影
  3. 残差 + 跨卡归约（attn 部分和）
  4. rmsnorm
  5. 路由（top-8）→ MoE（专家 + 共享专家）→ 跨卡归约（MoE 部分和）
  6. 残差
最后：output_norm → lm_head（199 MB）→ logits D2H → argmax
```

**跨卡归约每层 2 次，40 层共 80 次/token。** 每次是 32 KiB 双向交换（P100 无 P2P，走 mapped host）。

### 3.2 预填充

**layer-major 结构**（这是能批量的前提）：

```
for il in 0..39:
    for i in 0..n-1:  层 il 的 attention 部分（第 i 行）
    for i in 0..n-1:  层 il 的 MoE 部分（第 i 行）
```

**为什么必须是 layer-major**：批量需要"同一层同时看到 n 行"。
原来的"逐 token 扫全部 40 层"结构下，每层只有 1 行可批 ⇒ 批量无从谈起。
**这个重构是预填充从 83.7 → 116.62 的前提。**

---

## 4. 主要开关（按依赖顺序）

```
ORNITH_PREFILL_LAYERMAJOR=1     层主序（批量的一切前提）
ORNITH_PREFILL_BATCH_MOE=1      批量 MoE
ORNITH_PREFILL_BATCH_PROJ=1     批量 dense 投影（M=n GEMM）
ORNITH_GEMM_BLKFOLD=1           GEMM 按 half-group 折叠（精度 3.46e-7）
ORNITH_DN_CONV_TILE=1           delta-net conv 批量（逐位不变）
ORNITH_DN_CHUNK=1               delta-net chunked 递推（UNVERIFIED，实测慢 17%）
ORNITH_ROUTE_GRID=<n>           router logits 栅格化（证明无解，勿用）
--kv-f16 / ORNITH_KV_INT8        KV 精度
```

**注意依赖链**：`DN_CHUNK` 的代码住在 `g75_dense_batch` 里，而它被 `BATCH_PROJ` 门控。
**只给 `DN_CHUNK=1` 是空操作** —— 它需要 `LAYERMAJOR + BATCH_MOE + BATCH_PROJ + CONV_TILE + DN_CHUNK` 五条同时。

---

## 5. 回归门

默认路径要求位级等价。四道门：

```
SASS_GUARD   关键 matvec kernel 的指令数不许多一个
             q4k_matvec_r<8,8>  instr=2766  k_total=5.402
             q6k_matvec_r<8,8>  instr=3690  k_total=7.207
KV md5       同一 prompt 的 KV 缓存逐字节相同（2f527fe7... / 86,835,200 B）
GEN32        32 token 的生成 id 序列相同
g1–g4        四组算子级自检：g1 23/23 · g2 9/11（两项 fp16-KV 已知项）· g3 单跑 7/7 · g4 46/46
```

**注意**：`g3` 必须**单跑**，与其他段合跑会因共享进程级 xorshift 流给 6/7。
**注意**：`2f527fe7` 是 **M0B0**（全部批量开关关掉）的红线，不是默认路径的值。

---

## 6. 一个重要的量级事实：GQA 8:1

full-attn 层是 GQA，8 个 q head 共 1 个 kv head。
**这带来 8 倍的算力侧浪费**（PV / scores / softmax 三个 kernel 都要重复处理同一份 KV）。

这一项在早期就量化过：`attn_pv` 修之前只发 8 个 block，而卡上有 56 个 SM ⇒ 带宽只跑到 4.4%。
改成按 ctx 切分后 **32K decode 从 13.2 → 56.1 tok/s（4.2×）**。

---

## 7. 已知的结构性限制

```
1. 批量缓冲随 n 线性涨（约 205 KiB/token/卡）⇒ 32K token 要 6.4 GiB/卡
   滚动分配已设计（5011 → 739 MiB），但一次实现只证了逐位等价，内存没真降
2. 512K 需要 int8 KV（2.51 GiB）+ 块外置（739 MiB）才放得下
3. P100 无 P2P，跨卡只能走 Gen3 x4 的 mapped host ⇒ 80 次归约/token，35 µs/次
4. delta-net 的 chunked 路径占用率不足（三角求解 grid 只有 16 个 block，56 个 SM 用 29%）
```
