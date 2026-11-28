# G64 -- YaRN 上下文外推 (262144 -> 524288)：实现 + 数值门禁 通过，质量验收仅部分

Worker G64, 2026-11-28 09:33-10:30 (+08:00)。私有树 `/home/yu/g64tree`，日志 `/home/yu/g64/`，
GPU 全程空（24/4/4 MiB，无 compute app）。**共享树未被改动。**

## 1. 实现（2 文件，默认全关）

* `rope.cu`（+130 行，`f496be8f` -> 补丁后）：yarn 配置/常量折叠/`mscale` 进表 kernel。
  关键：`theta_j = s_j * theta_e` 线性 ⇒ `s_j` 折叠进 inv_freq，每对常数，kernel 仍一乘。
* `model_gpu2.cu`（+16 行，`feba7fd1` -> `bc3ae84f`）：`inv_freq` 计算处 3 行调用点；
  yarn 关闭时走的是**改动前那条 for 循环，字符级相同**。
* `attn.cu` 未动（`3c8a06f2`），`deltanet.cu` 未动（`9098c603`）。
* 6 个环境变量：`ORNITH_ROPE_YARN`(=1 总开关)、`ORNITH_ROPE_TYPE`(yarn|none 消融腿)、
  `ORNITH_ROPE_FACTOR`(2)、`ORNITH_ROPE_FREQ_SCALE`(1/factor)、`ORNITH_ROPE_ORIG_CTX`(262144)、
  `ORNITH_ROPE_ATTN_FACTOR`(1，乘 mscale)。beta_fast=32/beta_slow=1 固定（ticket 值）。
* 启动实际打印（**每次运行都打一行**）：
```
ROPE_SCALE|type=yarn|yarn=1|factor=2|freq_scale=0.5|orig_ctx=262144|mscale=1.069315|ext_factor=1|beta_fast=32|beta_slow=1|corr_low=14|corr_high=22|n_rot_max=64
ROPE_SCALE|type=none|yarn=0|factor=2|freq_scale=0.5|orig_ctx=262144|mscale=1.000000|...
```
  `corr_low=14 corr_high=22` 与 ticket 的窗口 [14,22]/32 一致；`s_j` 实测 15x1.0、
  0.9375/0.875/…/0.5625 斜坡（j=15..21）、j>=22 全 0.5。
* oracle 逐项核对：`ggml.c:4404-4420`（corr_dim/corr_dims，n_dims=64，floor/ceil，
  与 pair 索引 j 直接比 —— llama.cpp 的原始怪癖，照抄）、`ops.cpp:5818-5839`
  （ramp = 1-clamp、`theta = interp*(1-ramp_mix)+extrap*ramp_mix`）、
  `llama-context.cpp:187-212`（`mscale = 0.1*log(factor)+1`）。

## 2. 数值门禁（硬闸门）-- PASS

独立 float64 参考（`check_rope.py`，从 ticket 公式从零写，不与 C 共享代码），
pos ∈ {0,1,2,1023,131071,262143,262144,524287} × 32 pairs = 256 行：

```
GATE_MS        |PASS|delta=5.599e-11
INVF vs float64|max REL err = 4.829e-08   (float32 cast 预算 6e-8)
GATE_COS_SIN   |PASS|max_abs_err=8.435e-08|limit=1e-6    (pos=262143, pair=13)
native 表对照  |max_abs_err=2.974e-08                    (YARN=0，只吃 float32 舍入)
```

## 3. `YARN=0` 逐字节不变 -- PASS

同一命令（`--ids ids512 --n-predict 32 --gpu-only --prefill --kv-dump`）：
```
native (无 env)      KV md5=2f527fe798a92119eadc70dd6b0fd123 bytes=86835200
ORNITH_ROPE_TYPE=none KV md5=2f527fe798a92119eadc70dd6b0fd123 bytes=86835200
G58/G59 基线          KV md5=2f527fe798a92119eadc70dd6b0fd123 bytes=86835200
YARN=1               KV md5=75dc13798fb9a69f730f03896b051b5e  (开关确实生效)
GEN32 native = [17,20,21,15,15,15,15,15] = G59 记录的 GEN32，first_diff=-1
```
⇒ 默认路径未坏；`type=none` 消融腿就是 native 本身。

## 4. 质量验收 -- 只有一项，且不达标（如实）

| 腿 | needle | ppl 4K | ppl 8K | ppl 512K | gen top-1 一致率 |
|---|---|---|---|---|---|
| YARN=0 native | 未测 | 未测 | 未测 | 未测 | 参照 |
| YARN=1 yarn,2 | 未测 | 未测 | 未测 | 未测 | 512-token 提示 0/32；4K 提示 11/32=34.4% |

* **512K needle 未测**：512K prefill 按 1125 tok/s ≈ 465 s/腿 ×4 腿，超出本单预算。
* **ppl 未测**：引擎只有 `--dump-cuda` 全 logits 行（4K × 151936 × 4B = 2.4 GB/腿），
  两腿 5 GB + 数分钟 numpy，窗口不够。
* 能测的只有贪心 id 一致率：**512 token 提示下第 1 个 token 就翻转**（17 -> 519）。

**这 0/32 是红灯，不是"质量可用"。** 最可疑的是 `mscale=1.069315`：llama.cpp
**把它取消掉了**（`llama-context.cpp:208-212`：`yarn_attn_factor *= 1/(1+0.1*log(factor))`
⇒ 净 factor 1.0；`ops.cpp:5836` 的 `mscale *= 1+0.1*log(1/freq_scale)` 被这一乘抵消）。
即 HF/strata 乘 1.0693、llama.cpp 净乘 1.0，两者不一致，而 G62 的参数表来自 strata。
`ORNITH_ROPE_ATTN_FACTOR=0.93518` 就是净 1.0 那条腿，**一条 env 即可复测**，但本单没时间跑。

⇒ 按 ticket ③1 判据：**未通过（未测）**；不能宣称"512K 质量可用"。

## 5. 门禁

```
SASS_GUARD|q4k_matvec_r<8,8> (ncols=2048)|instr=2766|k_total=5.402|status=PASS
SASS_GUARD|q6k_matvec_r<8,8>|instr=3690|k_total=7.207|status=PASS
SASS_GUARD|summary|status=PASS
SECTION|g1|pass=23|fail=0   SECTION|g2|pass=9|fail=2 (L07 1.268e-03, L11 1.065e-03)
SECTION|g3|pass=7|fail=0     SECTION|g4|pass=46|fail=0
BARE 32 x3: gen_ids_equal=YES first_diff=-1, 3/3 PASS (ms_per_token 11.51)
```
g2 的两条 FAIL 与 G63/G59 同值同因（kv16 边沿），非本单引入。
`ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0` 只给 g1-g4 用（0555 只读，未写入）。

## 6. 下一步（给接手的单）

1. `ORNITH_ROPE_ATTN_FACTOR` 两腿（1.0 vs 0.93518）× 4K ppl/top-1 —— **先定 mscale**。
2. 定完再上 512K：先是 ppl（需要 ≤256 行的稀疏 ppl 工具，别用全 logits），再 needle。
3. 512K needle 至少要给 465 s/腿 × (native, yarn) 的窗口。

ASCII only, LF only.