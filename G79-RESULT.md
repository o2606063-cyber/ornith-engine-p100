# G79 -- 512K needle 验收：目标③-b 的唯一既定判据（32K 口径收尾版）

私有树 `/home/yu/g79tree`（从 `/home/yu/orith-bench` 复制，**共享树未动**，未改任何算术文件）。日志 `/home/yu/g79/`。
`-arch=sm_60`、无 P2P、纯 ASCII+LF、未导出 `ORNITH_DUMP_DIR`、未下载权重。
每条腿计时前 `pkill -9 -x ornith-gpu2`，`nvidia-smi` 复验 1/2 卡 = 4 MiB。

## 0. 一句话

**32K 自然文本 haystack 上，10%/50%/90% 三个深度在 YARN=0 与 YARN=1 下各 3/3 全中（合计 6/6，
两种 rope 的生成逐词相同）；harness 用 position≈0 的 sanity 腿证明无 bug。
68.9K 与 128K 在默认路径上连 prefill 都 OOM（`batch MoE alloc` → rc=-7），
所以「超出 262144 之后质量是否仍对」在本树**测不出来** ⇒ ③-b 证据不足，不是"质量不可用"。**

## 1. 判据 1：成本实测表

haystack = 自然英文技术散文（`/home/yu/g76/natsrc.txt` 227 KB + 62 个 man page 正文 → `corpus.txt` 2.69 MB），
在其中 10/50/90% 处插入三条不同事实，末尾追加提问；真实 token 数由 tokenize-only 侧路打印。

| 档 | 实测 token | prefill 实测 | tok/s | ms/token | 备注 |
|---|---|---|---|---|---|
| 1.1K（sanity） | 1,130 | **9.58 s** | 118.0 | 8.477 | 满预算跑通 |
| 32K | 29,295 | **278.5 s** | 105.2 | 9.508 | 整腿 wall 291 s（含 24 token 生成） |
| 68.9K | 68,900 | **OOM（23 s 死）** | -- | -- | 见 §3 |
| 128K | 130,142 | **OOM（33 s 死）** | -- | -- | 见 §3 |
| 参考（同 binary，G75/G78） | 4,096 | 35.1 s | 116.6 | 8.576 | |

外推（tok/s ∝ n^-0.0525，由 4,096 与 29,295 两点拟合，wall ∝ n^1.0525）：

| 档 | 外推 prefill | 折算 tok/s | 一条腿 |
|---|---|---|---|
| 128K | 1,338 s | 97.3 | ≈22 min（线性 ms/token 拟合给 1,734 s ≈ 29 min） |
| 512K | 5,802 s | 90.4 | **≈97 min**；4 条腿 ≈6.5 h |

⇒ 512K 即使只跑 1 条腿（50% 深度、单一模式）也要 97 min，**成本不允许**；且它同样过不了 §3 的内存墙。

## 2. 判据 2：needle 命中率

needle（三条、事实不同、答案唯一、整词匹配）：
10% = northern archive 口令 **aardwolf** · 50% = central archive **quetzal** · 90% = southern archive **narwhal**。
末尾提问：`...what are the three passphrases? Answer with only the three words, in that order:`
判定脚本 `/home/yu/g79/g79_grade.py`；命中 = 生成文本里出现该整词（"大致相关"不算）。

| 腿 | token | prefill | 10% | 50% | 90% | 生成（截断） |
|---|---|---|---|---|---|---|
| **32K YARN=0** | 29,295 | 278.5 s | **HIT** | **HIT** | **HIT** | `A. aardwolf, quetzal, narwhal B. aardwolf, quetzal, narwh...` |
| **32K YARN=1** | 29,295 | 278.5 s | **HIT** | **HIT** | **HIT** | 同上（逐词相同） |
| 68.9K YARN=1 | 68,900 | OOM | -- | -- | -- | `G6_ERR code=-7 batch MoE alloc (rows=275072) failed` |
| 128K YARN=1 | 130,142 | OOM | -- | -- | -- | `G6_ERR code=-7 batch MoE alloc (rows=525824) failed` |
| 128K YARN=1 `BATCH_MOE=0` | 130,142 | 主动杀于 8 min | -- | -- | -- | 用户叫停；13.6 GB/卡、GPU 100%，无 PREFILL 汇总 |

**32K 命中率 = 3/3（YARN=0）+ 3/3（YARN=1）= 6/6。** 32K 远在训练范围（262,144）内，
YaRN 是全局频率重映射、在短上下文本就不该有差别 ⇒ **这次测量不能用来判 YaRN 有效/无效**（两者逐词相同）。

## 3. 128K/68.9K 的拦路虎是 prefill 内存，不是质量

128K（`--kv-f16 --n-ctx 130206`）：KV f16 每卡 1.33 GB + 权重 9.79 GB ⇒ 开跑后每卡 `free=4.7 GB`；
`PREFILL_LAYERMAJOR|layout|rows=130142|per_card_MiB=2033.5` 之后，再要
`batch MoE alloc (rows=525824 ≈ 4.04×n)` 就 `output_norm card 0: out of memory`。
68.9K 同样死在 `batch MoE alloc (rows=275072)`；29.3K（每卡 used 10.5 GiB）刚好塞下。

⇒ 一次性 prefill 的行缓冲随 n 线性增长（layout 8 KiB/token + batch MoE ≈4 行/token），
**本树一次 prefill 的实际上限在 29.3K～68.9K token 之间**，没有 chunked prefill 开关。
这与 ③-a 曾经的「512K 机械可达」不矛盾也不等价：那次只证明 `--n-ctx 524288 --kv-f16` 的 **KV 缓存**能分配
（短 prompt + 大 n_ctx），没证明 512K token 的 **prompt** 能 prefill 进去。

## 4. harness sanity（先证明不是 harness bug）

needle 放在正文开头（position ≈ 0，1,130 token haystack）：
- YARN=0：`A. aardwolf` → **HIT**，一次命中 ⇒ tokenizer / 提问 / 判定链正常。
- YARN=1：24 token 预算内还在 `<think>` 里推理（`Answer: <think> The document mentions three security passphrases...`）
  ⇒ **不是 miss，是判据被截断**，需更大 `--n-predict` 才能判；不能当成 YARN=1 短上下文失效的证据。

## 5. `PREFILL|` 行里 `launch=0` 的原因（专用排查）

`launch=` 与 `gemv=` **在 layer-major prefill 路径上不是"0 次"，而是"没有插桩"**：
- `launch=` 只由 `g8_prof_cnt()`（`model_gpu2.cu:3345`，唯一入口是 `G8_CNT` 宏）自增，G8_CNT 的 19 个
  调用点全在**逐 token** 的 MoE/GEMV 路径（4597～4943 行）；`gemv=` 由 `g6_gemv()`（2801 行）自增，同样是逐 token 路径。
- layer-major 扫层 `g70_prefill_layer_major()`（6864 行）直接发 `orn_gemm_q4k_ex` / `moe_batch` / attn kernel，**不经过这两个计数器**。
- **正向对照**：同一个 32K 进程里，prefill 之后的 24 步 decode 尾打印 `gemv=242 launch=960`
  ⇒ 计数器本身没坏，只是 prefill 路径不记账。
- prefill 行里**可信**的数字：`wall_ms`/`tok_s`、`dense_ms`、`sync_ms`（40,358 ms = 14.5%）、`moe_ms`、
  `align_ms`（1,041 ms）、`n_reduce`（2,343,600，由 attn core 自己计数）。
⇒ **以后不要用 `launch=` 当 prefill 的证据**，要用也只用在 decode 段。

## 6. 判读

1. **32K：质量对**，YARN=0 / YARN=1 各 3/3（6/6），生成逐词相同。
2. **128K / 512K：测不出来**（prefill OOM + 成本），与 needle 质量无关。
3. **③-b（超出 262144 后质量仍对）：证据不足，不能判通过。** 要判它得先有 chunked prefill
   或把 layout / batch-MoE 行缓冲改成按块分配 —— 那是**工程改动**，不是测量能解决的。
4. YaRN 有效性：在唯一能跑的 29.3K 上两模式逐词相同 ⇒ 本次数据**不支持也不否定** YaRN。

## 7. 产物 / 复现

- 树：`/home/yu/g79tree`（共享树 `/home/yu/orith-bench` 未动）。改的只有 `main_gpu2.cu`（harness，无算术）：
  `ce682159` → `d684d77b` → `3b03a0f6` → **`9d4bd39f`**（G6_MAX_PROMPT 8192→140000、static prompt、
  `ORNITH_PROMPT_FILE`/`ORNITH_PROMPT_TOKENS`/`ORNITH_TOK_ONLY` 三个侧路、`GEN_TEXT|` 逐 token 反 detok 打印）。
  binary `bin/ornith-gpu2` md5 `b2682381be60f7b17dc81b61f2feeeb8`（patch3 后重编）。
- 语料/脚本：`corpus.txt`（2.69 MB）、`g79_mk.py`（插针+提问）、`g79_gen.sh`、`g79_leg2.sh`（单腿）、
  `g79_grade.py`（判定）；haystack `hs32k.txt`(29,295) `hs64k.txt`(68,900) `hs128k.txt`(130,142)
  `hs_small_p0.txt`(1,130, 针在 pos0)。
- 日志：`run_hs32k_y0.log` `run_hs32k_y1.log` `run_hs64k_y1.log` `run_hs128k_y1.log`
  `run_hs128k_y1_bmo0.log`（被杀）`run_sanity_p0_y0.log` `run_sanity_p0_y1.log`、`build.log`。
