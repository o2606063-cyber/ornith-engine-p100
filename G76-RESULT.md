# G76 — PROJ 默认可否翻 1：长上下文自然文本放大验证

树 `/home/yu/g76tree`（共享树 `/home/yu/orith-bench` **未动**）。日志/数据 `/home/yu/g76/`。
脚本：`patch.py`（翻默认 + 长 prompt 的 harness 改动）、`mknat2.py`（拼自然文本）、`run2.sh`/`run3.sh`/`run4.sh`（跑）、`acc76.py`（判读）。

## 0. 一句话

**不翻。** 4K/16K 全过，24K 是 PROJ=1 在这两张 P100 上能跑的最大长度、且 top-1 已掉到
94.53%（<95%）；**32K 根本分配不出来**（`output_norm ... out of memory`），
所以「32K 恶化多少」这个数不存在 —— 只能给出到 24K 的曲线 + 每个 4K 块的恶化斜率。

## 1. 测法（同一 prompt、同一 binary，只翻 PROJ）

* 自然文本：`/home/yu/g76/nat32k.txt`，139,992 B ASCII（21 份**互不相同**的英文文档拼成：
  仓库 docs/*.md、ComfyUI/llama.cpp/ghsurvey README、G32..G58 报告等），
  tokenize 后截到 **32000 token**（`ORNITH_PROMPT_TOKENS`）。**非合成 id 阶梯。**
* 一次 32K 的 PROJ=0 跑（`lg32k_p0.txt`，32000 行）作为**参考**；PROJ=1 另跑 n=16000 / n=24000
  （`lg_p1_n16000.txt` / `lg_p1_n24000.txt`），三档取**同一 prompt 的前缀**。
* 参考可用的硬证据：PROJ=1 两次跑在公共前缀 0..15998 行 **逐字节相同**
  （`d91abf832665b26618bbf68b69a01bf8`，diff 0 行）⇒ PROJ=1 与 n 无关；
  PROJ=0 是未改动的逐 token 路径，同样与 n 无关，故 32K 跑的前缀可以当 4K/16K 的对照。
* 命令：`CUDA_VISIBLE_DEVICES=1,2 ... --gpu-only --prefill --n-predict 1 --n-ctx n+10`，
  `ORNITH_PREFILL_BATCH_MOE=1 LAYERMAJOR=1`，`ORNITH_PF_LOGITS=<file>` 拿每 position 的
  argmax/top-5/logprob。计时前 `pkill -9 -x ornith-gpu2`，`nvidia-smi` 4 MiB。

## 2. 三档（+24K）质量表 ← 最重要

| 档 | ppl PROJ=0 / 1 | ppl rel | 全 position top-1 | margin≥0.10 过滤后 top-1 | 对方 argmax 在本侧 top-5 |
|---|---|---|---|---|---|
| **4K** (N=4096) | 50.98606 / 50.95708 | **0.0568%** | **4056/4096 = 99.023%** | 3848/3862 = 99.637% | 4096/4096 = **100.000%** |
| **16K** (N=16000) | 35.34307 / 35.26513 | **0.2205%** | **15273/16000 = 95.456%** | 14616/14970 = 97.635% | 15966/16000 = 99.787% |
| **24K** (N=24000) | 31.76883 / 31.90556 | **0.4304%** | **22686/24000 = 94.525%** | 21762/22453 = 96.922% | 23920/24000 = 99.667% |
| 32K (N=32000) | — | **测不了** | — | — | — |

补充：top-5 集合相同率 4K 87.35% / 16K 54.94% / 24K 47.27%；top-1 logit 差中位
2.1e-3 → 6.7e-2 → 1.0e-1（max 2.8 / 5.2 / 9.7）。

## 3. 恶化曲线（每 4K 块，答案就在这）

| position | ppl rel | top-1 |
|---|---|---|
| 0 – 4K | −0.057% | 99.02% |
| 4 – 8K | −0.293% | 96.19% |
| 8 – 12K | +0.226% | 92.85% |
| 12 – 16K | −0.623% | 93.70% |
| 16 – 20K | **+1.619%** | 93.85% |
| 20 – 24K | **+1.940%** | **91.05%** |

**每一块都比上一块差**（G75 那个 0.165% 是 1414 token 上的累积平均，被前 1K 拉平了）。
按这条斜率，32K 的尾部块会落在 ppl ~2% / top-1 ~90%，累积 ppl 也会越过 0.5%。

## 4. 32K 为什么测不了（这是本单第二个结论）

`g75_alloc` 一次给整条 prompt 分配 `rows=n` 的缓冲：0.1195 MiB/行/卡。

| n | per_card_MiB | 结果（weights 9793 MiB + KV 655 MiB 后 free 5349.5 MiB） |
|---|---|---|
| 16000 | 1912.1 | PASS |
| 24000 | 2868.2 | PASS |
| 28000 | 3346.2 | **OOM `[-7] output_norm card 0`** |
| 32000 | 3824.2 | **OOM `[-7] output_norm card 0`** |

⇒ PROJ=1 的 prefill 上限在 24K～28K 之间。**翻默认等于让 28K 以上的 prefill 直接失败**，
这是比质量更硬的红线。

## 5. 顺带量到的 prefill（含 `--prefill` 单发、含 logits dump 的 `head_ms`）

| n | PROJ=0 | PROJ=1 | PROJ=1 扣掉 dump |
|---|---|---|---|
| 16000 | — | 111.824 tok/s（8.94 ms/tok） | 126.7 tok/s |
| 24000 | — | 107.840 tok/s（9.27 ms/tok） | 121.6 tok/s |
| 32000 | 82.962 tok/s（12.05 ms/tok，dump 33.7 s） | OOM | — |

即长上下文上 PROJ=1 仍有 +30~35%，账是真的；问题只出在**内存**和**尾部位置的质量**。

## 6. 判读

* 判读规则要求「三档 ppl ≤0.5% 且 top-1 ≥95%」：4K ✓、16K ✓（95.456%，刚好过）、
  24K ✗（94.525%），32K 不存在。
* ⇒ **不翻默认**，共享树保持 G75 状态（`model_gpu2.cu ecf916bc`、`main_gpu2.cu ce682159`，
  已核 md5 未变）。翻默认的补丁已写好放在私有树（`model_gpu2.cu ec3755fe`：
  `const int want = e ? atoi(e) : 1;` + 一段说明注释），随时可落。
* 建议的修法（下一单）：把 G75 的批量缓冲**按块分配**（≤8192 行）在 layer-major 循环里滚动，
  内存就与 n 无关，32K/128K 都能跑；质量侧的尾部恶化需要单独研究（可能就是 delta-net
  在长递推上的条件数，和 G72 那条 4.8e4 放大同源）。

## 7. 纪律相关（如实）

* 为跑 32K 只改了 **harness**：`main_gpu2.cu` `G6_MAX_PROMPT 8192→70000`、
  `ORNITH_PROMPT_FILE`（argv 128 KiB 限制）+ `ORNITH_PROMPT_TOKENS`（截断）。
  **算术零改动**；`attn.cu/attn.cuh/deltanet.cu/gemm_q4k.*/moe_batch.*/Makefile.g6` md5 未变。
* 未导出 `ORNITH_DUMP_DIR`；未跑任何会写 dump 的组合（`g75_proj_on` 的 `dump_on` 守卫也没被触发）。
* 本单**没有**落树、没有跑 g1–g4/BARE/SASS，因为判读是「不翻」。
