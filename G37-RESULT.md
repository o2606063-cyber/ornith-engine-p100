# G37 RESULT · KV 死 slot 清理（上下文 64K → 299K，位等价）

日期 2026-11-28 · 目标机 192.168.50.127（2×Tesla P100 16GB，sm_60）
源目录 `/home/yu/orith-bench/engine/cuda` · 日志 `$HOME/g37/*.log`

## 1. 改了什么

| 文件 | md5 前 → 后 |
|---|---|
| `cuda/kvcache.cu` | `cedb994d4d0adc5d0c9eab2f1d87353d` → **`041515438219ec0e8684660c0a7e1ba7`** |
| `cuda/model_gpu2.cu` | `5d33f8cc3a78bb0d00e40d954a0a843a` → **`7f8fba363a7221165bf9bebf60d73d62`**（+384 B，4 行导出） |
| `cuda/attn.cu` | `3bc7930e9ac208f1b082d56ccfe5b85f` **未变**（一字未动） |
| `cuda/matvec.cu` / `g21_rsel.cuh` | `5c2bd792…` / `965996a8…` 未变 |

- `orn_kv_new` 里建 `slot_of[n_layer]`：full-attn 层 → 紧凑 slot `0..9`，delta-net → `-1`；
  K/V 各只分配 `n_slot` 个 `[n_ctx][n_head_kv*head_dim]` 块。
- **不复制层表**：`kvcache.cu` 用 weak 引用 `extern "C" int orn_g6_is_full_attn(int) __attribute__((weak))`，
  该符号在 `model_gpu2.cu` 里是一行转发 `{ return g6_is_full_attn(il); }`（既有唯一层表）。
  链接里没有 driver 的构建（`bin/gpu-selftest`、`attn_selftest`）weak 符号为 NULL ⇒ 自动退回旧的
  40-slot 布局，所以 G2 自检路径与判定完全不变。
- 回退开关 `ORNITH_KV_TRIM=0`（默认开）⇒ 旧 40 slot 行为。
- OOM 提示：K/V 分开 malloc，各自报 `K` / `V`、自身字节数、以及**合计**需求；成功时也打印实际字节数。
- 读写接口签名、`attn.cu` 行序、每层行内容均不变 ⇒ 位等价是构造保证，不是重新验证出来的。

## 2. 判据结果

| 门 | 结果 |
|---|---|
| `make -f Makefile.g6 all`（clean） | **RC=0，0 error**（`g37/clean.log`, `g37/build_clean.log`） |
| `matvec_sass_guard.sh` | **SASS_GUARD\|summary\|status=PASS**；`q4k 2766 / 5.402`、`q6k 3690 / 7.207` 未动 |
| g1 | **23/23** |
| g2 | **9/11**（L07 1.27e-3、L11 1.07e-3，两项 fp16-KV 舍入，已知基线） |
| g3 | **7/7** |
| g4 | **46/46** |
| BARE 32 token ×3 | **EQUAL / EQUAL / EQUAL**；79.7 / 80.0 / 81.1 tok/s，中位 **80.0**（基线 80.4，−0.5%） |
| `--n-ctx 131072` | **FAIL_OOM → OK（rc=0）** |
| `--n-ctx 262144` | **OK（rc=0）** |

`ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0`（CPU oracle 正版 dump，204 个文件）。

## 3. cudaMalloc 字节数（每卡，单方向）

| n_ctx | trim=0（旧 40 slot） | trim=1（10 slot） | 比 |
|---:|---:|---:|---:|
| 45 (BARE) | 460,800 ×40 = 18,432,000 | **460,800** | 1/40 |
| 131072 | 5,368,709,120（V 失败；合计需 10,737,418,240） | **1,342,177,280** | **1/4** |
| 262144 | — | **2,684,354,560** | |

trim=0 回退实测日志：
```
orn_kv_new: V cudaMalloc 5368709120 B failed: out of memory
orn_kv_new:   K is already held (5368709120 B), so this cache needs 10737418240 B in
              total (40 slot(s) over 40 layer(s), n_ctx=131072, f32, trim=0)
```
即旧代码那句 `cudaMalloc 5368709120 B failed` 只是**一个方向**，真实需求是两倍。

## 4. 已知遗留（本单未动，需另开工单）

- `model_gpu2.cu:2084` 的 `dc->vram +=` 仍按 `hp->n_layer`（40）计 KV，因此
  `g6: open ok … vram~20264.0 MiB` 这类**日志数字仍高报约 8 GB**（只是打印，不参与分配/判定）。
- K/V 仍各自 `cudaMemset` 全量清零：trim 之后这笔 memset 也随之变成 1/4。

## 5. 证据

- `ls -la bin/`、md5、build rc：`/home/yu/g37/step3.log`
- 全部 GPU 运行日志：`/home/yu/g37/{bare1..3,ctx131072,ctx262144,ctx131072_trim0,g1..g4}.log`
- clean build 与验收运行用的（增量链接）二进制同尺寸 25,452,632 B，仅 build-id/DWARF 有 240 B 差异。
