# G110 — 批量 delta-net 首次上机（进行中）

## 0. 结论先行（截至 19:02）

| 判据 | 状态 | 结果 |
|---|---|---|
| ① `=0` 红线 | **PASS** | KV md5 `2f527fe798a92119eadc70dd6b0fd123` / 86,835,200 B，与基线逐位相同 |
| ② `=1` 能否跑起来 | **NO-GO（不是崩溃，是没进去）** | 见 §2：`ORNITH_DN_CHUNK=1` 单独是空操作 |
| ③ 逐层 rel diff | 工具就绪，未跑 | 钩子二进制已编好 |
| ④ prefill tok/s | **未测** | 被 §2 的结构事实卡住，修正配置后待跑 |

**本单最重要的一条产出不是性能数，而是：工单给的 `=1` 开法是空操作。**
用 `ORNITH_DN_CHUNK=1` 跑出来的"无收益"是假阴性。

## 1. 环境事实（推翻了交接文档里的两条）

```
· debian（192.168.50.127）本机有 nvcc 12.9 + gcc 14，二进制必须在这里编
  （/usr/local/cuda-12.9/bin/nvcc；现有 g85tree 二进制就是用 12.9 编的）
· WSL 编出来的二进制在 debian 上跑不了：GLIBC_2.43 not found（debian 是 2.41）
· Makefile.g6 的 G6CU 缺 gemm_q4k.cu / moe_batch.cu（G74 d1ca4cb7 的修复没进这棵树）
  ⇒ 补上后一次编过，无 undefined
```
编译命令（在 `/home/yu/g110tree/tree/engine/cuda`）：
```
make -f Makefile.g6 -j8 bin/ornith-gpu2 \
  NVFLAGS="-O3 -g -lineinfo -arch=sm_60 -Xptxas -O3 -DORNITH_DN_CHUNK=1 -I../include -I."
```
产物 md5 **e9773479**（perf）/ **14ba7735**（+G85 LDIFF 钩子，纯观察）。

## 2. ★ 结构事实：`=1` 要三条同时成立（read from code）

批量 delta-net 的代码在 `g6_moe_batch()`（`model_gpu2.cu:6047` 起），guard 在 `:6827`：
```c
int dn_chunk_on = 0;
if (!full && conv_batched && orn_dn_chunk_enabled() &&
    !g->dump_on && !g->ta_on &&
    orn_dn_chunk_bank_ok(g->nk_c, g->nv_c, g->ssm_hd))
    dn_chunk_on = 1;
```
其中
```
conv_batched = (!full && n >= 2 && orn_dn_conv_tile_on())        // :6688
orn_dn_conv_tile_on(): 只认 ORNITH_DN_CONV_TILE 首字符=='1'，默认 0   // deltanet.cu:868
g6_moe_batch() 只被 LAYER-MAJOR prefill 调用（:7505 ORNITH_PREFILL_LAYERMAJOR=1）
```
⇒ **真正生效需要 `ORNITH_PREFILL_LAYERMAJOR=1` + `ORNITH_DN_CONV_TILE=1` + `ORNITH_DN_CHUNK=1`。**
只给 `ORNITH_DN_CHUNK=1`：`conv_batched=0` ⇒ `dn_chunk_on=0` ⇒ **静默走回 per-token**。

几何守卫静态核对（必过）：
```
ssm.state_size=128 == G105_D(128) ; Hk=16 / Hv=16~32 ≤ G105_HMAX=32 ; Hv%Hk=0
```

## 3. 判据 ①：`=0` 红线 —— PASS

```
env -i ... ORNITH_DN_CHUNK=0 ORNITH_PREFILL_LAYERMAJOR=0 ORNITH_PREFILL_BATCH_MOE=0 \
  ORNITH_PREFILL_BATCH_PROJ=0 ORNITH_GEMM_2LVL=0 \
  ./ornith-gpu2 $GG --ids "$(cat /home/yu/g58/ids512.txt)" --n-predict 32 \
    --gpu-only --prefill --parity-out ... --kv-dump ...
rc=0  KV md5=2f527fe798a92119eadc70dd6b0fd123  bytes=86835200  (want 同值)
PREFILL|n=512|wall_ms=5822.476|tok_s=87.935
```
⇒ `-DORNITH_DN_CHUNK=1` 编译出来的二进制，在运行时 `=0` 下**行为未变**（逐位 KV 相同）。

## 4. 判据 ②：`=1` 首次运行 —— rc=0，但没进批量路径

```
rc=0   KV md5=2f527fe7...（与 =0 逐位相同，86,835,200 B）
PREFILL|n=512|wall_ms=5825.336|tok_s=87.892      (=0 是 87.935，差 0.05%)
log 里 G103_CONV_TILE 标记【完全没出现】 ⇒ orn_dn_conv_tile_on() 从未被调用
```
**"=1 与 =0 逐位同 md5"不是等价性证据，是没进去的证据**（我的 ①② 跑在 `LAYERMAJOR=0`，
连 `:6688` 那行都没执行）。

## 5. 判据 ③：逐层 rel diff —— 工具就绪，未跑

```
钩子：G85 的 ORNITH_G85_LDIFF 原样移植到 model_gpu2.cu（residual add 之后
      memcpy lx[0] 的 n*ne 行到 host，按层顺序写一个文件；纯观察，不改算术）
      位置：层循环末尾、G71_XTRACE 块之后
二进制：/home/yu/g110/bin/ornith-gpu2-hook  md5=14ba7735（与 perf 同一树 + 钩子）
判读：python3 d3_ldiff.py ld_A.bin ld_B.bin -> 每层 max_rel / l2_rel，判 <=1e-6
```
树：`/home/yu/g110hook/tree`（perf 树的副本，perf 二进制不受影响）。

## 6. 判据 ④ prefill tok/s —— **未测**

**没有测到，不填任何数。**

原因（按时间顺序）：
```
18:54 我的 ①② 跑完（当时两卡 free=16266，成功分配 10.3 GB）
18:58 s3（4 条探针）开始 flock 排队
19:01-19:07 nvidia-smi 每次都是 pid<...> ./bin/ornith-gpu2 cwd=/home/yu/g106probe/engine/cuda
          （G109 的 route/ppl 连跑），每卡占 10370 MiB，free 只剩 5894 < 9793 权重
19:07 停掉自己的排队脚本，交回窗口
```
**⇒ 阻塞原因 = 与 G109 的跑争卡（不是崩溃、不是代码问题）。**

## 7. 卡占用的事实核查（推翻了"X/GNOME 占着 P100"的说法）

```
19:07:15
  gpu0 (RTX 3050) : used 24 MiB      ← 显示栈在这里
  gpu1 (P100)     : used 10376 MiB  ← pid 2658105  ./bin/ornith-gpu2
  gpu2 (P100)     : used 10376 MiB     cwd=/home/yu/g106probe/engine/cuda
                                       --case rte1 --n-ctx 4106
  gpu.lock 持有者：pid 2645708  bash g109_b.sh 131072 524288
反向证据：18:54:05 我的日志 cards free gpu1=16266 gpu2=16266，随后
  "used_by_us=10305.8 MiB  OK(<15GiB)" 在两张卡上各成功分配一次
⇒ 两张 P100 在 18:54 是**完全空闲**的，且 10.3 GB 分配成功过。
⇒ 现在 free=5894 的唯一原因是 G109 在跑，**不是显示栈常驻**。
⇒ 不需要重启、不需要把显示限制到 3050 来"释放 P100"。
```

## 8. 下一个窗口该怎么跑（配置已钉死）

```bash
# 必要条件（缺一即静默落回 per-token）
ORNITH_PREFILL_LAYERMAJOR=1     # 批量代码在 g6_moe_batch()，只有 layer-major 走
ORNITH_DN_CONV_TILE=1           # conv_batched 的前置，默认 0
ORNITH_DN_CHUNK=1               # 本体

# A' (DN=0) vs B' (DN=1) 其余完全相同 + 同 binary
n=4096: ORNITH_PROMPT_FILE=/home/yu/g78/nat32k.txt ORNITH_PROMPT_TOKENS=4096
        --gpu-only --prefill --n-predict 1 --n-ctx 4104
判读前先看 log 里 G103_CONV_TILE|on=1 和 PREFILL_LAYERMAJOR|on=1 都在
再比较 KV md5：A' 与 B' **应当不同**；相同 ⇒ 还是没进去
脚本：/home/yu/g110/s5_full.sh（本地 g110/s5_full.sh）
```

## 9. 纪律核对

```
· 未 pkill 任何 ornith-gpu2（唯一一次 kill 是我自己的 s3_engage.sh，按 cmdline 精确匹配）
· 全程 flock -n 排队，未抢锁；每跑前查 memory.free >= 15000
· 未导出 ORNITH_DUMP_DIR；-arch=sm_60；日志在 /home/yu/g110/
· 未改任何 kernel 算术（只加了一个纯观察钩子，且在树的副本里）
· 跨机传输全部 scp/rsync
```
