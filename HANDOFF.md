# 接手须知（HANDOFF）

> 新会话从这份文件开始，然后读 `STATE.md` 的 §104–§113（最近 10 节）。
> 不需要重新设计任何东西 —— 方向已经收敛，剩下的都是执行。

---

## 1. 现在在哪

```
预填充   122.57 tok/s（er 5.1%，已转正默认，五项判据全部实测通过）
解码     last-step 12.6 ms/token ≈ 79 tok/s（未动）
上下文   容量已通（strata 上 n_ctx 524288 实测 loaded），速度卡在预填充
```

**构建树：`/home/yu/g127tree`（bin md5 `5dedeb8b13ff`）**
**已验证良好态，不要从别的树出发。**

---

## 2. 瓶颈结论（一句话）

**预填充时间 ≈ 每 position 的发射次数（40 层 × 24 = 960）× 每次发射代价（4.13–7.60 µs，随 GPU 队列深度上升）。**

支撑数据（`STATE.md` §108）：

| n | dense/position | wall/token | tok_s |
|---:|---:|---:|---:|
| 512 | 3.970 | 8.20 | 121.95 |
| 1024 | 4.767 | 8.03 | **124.60** ← 当前最优点 |
| 2048 | 5.344 | 8.07 | 123.95 |
| 4096 | 7.300 | 8.16 | 122.6 |

**wall/token 在四个 n 上恒定（SD<1%）⇒ 内部构成在变、总量不变 ⇒ 只能靠压发射次数。**

**已被证伪，不要再试**（详见 §105 / §110）：
```
✗ GEMM grid 改成 x=M 提 L2 复用  → 当前 x=N 已最优
✗ 两个 core（attn/dn）是主战场    → 实测 0.0%
✗ 每 position 重读整层权重        → 权重估计错 12 倍，带宽只解释 0.63 ms
✗ 91% 是发射、7.63 µs/次          → 被 n=512 的 4.13 µs 推翻
```

---

## 3. 下一步（按价值排序）

### ① 最高价值：PROJ=1 的 router 拆分（预期 +40%）

```
PROJ=0（现默认）116.62 tok/s
PROJ=1（批量投影）163.60 tok/s   ← 收益就在这里
拦路虎：MoE top-k tie-break ⇒ 24K 自然文本逐 4K 块 ppl 最差 16-20K +1.29%（门 ≤0.5%）
```

**想法（未验证）：router 权重极小（每层 2048×256 = 0.5 MB）。让 router 保持逐 position 的 GEMV 原路径（位级一致），只把其余投影批量化 ⇒ 既拿到带宽/发射收益，又保住位等价。**

第一步动作：读 `g75_dense_batch`，确认它是否把 router 也一起批量化了。若是，把它拆出来。

### ② dense 那一半 reduce 批量化（预期 +4.6%）

```
MoE 那一半已批量（g71_moe_tail）⇒ 已交付 +5.1%
dense 那一半仍在 g6_layer_attn @5172 逐 position
方案见 STATE §100：四处改动 + 三个风险点（dump/ta 副作用、bj 分配失败回退、阶段状态清零）
关键未知已解：bj 只在 PROJ=1 时分配（model_gpu2.cu:7030）⇒ 需 (pj_on || br_on)
```

### ③ g6_dense 内部子步骤计时（决定 ① 之外还能不能有别的路）

```
在 g6_dense(g, c, il, pos) 内部按子步骤插 host 时钟（不同步、不加 cudaEvent）
n=1024 跑一次 —— 回答"960 次发射里哪些是必要的"
```

### ④ 收尾项

```
g3 单跑（合跑给 6/7 是文档记录的 xorshift 共享伪影；run_selftest.sh 不支持分段）
```

---

## 4. 硬约束（全是踩过的坑）

```
跑测试前        bash /home/yu/orith-bench/svc_stop.sh   （三卡被 strata 占满）
脚本必须带      trap restore_svc EXIT                    （本轮验证 10+ 次都回到 PROD=200）
恢复后必须      curl 8080/v1/models == 200
补丁脚本        必须接受树根参数，锚点从【目标树】取，不要从本地副本取
锚点写法        行扫描（唯一单行 + 向上找外层 for），不要多行文本匹配
CRLF 文件       按字节编辑，已有 CRLF 就不要再做全局 \n→\r\n（会造成 \r\r\n，111 个错误）
开关实验        先 grep 它自己的标记；标记没打印 ⇒ 数字全部无效（已四次栽在这）
估算            「每层/每 position 多少字节」必须从张量形状算，不许按总量均分（五次误导）
一次脚本        只跑一个大任务（连跑两个二进制会让第二个的日志被截断成 0）
PowerShell      `=>` 会被当重定向；`$i:` 会被当盘符 ⇒ 用消息文件 / ${i}
传脚本          一律 base64，不要内联带括号的 ssh 命令
```

---

## 5. 判据（交付时必须全过）

```
KV md5        同一 prompt 逐字节相同（n=4096 自然文本基线 efb3c2e7145bca8fb28ee1c2b2968ad5）
GEN32         32 token 生成 id 序列相同（基线 17 20 21 15×29）
SASS_GUARD    q4k 2766/5.402、q6k 3690/7.207（engine/cuda/matvec_sass_guard.sh，不需 GPU）
3 跑中位数     tok/s
g1–g4         g1 23/23 · g2 9/11 · g3 单跑 7/7 · g4 46/46（84/87 是合跑的正常结果）
```

---

## 6. 环境

```
主机      debian-ip = 192.168.50.127，root 免密
GPU       GPU0 = RTX 3050（生产用），GPU1/GPU2 = Tesla P100-16GB（sm_60）
          无 P2P；PCIe 物理 Gen3 x4（不可修，上界约 0.50 ms/token）
服务      strata-iq2xs（systemd，enabled，8080，占满三卡）
          llama-mimo9b（systemd，enabled，8081，占 3050）
          gdm3 active（与 strata 共存正常）
编译      debian 上有 nvcc 12.9：/usr/local/cuda-12.9/bin/nvcc
          ★ 必须在 debian 上编译（WSL 的 glibc 2.43 在 debian 2.41 上跑不起来）
```

---

## 7. 已否决的路线（不要重开）

```
router 栅格化            A 与 B 在栅格轴上差两个数量级，无交集（§G109）
批量投影直接翻默认       真因是 MoE top-k tie-break，不是精度
跨卡归约不阻塞           窗口 = 0
publish 融合             撞 SASS 红线
手写 SASS                已证伪（发射率只用到 6.6–17.7%）
跳层 / 跨层合并 scan / cluster（sm_60 不支持）
```
