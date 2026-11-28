# W0-A sweep: ornith-q4.gguf on 2×Tesla P100 (16,262 MiB free each)

Model: `/home/yu/models/ornith35b/ornith-q4.gguf` (Q4_K, 4.890 bpw, 20.212 GiB), `-ngl 99 -t 8`, tg=128.

| split-mode | depth | reps | pp512 | tg128 | verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| layer | 0 | 3 | 456.80 | 53.8 | PASS |
| layer | 16384 | 3 | 363.66 | 51.8 | PASS |
| layer | 131072 | 1 | n/a | 41.6 | PASS |
| row | 0 | 3 | n/a | n/a | FAIL |
| row | 16384 | 3 | n/a | n/a | FAIL |
| row | 131072 | 1 | n/a | n/a | FAIL |
| tensor | 0 | 3 | 576.87 | 54.4 | PASS |
| tensor | 16384 | 3 | 489.42 | 53.9 | PASS |
| tensor | 131072 | 1 | n/a | 48.0 | PASS |

`n/a` = 该组未测（depth 0 的 pp512 未采集；128K 组 prompt=0 只测 decode；row 组模型加载即失败）。

## 观察

tensor 全面最优：depth 0 54.4 tok/s（vs layer 53.8），16K 53.9（+2.1 对 layer），128K 48.0（+6.4，领先 15%）。tensor 折损更缓：0→128K 只掉 12%，layer 掉 23%。pp512 上 tensor 也全面领先（576.9 / 489.4 vs layer 364），16K 时 pp512 掉 15% 而 layer 掉约 40%（layer d0 pp512 未测，以 tensor d0 为基）。row 三组全部在 0.6 s 内失败（`failed to load model`，加载阶段即退出，与 depth 无关），row 在本机型/本量化下不可用。无 INVALID、无降频、无 >80 °C（t0 ≤ 56 °C，各组 dur 正常），tg128 全部远高于 15 保险丝。
