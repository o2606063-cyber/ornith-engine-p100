#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ornith-1.5-35B-A3B (qwen3_5_moe, 34.66B) @ RTX3050 + 2xP100-16G + 32G DDR4
真实 config.json 参数下的 roofline。均为上界, 不含调度/同步/内核效率损失。
"""
L, H, V = 40, 2048, 248320
N_FULL, N_LIN = 10, 30            # full_attention_interval=4
NQ, NKV, HD = 16, 2, 256          # full attn: GQA 16/2, head_dim 256
LKQ, LKD, LVD, LVDIM = 16, 128, 32, 128
NE, TOPK, MOE_I, SH_I = 256, 8, 512, 512
BPW = {"Q8_0":1.0625, "Q6_K":0.8203, "Q5_K":0.7031, "Q4_K":0.5625, "Q3_K":0.4219}

expert_params = NE * L * 3 * H * MOE_I
embed_params  = 2 * V * H
full_attn_p   = N_FULL * (2*H*NQ*HD + 2*H*NKV*HD + H*NQ*HD)   # q(含 output gate) + k + v + o
lin_attn_p    = N_LIN  * (H*LKQ*LKD + H*LKQ*LKD + H*LVD*LVDIM + LVD*LVDIM*H)
shared_p      = L * (3*H*SH_I + H*NE)
always_on_p   = embed_params + full_attn_p + lin_attn_p + shared_p
active_p      = always_on_p + expert_params * TOPK / NE

KV_TOK_VALS = N_FULL * 2 * NKV * HD          # 10240 vals/token —— 只有 10 层有 KV
STATE_VALS  = N_LIN * LVD * LKD * LVDIM      # 15.7M vals, 与 ctx 无关

class G:
    def __init__(s, n, vram, bw, tf, sm): s.n,s.vram,s.bw,s.tf,s.sm = n,vram,bw,tf,sm
G3050 = G("3050",  8.0, 224*0.80,  9.1*0.40, 86)
P100  = G("P100", 16.0, 732*0.80, 18.7*0.40, 60)
RAM   = 51.2*0.60
GB    = 1e9

def cap(ctx, eq, kvb):
    return (always_on_p*BPW[eq]/GB, expert_params*BPW[eq]/GB,
            KV_TOK_VALS*ctx*kvb/8/GB, STATE_VALS*2/GB)

def decode(ctx, eq="Q5_K", kvb=8, place="par", fa_eff=0.45):
    W_ao  = always_on_p * BPW[eq]
    W_exp = expert_params * BPW[eq] * TOPK / NE
    W_lm  = V * H * BPW[eq]
    B_kv  = KV_TOK_VALS * ctx * kvb / 8
    B_st  = STATE_VALS * 2
    fl_kv = 4 * ctx * HD * NQ * N_FULL                    # full-attn FLOPs/token
    fl_lin= 30 * 2 * LVD*LKD*LVDIM                        # rank-1 更新 FLOPs/token
    P = P100.bw*GB

    if place == "par":       # 两张 P100 各跑一半 expert + 一半 attn head, 每层 2 次小 allreduce
        t_kv   = (B_kv/2)/P
        t_attn = (fl_kv/2)/(P100.tf*1e12)/fa_eff
        t_exp  = (W_exp/2)/P
        t_ao   = (W_ao/2)/P
        t_lin  = ((B_st/2)/P) + (fl_lin/2)/(P100.tf*1e12)
        t_p100 = max(t_kv,t_attn) + t_exp + t_ao + t_lin
        t_3050 = (W_lm)/(G3050.bw*GB)
        return 1/max(t_p100,t_3050), dict(kv=t_kv,attn=t_attn,exp=t_exp,ao=t_ao,
                                          p100=t_p100,d3050=t_3050)
    if place == "pipe":      # 层流水: 0-19 / 20-39, 零同步, 但串行
        half = lambda x: x/2
        t_one = (half(B_kv)/P) + (half(fl_kv)/(P100.tf*1e12)/fa_eff) + \
                (half(W_exp)/P) + (half(W_ao)/P) + (half(B_st)/P) + (half(fl_lin)/(P100.tf*1e12))
        t_p100 = 2*t_one + W_lm/(P100.bw*GB)/2      # lm_head 均摊到两卡各一半 vocab
        t_3050 = 0.0
        return 1/max(t_p100, t_3050), dict(kv=half(B_kv)/P, attn=half(fl_kv)/(P100.tf*1e12)/fa_eff,
                                           exp=half(W_exp)/P, ao=half(W_ao)/P,
                                           p100=t_p100, d3050=t_3050)
    if place == "3050":      # 朴素方案: KV/dense/head 全在 3050, P100 只放 expert
        t_3050 = (B_kv + W_ao + W_lm)/(G3050.bw*GB) + (fl_kv+fl_lin)/(G3050.tf*1e12)
        t_p100 = (W_exp/2)/P
        return 1/max(t_p100,t_3050), dict(kv=B_kv/(G3050.bw*GB), attn=fl_kv/(G3050.tf*1e12),
                                          exp=(W_exp/2)/P, ao=(W_ao+W_lm)/(G3050.bw*GB),
                                          p100=t_p100, d3050=t_3050)
    raise ValueError(place)

def main():
    print("="*82)
    print(f"Ornith-1.5-35B-A3B  total={(always_on_p+expert_params)/1e9:.2f}B  "
          f"active={active_p/1e9:.2f}B  routed experts={expert_params/1e9:.1f}B")
    print(f"40L = {N_LIN} linear_attention + {N_FULL} full_attention | KV 仅 {N_FULL} 层, "
          f"{NKV} KV-head x {HD}  →  {KV_TOK_VALS/1024:.0f}KB/token (fp16) / "
          f"{KV_TOK_VALS/2048:.0f}KB (int8)")
    print(f"线性注意力常量状态 {STATE_VALS/1e6:.1f}M vals = {STATE_VALS*2/1e6:.0f}MB fp16, "
          f"不随 ctx 增长")
    print("="*82)

    print("\n[1] 容量账 (GB)")
    print(f"  {'ctx':>6} {'Q':>5} {'kv位':>5} {'dense':>7} {'expert':>8} {'KV':>6} "
          f"{'state':>6} {'合计':>7} {'/40G':>6}")
    for ctx in (8192, 131072, 262144):
        for eq in ("Q6_K","Q5_K","Q4_K"):
            for kb in (16,8):
                ao,ex,kv,st = cap(ctx,eq,kb); tot=ao+ex+kv+st
                print(f"  {ctx//1024:>5}K {eq:>5} {kb:>4}b {ao:>7.2f} {ex:>8.2f} "
                      f"{kv:>6.2f} {st:>6.3f} {tot:>7.2f} {tot/40*100:>5.0f}%")

    print("\n[2] decode roofline (batch=1, Q5_K expert, int8 KV)")
    print(f"  {'ctx':>6} {'放置':>7} {'tok/s':>7} {'KV':>6} {'attn':>6} {'exp':>6} "
          f"{'dense':>6} {'P100':>7} {'3050':>7}  {'瓶颈':>5}")
    for ctx in (8192, 65536, 131072, 262144):
        for place in ("par","pipe","3050"):
            tps,d = decode(ctx,"Q5_K",8,place)
            bn = "P100" if d["p100"]>d["d3050"] else "3050"
            print(f"  {ctx//1024:>5}K {place:>7} {tps:>7.1f} {d['kv']*1e3:>6.2f} "
                  f"{d['attn']*1e3:>6.2f} {d['exp']*1e3:>6.2f} {d['ao']*1e3:>6.2f} "
                  f"{d['p100']*1e3:>7.2f} {d['d3050']*1e3:>7.2f}  {bn:>5}")

    print("\n[3] 量化档位对 decode 的影响 (128K, par 放置)")
    for eq in ("Q8_0","Q6_K","Q5_K","Q4_K","Q3_K"):
        tps,_ = decode(131072, eq, 8, "par")
        print(f"  {eq:>5}: expert {expert_params*BPW[eq]/GB:>5.2f} GB → {tps:>6.1f} tok/s "
              f"(x MTP 1.4 ≈ {tps*1.4:>6.1f})")

    print("\n[4] lm_head 固定开销 (vocab 248320 untied)")
    for eq in ("Q8_0","Q4_K"):
        b = V*H*BPW[eq]
        print(f"  {eq:>5}: {b/1e6:>4.0f} MB/token → 3050 {b/(G3050.bw*GB)*1e3:>5.2f} ms | "
              f"P100 {b/(P100.bw*GB)*1e3:>5.2f} ms")

    print("\n[5] prefill (算力为主, 三卡合计 ~19 TFLOPS 有效)")
    TF = G3050.tf + P100.tf*2
    for ctx in (2048, 8192, 65536, 262144):
        fl = 2*active_p*ctx + 2*ctx*ctx*HD*NQ*N_FULL + 30*ctx*2*LVD*LKD*LVDIM
        t = fl/(TF*1e12)
        print(f"  prompt {ctx:>7} tok: {fl/1e12:>7.2f} TFLOP → {t:>6.1f} s "
              f"({ctx/t:>6.0f} tok/s 上界)")

    print("\n[6] 指令发射受限修正 —— P100 上 decode 的真实起点")
    print("  实测: mul_mat_vec_q 占 92.4%, 9.25 条 SASS/权重, 有效带宽仅 165.8/607 GB/s")
    print("  → 带宽 roofline 不成立, 用有效带宽反推才是现实值")
    for eq in ("Q6_K","Q5_K","Q4_K"):
        need = (always_on_p*BPW[eq] + expert_params*BPW[eq]*TOPK/NE + V*H*BPW[eq]) / 1e9
        row = f"  {eq:>5}: 每 token 必经 {need*1000:>5.0f} MB"
        for ebw in (165.8, 250, 400, 550):
            row += f" | {ebw:>5.1f}GB/s: {ebw/need:>5.1f} tok/s"
        print(row)
    print("  目标: 9.25 → <3 instr/weight 即 166 → 400+ GB/s, 约 66 → 150 tok/s")
    print("  注: 若改用 fp16 dense + lm_head, 字节数 1.9x 但 GP100 half2 FMA 是 int8 模拟的 4.0x,")
    print("      带宽只用 27% 时反而可能更快 —— 专家装得下的前提下优先 Q8/fp16")

    print("\n[7] MTP 投机解码收益 (mtp_num_hidden_layers=1)")
    for acc in (0.55,0.65,0.75):
        for k in (2,3):
            # 期望接受 token 数 = 1 + sum(acc^i)
            exp_tok = 1 + sum(acc**i for i in range(1,k+1))
            cost = 1 + 0.35*(k-1)     # 验证 k 个 draft 只增加少量权重流量
            print(f"  draft={k} 接受率={acc:.0%}: 期望 {exp_tok:.2f} tok/次 → 净加速 {exp_tok/cost:.2f}x")

if __name__ == "__main__":
    main()
