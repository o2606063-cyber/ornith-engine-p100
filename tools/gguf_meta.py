#!/usr/bin/env python3
"""Read-only GGUF header parser: per-tensor ggml_type distribution + byte totals.
Pure metadata read (does not touch tensor data). No GPU involved.
"""
import sys, struct, collections

MAGIC = 0x46554747

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}
# bytes per block, and elements per block
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36), "Q2_K": (256, 84), "Q3_K": (256, 110),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110),
    "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56),
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
}

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: None,
      9: None, 10: 8, 11: 8, 12: 8}


class R:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def i32(self):
        return struct.unpack("<i", self.raw(4))[0]

    def s(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u32()
            n = self.u64()
            if et == 8:
                return [self.s() for _ in range(n)]
            if et == 9:
                return ["<nested-array>"] * n
            return [self.val(et) for _ in range(n)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        return struct.unpack(fmt, self.raw(struct.calcsize(fmt)))[0]


def main(path):
    f = open(path, "rb")
    r = R(f)
    if r.u32() != MAGIC:
        print("not a gguf file"); return 1
    ver = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    print(f"file        : {path}")
    print(f"gguf version: {ver}")
    print(f"tensors     : {n_tensors}   kv pairs: {n_kv}")

    kv = {}
    for _ in range(n_kv):
        k = r.s()
        t = r.u32()
        v = r.val(t)
        kv[k] = v

    # architecture / key facts
    for k in ("general.architecture", "general.name",
              "general.file_type", "general.quantization_version"):
        if k in kv:
            print(f"{k:38s}: {kv[k]}")
    arch = kv.get("general.architecture", "?")
    for suf in ("block_count", "context_length", "embedding_length",
                "expert_count", "expert_used_count", "attention.head_count",
                "attention.head_count_kv", "attention.key_length",
                "attention.value_length", "rope.freq_base",
                "expert_shared_count", "nextn_predict_layers"):
        k = f"{arch}.{suf}"
        if k in kv:
            print(f"{k:38s}: {kv[k]}")

    types = collections.Counter()
    bytes_by_type = collections.Counter()
    total_elems = 0
    per_layer = collections.defaultdict(collections.Counter)
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        _off = r.u64()
        tname = GGML_TYPES.get(tt, f"UNKNOWN{tt}")
        ne = 1
        for d in dims:
            ne *= d
        total_elems += ne
        types[tname] += 1
        blk_e, blk_b = BLOCK.get(tname, (1, 4))
        nbytes = ne // blk_e * blk_b
        bytes_by_type[tname] += nbytes
        if name.startswith("blk."):
            try:
                layer = int(name.split(".")[1])
            except (IndexError, ValueError):
                layer = -1
            per_layer[layer][tname] += nbytes

    print("\n--- tensor type distribution ---")
    tb = sum(bytes_by_type.values())
    for t, cnt in types.most_common():
        b = bytes_by_type[t]
        print(f"  {t:10s} {cnt:4d} tensors  {b/2**30:9.3f} GiB  {100*b/tb:6.2f}%")

    print(f"\ntotal params (incl. padded)  : {total_elems/1e9:.2f} B")
    print(f"total weight bytes           : {tb/2**30:.3f} GiB  ({tb/1e9:.2f} GB)")
    print(f"average bits per weight      : {tb*8/total_elems:.3f} bpw")

    print("\n--- per-layer type map (layer: types) ---")
    for layer in sorted(per_layer):
        row = per_layer[layer]
        parts = [f"{t}" for t in row]
        print(f"  blk.{layer:<2d}: {'/'.join(parts)}")

    # ---------------- active weight bytes per decoded token ----------------
    f.seek(0)
    r = R(f)
    r.u32(); r.u32()
    n_tensors = r.u64(); n_kv = r.u64()
    for _ in range(n_kv):
        r.s(); t = r.u32(); r.val(t)

    n_expert = kv.get(f"{arch}.expert_count", 0) or 1
    n_used = kv.get(f"{arch}.expert_used_count", 1) or 1
    n_layer_used = 40  # blk.40 holds the MTP/nextn head, unused in normal decode

    dense_b = 0          # read fully every token
    moe_full_b = 0       # routed experts, all of them (if all were read)
    moe_active_b = 0     # routed experts, only n_used of n_expert
    embed_b = 0
    mtp_b = 0
    moe_rows = 0
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        r.u64()
        tname = GGML_TYPES.get(tt, "?")
        ne = 1
        for d in dims:
            ne *= d
        blk_e, blk_b = BLOCK.get(tname, (1, 4))
        nb = ne // blk_e * blk_b
        if name.startswith("blk.40."):
            mtp_b += nb
        elif name.startswith("blk."):
            try:
                layer = int(name.split(".")[1])
            except (IndexError, ValueError):
                layer = -1
            if layer >= n_layer_used:
                mtp_b += nb
            elif "token_embd" in name:
                embed_b += nb
            elif "_exps." in name:
                moe_full_b += nb
                moe_active_b += nb * n_used / n_expert
                moe_rows += 1
            else:
                dense_b += nb
        elif "token_embd" in name or "output.weight" in name:
            if "token_embd" in name:
                embed_b += nb
            else:
                dense_b += nb
        else:
            dense_b += nb

    active = dense_b + moe_active_b
    print("\n--- per-token weight traffic (decode, batch=1) ---")
    print(f"routed experts           : {n_used}/{n_expert} active")
    print(f"  all experts on disk    : {moe_full_b/2**30:8.3f} GiB  ({moe_rows} tensors)")
    print(f"  active slice per token : {moe_active_b/2**30:8.3f} GiB")
    print(f"dense always-read        : {dense_b/2**30:8.3f} GiB")
    print(f"token_embd (gather only) : {embed_b/2**30:8.3f} GiB   (counted as ~0)")
    print(f"MTP / nextn blk.40       : {mtp_b/2**30:8.3f} GiB   (unused in decode)")
    print(f"ACTIVE per token         : {active/2**30:8.3f} GiB = {active/1e9:.3f} GB")

    print("\n--- decode ceiling from bandwidth (weights only) ---")
    print(f"{'eff BW GB/s':>12s} {'16K ctx tok/s':>14s} {'128K ctx tok/s':>15s}")
    kv_per_tok_int8 = 10 * 2 * 2 * 256 * 1  # 10 full-attn layers, K+V, 2 kv heads, d=256, 1 byte
    for bw in (165.8, 200.0, 250.0, 300.0, 400.0, 550.0, 732.0):
        r16 = active + 16384 * kv_per_tok_int8
        r128 = active + 131072 * kv_per_tok_int8
        print(f"{bw:12.1f} {bw*1e9/r16:14.1f} {bw*1e9/r128:15.1f}")
    print(f"\nmeasured baseline decode 52.2 tok/s => implied eff BW "
          f"{(active + 16384*kv_per_tok_int8)*52.2/1e9:.1f} GB/s at 16K ctx")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
