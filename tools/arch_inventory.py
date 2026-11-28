#!/usr/bin/env python3
"""GGUF tensor inventory -> architecture reverse-engineering.
Reads METADATA ONLY (no tensor data, no GPU).

Emits:
  1. global (non-blk.*) tensors with dims + quant type
  2. per-layer tensor-suffix table (count, dims, types)
  3. layer classification: full-attention vs other, derived from tensor presence
  4. distinct per-layer templates

Usage: python3 arch_inventory.py <model.gguf>
"""
import sys, struct, collections

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}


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

    def s(self):
        return self.raw(self.u64()).decode("utf-8", "replace")

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u32()
            n = self.u64()
            if et == 8:
                return [self.s() for _ in range(n)]
            return [self.val(et) for _ in range(n)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        return struct.unpack(fmt, self.raw(struct.calcsize(fmt)))[0]


def main(path):
    f = open(path, "rb")
    r = R(f)
    if r.u32() != 0x46554747:
        print("not a gguf file")
        return 1
    r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kv = {}
    for _ in range(n_kv):
        k = r.s()
        t = r.u32()
        kv[k] = r.val(t)

    arch = kv.get("general.architecture", "?")
    print("# arch=%s  tensors=%d" % (arch, n_tensors))
    keys = ("block_count", "expert", "head", "rope", "context", "embedding",
            "nextn", "attn", "kv", "shared", "linear", "conv", "ssm", "state",
            "activation", "norm")
    for k in sorted(kv):
        if any(x in k for x in keys):
            v = kv[k]
            if isinstance(v, list) and len(v) > 8:
                v = "<list len=%d>" % len(v)
            print("  %s = %s" % (k, v))

    tensors = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        r.u64()
        tensors.append((name, dims, GGML_TYPES.get(tt, str(tt))))

    def suffix(name):
        p = name.split(".")
        return ".".join(p[2:]) if p[0] == "blk" else name

    agg = collections.defaultdict(lambda: {"n": 0, "dims": None, "types": set()})
    layers = collections.defaultdict(set)
    for name, dims, tt in tensors:
        if name.startswith("blk."):
            layers[int(name.split(".")[1])].add(suffix(name))
        a = agg[suffix(name)]
        a["n"] += 1
        if a["dims"] is None:
            a["dims"] = dims
        a["types"].add(tt)

    print("\n## GLOBAL tensors (non blk.*)")
    for name, dims, tt in tensors:
        if not name.startswith("blk."):
            print("  %-34s dims=%s  %s" % (name, dims, tt))

    print("\n## per-layer suffixes (dims=first seen; n=total count)")
    for sfx in sorted(agg, key=lambda s: (-agg[s]["n"], s)):
        a = agg[sfx]
        print("  %-34s n=%4d dims=%s types=%s"
              % (sfx, a["n"], a["dims"], ",".join(sorted(a["types"]))))

    full_attn, other = [], []
    for ln in sorted(layers):
        s = layers[ln]
        has_q = any(x.startswith("attn_q") for x in s)
        has_kv = ("attn_k.weight" in s) or ("attn_v.weight" in s)
        (full_attn if (has_q and has_kv) else other).append(ln)

    print("\n## layer split: full-attn=%d layers %s" % (len(full_attn), full_attn))
    print("##             other=%d layers %s" % (len(other), other))
    if full_attn:
        print("## full-attn layer tensors: %s" % sorted(layers[full_attn[0]]))
    if other:
        print("## other layer tensors:     %s" % sorted(layers[other[0]]))

    sig = collections.defaultdict(list)
    for ln in sorted(layers):
        sig[tuple(sorted(layers[ln]))].append(ln)
    print("\n## distinct layer templates: %d" % len(sig))
    for tmpl, lns in sig.items():
        print("  %d layers: %s .. %s" % (len(lns), lns[0], lns[-1]))
        for t in tmpl:
            print("      %s" % t)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
