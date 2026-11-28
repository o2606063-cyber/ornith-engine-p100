#!/usr/bin/env python3
"""bench/harness.py —— 一次测量只产出一个词：PASS / FAIL / INVALID。

用法（orith-engine/ 下，Git Bash；选项必须在测量名之前，后面整段都是命令）：
  python bench/harness.py w1_gemv "./build/bench_gemv --iters 200"
  python bench/harness.py --timeout 3600 w2_parity "./build/parity.sh"
  python bench/harness.py --smi /tmp/fake-smi.sh w3_ppl "cat out.txt"    # 自检用
退出码 0=PASS 1=FAIL 2=INVALID 3=用法/gates 错误；归档在 bench/results/。
"""
import argparse, json, operator, os, re, shutil, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
RESULTS = BENCH / "results"
SMI_FIELDS = "index,name,temperature.gpu,clocks.sm,power.limit,power.draw"
CLOCK_DROP_MAX = 0.15          # SM 时钟相对起始值跌超过 15% → 疑似热降频
TEMP_MAX_C = 80.0              # 任一采样点温度 > 80°C → 疑似热降频
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt,
       "<": operator.lt, "==": operator.eq, "!=": operator.ne}

# ------------------------------------------------------------ gates.yaml 极简解析
# 只认三种结构（见 gates.yaml 头注释）：key: 标量 / key:+缩进映射 / - 标量列表项
# 值一律按字符串取（正则里的反斜杠不做任何转义处理），支持整行 # 注释。
def _scalar(v):
    v = v.strip()
    return v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"" else v


def load_yaml(path):
    root = {}
    stack = [(-1, root)]       # (缩进, 容器)；容器是 dict 或 list
    pending = {}               # id(空 dict) -> (父, key)：用于发现"其实下面是列表"
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        node = stack[-1][1]
        if text.startswith("- "):
            if isinstance(node, dict):
                if id(node) not in pending:
                    raise ValueError(f"gates 语法错误（列表项没有归属的 key）: {raw!r}")
                parent, key = pending.pop(id(node))
                node = parent[key] = []
                stack[-1] = (stack[-1][0], node)
            node.append(_scalar(text[2:]))
        else:
            key, sep, val = text.partition(":")
            if not sep:
                raise ValueError(f"gates 语法错误（缺冒号）: {raw!r}")
            if val.strip():
                node[key.strip()] = _scalar(val)
            else:
                child = node[key.strip()] = {}
                pending[id(child)] = (node, key.strip())
                stack.append((indent, child))
    return root


def parse_check(text, name):
    m = re.fullmatch(r"rel_diff\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*(>=|<=|==|!=|>|<)\s*(\S+)", text)
    if m:
        return {"raw": text, "kind": "rel_diff", "a": m[1], "b": m[2], "op": m[3], "rhs": m[4]}
    m = re.fullmatch(r"(\w+)\s*(>=|<=|==|!=|>|<)\s*(\S+)", text)
    if m:
        return {"raw": text, "kind": "scalar", "a": m[1], "op": m[2], "rhs": m[3]}
    raise ValueError(f"{name}: 看不懂的检查式 {text!r}")


def compile_gates(data):
    gates = {}
    for name, spec in data.items():
        if not isinstance(spec, dict):
            continue
        metrics = []
        for key, m in (spec.get("metrics") or {}).items():
            try:
                metrics.append((key, re.compile(m["pattern"], re.MULTILINE), str(m.get("unit") or "")))
            except (KeyError, re.error) as e:
                raise ValueError(f"{name}.metrics.{key}: 正则无效 -> {e}")
        checks = [parse_check(str(raw), name) for raw in spec.get("checks") or []]
        if not metrics or not checks:
            raise ValueError(f"{name}: metrics 与 checks 都不能为空")
        for chk in checks:
            chk["unit"] = next((u for k, _, u in metrics if k == chk["a"]), "")
        gates[name] = {"metrics": metrics, "checks": checks}
    return gates


def _as_number(s):
    try: return float(s)
    except (TypeError, ValueError): return None


def eval_check(chk, metrics):
    """返回 (ok, 抽到的值, note)。ok 为 None 表示该指标没抽到。"""
    if chk["kind"] == "rel_diff":
        a, b = metrics.get(chk["a"]), metrics.get(chk["b"])
        if a is None or b is None:
            return None, None, f"metric_not_found:{chk['a'] if a is None else chk['b']}"
        if b == 0:
            return False, None, "div_zero"
        val = abs(a - b) / abs(b)
        return OPS[chk["op"]](val, float(chk["rhs"])), val, ""
    val = metrics.get(chk["a"])
    if val is None:
        return None, None, f"metric_not_found:{chk['a']}"
    rhs = _as_number(chk["rhs"])
    if rhs is None:                            # 右边是另一个指标名
        rhs = metrics.get(chk["rhs"])
        if rhs is None:
            return None, None, f"metric_not_found:{chk['rhs']}"
    return OPS[chk["op"]](val, rhs), val, ""

# ------------------------------------------------------------ GPU 监控（失败即降级）
def _num(text):
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group()) if m else None


def gpu_snapshot(smi):
    if not smi:
        return None
    argv = [smi]
    if smi.lower().endswith((".sh", ".bash")):     # 允许用脚本冒充 nvidia-smi（自检）
        argv = [shutil.which("bash") or "bash", smi]
    try:
        out = subprocess.run(argv + [f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    gpus = []
    for line in out.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 6:
            gpus.append({"index": _num(p[0]), "name": p[1], "temp_c": _num(p[2]),
                         "sm_mhz": _num(p[3]), "power_limit_w": _num(p[4]),
                         "power_draw_w": _num(p[5])})
    return gpus or None


def _sample(smi, interval, out, stop, t0):
    while not stop.wait(interval):
        snap = gpu_snapshot(smi)
        if snap:
            out.append({"t": round(time.monotonic() - t0, 1), "gpus": snap})


def _kill_tree(proc):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=20)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_cmd(cmd, timeout, log_path):
    """跑命令，stdout+stderr 直接落盘（用管道会被超时后的孤儿进程卡住）。"""
    bash = shutil.which("bash")        # Git Bash 下命令带管道/引号，交给 bash 解释
    argv = [bash, "-c", cmd] if bash else cmd
    timed_out = False
    with open(log_path, "wb") as fh:
        proc = subprocess.Popen(argv, shell=not bash, stdout=fh, stderr=subprocess.STDOUT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return log_path.read_text(encoding="utf-8", errors="replace"), proc.returncode, timed_out


def _rng(xs):
    return {"first": xs[0] if xs else None, "last": xs[-1] if xs else None,
            "min": min(xs) if xs else None, "max": max(xs) if xs else None}


def thermal_state(before, samples, after):
    """返回 (是否疑似降频, 证据串, 每卡 min/max/首末汇总)。"""
    series = {}
    for snap in [before] + [s["gpus"] for s in samples] + [after]:
        for gpu in snap or []:
            idx = str(int(gpu["index"])) if gpu.get("index") is not None else "?"
            slot = series.setdefault(idx, {"name": gpu.get("name"), "sm": [], "temp": []})
            if gpu.get("sm_mhz"):
                slot["sm"].append(gpu["sm_mhz"])
            if gpu.get("temp_c") is not None:
                slot["temp"].append(gpu["temp_c"])
    hot = dropped = None
    for s in series.values():
        if s["temp"] and max(s["temp"]) > TEMP_MAX_C:
            hot = (s["temp"][0], max(s["temp"]))
        if s["sm"] and s["sm"][0] > 0:
            drop = (s["sm"][0] - min(s["sm"])) / s["sm"][0]
            if drop > CLOCK_DROP_MAX and (dropped is None or drop > dropped[2]):
                dropped = (s["sm"][0], min(s["sm"]), drop)
    summary = {i: {"name": s["name"], "sm_mhz": _rng(s["sm"]), "temp_c": _rng(s["temp"])}
               for i, s in series.items()}
    if dropped:
        start, low, drop = dropped
        return True, f"sm_clock {int(start)}->{int(low)} MHz ({-drop * 100:+.1f}%)", summary
    if hot:
        return True, f"temp {int(hot[0])}->{int(hot[1])}C (> {int(TEMP_MAX_C)}C)", summary
    return False, "", summary


def _fmt(v):
    if v is None:
        return "None"
    if abs(v) >= 1:
        return str(int(v)) if v == int(v) else f"{v:.1f}"
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _headline(chk, val, metrics):
    unit = f" {chk['unit']}" if chk.get("unit") else ""
    if val is None:
        return f"{chk['a']}=N/A"
    if chk["kind"] == "rel_diff":
        return f"rel_diff={_fmt(val)} (threshold {chk['op']}{chk['rhs']})"
    if _as_number(chk["rhs"]) is None:
        return (f"{chk['a']}={_fmt(val)} {chk['rhs']}={_fmt(metrics.get(chk['rhs']))}"
                f"{unit} (check {chk['raw']})")
    return f"{chk['a']}={_fmt(val)}{unit} (threshold {chk['op']}{chk['rhs']}{unit})"

# ------------------------------------------------------------ 主流程
def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness.py", epilog="选项写在测量名之前。",
        description="跑一次测量，只打印一行 PASS/FAIL/INVALID，并归档到 bench/results/。")
    ap.add_argument("name", help="测量名，须存在于 gates 文件（如 w1_gemv）")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="待执行的 shell 命令（整条用引号包住）")
    ap.add_argument("--gates", default=str(BENCH / "gates.yaml"), help="判据文件路径")
    ap.add_argument("--timeout", type=float, default=1800, help="命令超时秒数（默认 1800）")
    ap.add_argument("--interval", type=float, default=2.0, help="GPU 采样间隔秒（默认 2）")
    ap.add_argument("--smi", default=None, help="nvidia-smi 路径（默认自动查找）")
    ap.add_argument("--no-gpu", action="store_true", help="强制关闭 GPU 监控")
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.error("缺少待执行命令")
    cmd = " ".join(args.cmd[1:] if args.cmd[0] == "--" else args.cmd)

    try:
        gates = compile_gates(load_yaml(Path(args.gates)))
    except (OSError, ValueError) as e:
        print(f"harness: 读 gates 失败 -> {e}", file=sys.stderr)
        return 3
    if args.name not in gates:
        print(f"harness: gates 里没有 '{args.name}'；已知: {', '.join(gates)}", file=sys.stderr)
        return 3
    spec = gates[args.name]

    smi = None if args.no_gpu else (args.smi or shutil.which("nvidia-smi"))
    before = gpu_snapshot(smi)
    monitored = before is not None

    ts = datetime.now()
    raw_dir = RESULTS / "raw" / ts.strftime("%Y-%m-%d")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{ts.strftime('%H%M%S')}-{ts.microsecond // 1000:03d}-{args.name}.log"

    samples, stop, watcher, started = [], threading.Event(), None, time.monotonic()
    if monitored:
        watcher = threading.Thread(target=_sample, args=(smi, args.interval, samples, stop, started),
                                   daemon=True)
        watcher.start()
    output, code, timed_out = run_cmd(cmd, args.timeout, raw_path)
    dur = time.monotonic() - started
    stop.set()
    if watcher:
        watcher.join(timeout=15)
    after = gpu_snapshot(smi) if monitored else None

    metrics = {}
    for key, rx, _unit in spec["metrics"]:
        hit = rx.search(output)
        if hit:
            metrics[key] = float(hit.group(1))

    evaluated = [(chk, *eval_check(chk, metrics)) for chk in spec["checks"]]
    notes = [] if monitored else ["no_gpu_monitor"]
    throttled, evidence, gpu_summary = thermal_state(before, samples, after)

    # 判定优先级：超时 / 热降频 / 前置自检失败 → INVALID（数据不可信，不进通过清单）；
    # 其余才按 gates 比数 → PASS / FAIL（抽不到数也记 FAIL，因为口径已不可信）。
    #
    # 为什么要把 PREFLIGHT_FAIL 单列：SUPERAGENT-OPS §5 明确"环境性（降频/超时/
    # strata 未停）"属于 INVALID，**不消耗工单的重跑配额**。若让"strata 没停"落进
    # FAIL，一次环境失误就会被当成方案失败，按 §1 的规则直接烧掉唯一一次重跑机会。
    # 只有被测量的脚本主动打印这个哨兵才生效，所以不会影响"编译报错→FAIL"的语义。
    preflight = re.search(r"^PREFLIGHT_FAIL:.*$", output or "", re.MULTILINE)
    if timed_out:
        verdict, headline = "INVALID", f"timeout after {int(args.timeout)}s"
        notes.insert(0, "timeout")
    elif throttled:
        verdict, headline = "INVALID", evidence
        notes.insert(0, "suspect thermal throttling")
    elif preflight:
        verdict, headline = "INVALID", preflight.group(0).strip()
        notes.insert(0, "preflight_failed")
    else:
        failed = []
        for chk, ok, val, note in evaluated:
            if ok is None:
                failed.append(f"{chk['raw']} -> {note}")
            elif not ok:
                failed.append(f"{chk['raw']} -> got {_fmt(val)}")
        verdict = "FAIL" if failed else "PASS"
        headline = _headline(evaluated[0][0], evaluated[0][2], metrics)
        if failed:
            notes.append("; ".join(failed))

    temps = [g.get("temp_c") for g in before or [] if g.get("temp_c") is not None]
    t0 = temps[0] if temps else None          # nvidia-smi 按 index 升序输出，首行即 GPU0
    note_text = " ; ".join(n for n in notes if n)

    line = [f"[{verdict}] {args.name}", headline]
    if verdict != "INVALID":                       # INVALID 打印降频证据，不打印 dur
        line.append(f"dur={dur:.1f}s")
    line.append(f"t0={_fmt(t0)}C" if t0 is not None else "t0=NA")
    line.append(f'note="{note_text}"')
    print("  ".join(line))

    record = {
        "ts": ts.isoformat(timespec="seconds"), "name": args.name, "verdict": verdict,
        "exit_code": code, "duration_s": round(dur, 1), "timeout": timed_out,
        "metrics": metrics, "thresholds": [c["raw"] for c in spec["checks"]],
        "checks": [{"check": c["raw"], "value": v, "ok": ok} for c, ok, v, _n in evaluated],
        "gpu_monitor": {"enabled": monitored, "smi": smi},
        "gpu_snapshot_before": before, "gpu_snapshot_after": after,
        "samples": {"count": len(samples), "interval_s": args.interval, "per_gpu": gpu_summary},
        "thermal": {"suspect": throttled, "evidence": evidence},
        "note": note_text, "cmd": cmd, "cwd": str(Path.cwd()),
        "raw_log": str(raw_path.relative_to(BENCH)),
    }
    with open(RESULTS / f"{ts.strftime('%Y-%m-%d')}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if verdict == "PASS":                          # 只有 PASS 才进"通过清单"
        passed = {k: record[k] for k in ("ts", "name", "verdict", "metrics", "note")}
        with open(RESULTS / "passed.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(passed, ensure_ascii=False) + "\n")
    return {"PASS": 0, "FAIL": 1, "INVALID": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
