#!/usr/bin/env bash
# =============================================================================
# bench/bench.sh -- 所有基准的唯一入口（Router/Worker 都只调这个）
#
# 为什么 harness 跑在目标机上、而不是本机：
#   1) Watchdog 必须采目标机的 P100。本机 nvidia-smi 只有 RTX 4060。
#   2) 本机 `bash` 是 WSL，经 ssh.exe 逐次调用又慢又不稳（实测同一条命令
#      一次 0.3 s、一次 74 s，中间那次 Watchdog 直接瞎了）。每 2 秒一次采样
#      会把这个不稳定放大成"看门狗随机失效"——这是最危险的失败模式，因为
#      它会**伪装成 HEALTHY**。
#   3) 原始日志天然落在 GPU 旁边（存算分离），只在末尾把结论与记录拉回来。
#
# 注意：本机是 WSL，**必须**用 Windows 的 ssh.exe / scp.exe（WSL 自带的不认
# ~/.ssh/config，也不认 /mnt/c 上 0444 的私钥）。路径要转成 Windows 形式。
#
# 用法：
#   bash bench/bench.sh <gate名> "<在目标机上执行的命令>" [--timeout 900]
# 例：
#   bash bench/bench.sh w0_split_sweep "bash /home/yu/orith-bench/w0/w0_run.sh layer 16384"
#
# 它会：同步 harness.py + gates.yaml → 远端跑 → 拉回 bench/results/ → 转发那一行
# =============================================================================
set -u

GATE=${1:?usage: bench.sh <gate> \"<remote cmd>\" [--timeout N]}
CMD=${2:?usage: bench.sh <gate> \"<remote cmd>\" [--timeout N]}
TOUT=900
if [ "${3:-}" = "--timeout" ]; then TOUT=${4:-900}; fi

SSHBIN=${SSHBIN:-/mnt/c/Windows/System32/OpenSSH/ssh.exe}
SCPBIN=${SCPBIN:-/mnt/c/Windows/System32/OpenSSH/scp.exe}
[ -x "$SSHBIN" ] || SSHBIN=$(command -v ssh)
[ -x "$SCPBIN" ] || SCPBIN=$(command -v scp)

LOCAL_BENCH=$(cd "$(dirname "$0")" && pwd)
WBENCH=$(wslpath -w "$LOCAL_BENCH" 2>/dev/null | tr '\\' '/')
REMOTE=/home/yu/orith-bench

log() { echo "[bench] $*" >&2; }
SOPT="-o BatchMode=yes -o ConnectTimeout=8"

# --- 1. 同步测量框架 ---------------------------------------------------------
# shellcheck disable=SC2086
"$SSHBIN" $SOPT debian-ip "mkdir -p $REMOTE/results/raw" || {
  echo "[bench] ERROR: 目标机不可达"; exit 5; }
# shellcheck disable=SC2086
"$SCPBIN" -q $SOPT "$WBENCH/harness.py" "$WBENCH/gates.yaml" "debian-ip:$REMOTE/" || {
  echo "[bench] ERROR: 同步 harness 失败"; exit 5; }

# --- 2. 在目标机上跑（GPU 采样是本地调用，不经任何 ssh 垫片） -------------------
RC=0
# shellcheck disable=SC2086
"$SSHBIN" $SOPT -o ServerAliveInterval=15 debian-ip \
    "cd $REMOTE && python3 harness.py --timeout $TOUT $GATE '$CMD'" || RC=$?

# --- 3. 把记录与原始日志拉回项目 ---------------------------------------------
# 注意：必须"拉回后合并"，不能直接覆盖 —— 远端只有它自己跑出来的记录，
# 直接 scp 覆盖会把本机已有的历史记录抹掉（踩过一次）。
DAY=$(date +%Y-%m-%d)
mkdir -p "$LOCAL_BENCH/results/raw/$DAY"

merge_jsonl() {
  local name=$1 remote=$REMOTE/results/$1 local_file=$LOCAL_BENCH/results/$1 tmp
  tmp=$LOCAL_BENCH/results/.incoming-$1
  # shellcheck disable=SC2086
  if ! "$SCPBIN" -q $SOPT "debian-ip:$remote" "$WBENCH/results/.incoming-$1" 2>/dev/null; then
    return 0
  fi
  if [ -f "$local_file" ]; then
    cat "$local_file" "$tmp" | grep -v '^[[:space:]]*$' | sort -u > "$local_file.merged"
  else
    grep -v '^[[:space:]]*$' "$tmp" | sort -u > "$local_file.merged"
  fi
  mv "$local_file.merged" "$local_file"
  rm -f "$tmp"
  log "合并 results/$name ($(wc -l < "$local_file") 条)"
}

merge_jsonl "$DAY.jsonl"
merge_jsonl "passed.jsonl"

# shellcheck disable=SC2086
"$SCPBIN" -q $SOPT -r "debian-ip:$REMOTE/results/raw/$DAY/*.log" \
    "$WBENCH/results/raw/$DAY/" 2>/dev/null && log "拉回 raw/$DAY/*.log"

exit $RC
