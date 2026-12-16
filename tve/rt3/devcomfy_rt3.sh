#!/bin/bash
# devcomfy_rt3.sh - RT3 COPY of devcomfy.sh (W0, md5 fea37771d88d3f8adec55ed177930619) with two additions only:
#   DEVCOMFY_ENV_ADD="K=V K=V"  extra env for the dev instance on top of the live prod env (keys SEEDVR2_* / CMP50_*
#                               only, values without spaces); the start check then compares the dev env with prod + ADD
#                               and also checks every ADD key. rt3_gate.sh passes prod pass C from prod4k.sh (C_ENV), so
#                               the dev ComfyUI runs like the 4K prod pass even when comfyui@N runs without that drop-in.
#   DEVCOMFY_PORT               port override (default 8190), for the CPU mock test only.
# Everything else is unchanged; rt3_gate.sh uses this copy for `start` only (sync and stop go through devcomfy.sh) and
# refuses to run when devcomfy.sh is no longer fea37771 (the copy would be stale).
#
# ---- original header of devcomfy.sh:
# devcomfy.sh - dev ComfyUI instance for GPU windows on lmserver (PERF-PROGRAM-2026-12-08 p.2, package W0). Run as root.
#
# usage: devcomfy.sh sync                 rsync /opt/ai/ComfyUI -> /opt/ai/ComfyUI-dev (prod tree is only read):
#                                         models/ and input/ are symlinks to prod, output/ and temp/ are its own
#                                         (ComfyUI wipes its temp dir at start); refuses while the dev instance runs.
#                                         A re-sync overwrites dev-only edits of tracked files (rsync --delete).
#        devcomfy.sh N start|stop|status  dev instance on card N (0|1): port 8190, --output-directory /data/comfy-out/2,
#                                         so cmp50_video.run_graph(2, ...) / sr4k.py GPU 2 reach it unchanged.
# start is allowed only inside a gpuwin.sh window for card N (env GPUWIN_CARD=N from the window unit and the lock dir
# present), or with DEVCOMFY_ALLOW_NO_WINDOW=1 when ep01-prod4k is inactive and the miner is not running.
# Arguments and environment come from the LIVE comfyui@N process (/proc/PID/cmdline, /proc/PID/environ): only --port,
# --output-directory and CUDA_VISIBLE_DEVICES=N are set; nice 5 as the unit (Nice=5). Started as a child of the caller,
# i.e. inside the window unit's cgroup: stopping that unit also kills the dev instance.
# Verified at start: /system_stats answers, cwd is the dev tree, env equal to prod for the key variables, the process
# has its CUDA context on the same GPU as prod comfyui@N (else it is stopped at once).
# stop: SIGTERM (30 s) then SIGKILL; verified: no process left, port closed, no GPU context.
set -u
SRC=/opt/ai/ComfyUI
DEV=${DEVCOMFY_DIR:-/opt/ai/ComfyUI-dev}
PORT=${DEVCOMFY_PORT:-8190}
OUT=/data/comfy-out/2
GW=${GPUWIN_DIR:-/data/ep01/gpuwin}
FLAGDIR=${GPUWIN_FLAGDIR:-/data/ep01}
PIDF=$GW/devcomfy.pid
START_TO=${DEVCOMFY_START_TIMEOUT:-240}
EXCL=(--exclude=/models --exclude=/input --exclude=/output --exclude=/temp --exclude=/DEV_COPY.txt)

say() { echo "$(date -u +%FT%TZ) [devcomfy] $*"; }
die() {
  say "REFUSE/FAIL: $1"
  exit "${2:-1}"
}
usage() {
  echo "usage: devcomfy.sh sync | devcomfy.sh N(0|1) start|stop|status" >&2
  exit 2
}
[ "$(id -u)" = 0 ] || die "must run as root (prod ComfyUI runs as root)"
[[ "$START_TO" =~ ^[0-9]+$ ]] || usage
[[ "$PORT" =~ ^[0-9]{4,5}$ ]] || die "DEVCOMFY_PORT '$PORT' is not a port"
declare -A ADD=()
ADDKEYS=""
for kv in ${DEVCOMFY_ENV_ADD:-}; do
  [[ "$kv" =~ ^(SEEDVR2|CMP50)_[A-Z0-9_]+=[A-Za-z0-9._:/+-]*$ ]] \
    || die "DEVCOMFY_ENV_ADD: '$kv' refused (only SEEDVR2_*/CMP50_* keys, values without spaces or quotes)"
  [ -n "${ADD[${kv%%=*}]+x}" ] || ADDKEYS="$ADDKEYS ${kv%%=*}"   # a repeated key: the last value wins
  ADD[${kv%%=*}]=${kv#*=}
done

answers() { curl -sf -m 2 "http://127.0.0.1:$PORT/system_stats" > /dev/null 2>&1; }
dev_pids() {  # main.py processes whose cwd is the dev tree; the pid file only if that pid really is a :8190 ComfyUI
  local d p
  for d in /proc/[0-9]*; do
    [ "$(readlink "$d/cwd" 2>/dev/null)" = "$DEV" ] || continue
    tr '\0' ' ' < "$d/cmdline" 2>/dev/null | grep -q 'main.py' && echo "${d#/proc/}"
  done
  if [ -f "$PIDF" ]; then
    read -r p _ < "$PIDF"
    if [ -n "${p:-}" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "--port $PORT"; then echo "$p"; fi
  fi
}
uuid_of_pid() {
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
    | awk -F', *' -v p="$1" '$2 == p {print $1}' | head -n 1
}

do_sync() {
  local running need avail diffs l
  running=$(dev_pids | sort -u | tr '\n' ' ')
  [ -z "$running" ] || die "dev instance running (pids $running): stop it first"
  answers && die "port $PORT answers: something runs there"
  [ -f "$SRC/main.py" ] || die "no $SRC/main.py"
  need=$(rsync -a --dry-run --stats "${EXCL[@]}" "$SRC/" /nonexistent-devcomfy-probe/ 2>/dev/null \
    | awk -F': ' '/^Total file size/ {gsub(/[^0-9]/, "", $2); print $2}')
  [[ "$need" =~ ^[0-9]+$ ]] || die "cannot size the tree"
  mkdir -p "$(dirname "$DEV")"
  avail=$(df -B1 --output=avail "$(dirname "$DEV")" | tail -n 1 | tr -d ' ')
  [ "$avail" -gt $((need + 2 * 1024 * 1024 * 1024)) ] || die "not enough space: need $need B + 2 GiB, available $avail B"
  say "sync $SRC -> $DEV: $need B to copy (models/input/output/temp excluded), $avail B free on $(dirname "$DEV")"
  for l in models input; do
    if [ -e "$DEV/$l" ] && [ ! -L "$DEV/$l" ]; then die "$DEV/$l exists and is not a symlink"; fi
  done
  mkdir -p "$DEV"
  rsync -a --delete "${EXCL[@]}" "$SRC/" "$DEV/" || die "rsync failed"
  ln -sfn "$SRC/models" "$DEV/models"
  ln -sfn "$SRC/input" "$DEV/input"
  mkdir -p "$DEV/output" "$DEV/temp"
  printf 'dev copy of %s, devcomfy.sh sync %s (rsync -a --delete; models, input = symlinks to prod; own output, temp)\n' \
    "$SRC" "$(date -u +%FT%TZ)" > "$DEV/DEV_COPY.txt"
  diffs=$(rsync -a -O --dry-run --delete --itemize-changes "${EXCL[@]}" "$SRC/" "$DEV/")
  if [ -n "$diffs" ]; then
    echo "$diffs" | head -n 20
    die "dev tree differs from prod after sync ($(echo "$diffs" | wc -l) items)"
  fi
  say "verify: rsync dry-run against prod reports 0 differences"
  say "models -> $(readlink "$DEV/models"); input -> $(readlink "$DEV/input"); output, temp: own dirs"
  md5sum "$SRC/main.py" "$DEV/main.py" "$SRC/comfy/ldm/seedvr/vae.py" "$DEV/comfy/ldm/seedvr/vae.py"
  say "dev tree size (symlinks not followed): $(du -sh "$DEV" | cut -f1), $(find "$DEV" -xdev -type f | wc -l) files"
  say "SYNC OK"
}

do_stop() {
  local n=$1 pids p i alive="" left gp
  pids=$(dev_pids | sort -u | tr '\n' ' ')
  if [ -z "${pids// /}" ]; then
    rm -f "$PIDF"
    answers && die "no dev process found but port $PORT answers: foreign process, not touched"
    say "DEVCOMFY DOWN (nothing was running)"
    return 0
  fi
  say "stopping dev ComfyUI pids: $pids"
  # shellcheck disable=SC2086
  kill -TERM $pids 2>/dev/null
  for i in $(seq 1 30); do
    alive=""
    for p in $pids; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break
    sleep 1
  done
  if [ -n "$alive" ]; then
    say "still alive after 30 s:$alive -> SIGKILL"
    # shellcheck disable=SC2086
    kill -KILL $alive 2>/dev/null
    sleep 3
  fi
  gp=""
  for i in $(seq 1 15); do
    gp=""
    for p in $pids; do
      nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -qx "$p" && gp="$gp $p"
    done
    [ -z "$gp" ] && break
    sleep 1
  done
  left=$(dev_pids | sort -u | tr '\n' ' ')
  rm -f "$PIDF"
  if [ -n "${left// /}" ] || answers || [ -n "$gp" ]; then
    die "dev instance not fully down: processes '$left', port $PORT $(answers && echo answers || echo closed), GPU contexts '$gp'"
  fi
  say "DEVCOMFY DOWN card=$n (stopped $pids; no process left, port $PORT closed, no GPU context)"
  return 0
}

do_start() {
  local n=$1 running ppid kv k i a dpid logf t0 cwd key pv dv bad="" ref du_ envshow
  local -a ARGS PENV ENVS
  if [ "${GPUWIN_CARD:-}" = "$n" ] && [ -d "$FLAGDIR/gpuwin.lock.g$n" ]; then
    say "inside gpuwin window ${GPUWIN_WID:-?} for card $n"
  elif [ "${DEVCOMFY_ALLOW_NO_WINDOW:-0}" = 1 ]; then
    systemctl is-active --quiet ep01-prod4k && die "ep01-prod4k is active: dev ComfyUI only inside a gpuwin.sh window" 3
    pgrep -x SRBMiner-MULTI > /dev/null && die "the miner is running on the cards (studio-cards take first)" 3
    say "outside a window: DEVCOMFY_ALLOW_NO_WINDOW=1, ep01-prod4k inactive, no miner"
  else
    die "not inside a gpuwin.sh window for card $n (GPUWIN_CARD='${GPUWIN_CARD:-}', lock $FLAGDIR/gpuwin.lock.g$n $([ -d "$FLAGDIR/gpuwin.lock.g$n" ] && echo present || echo absent))" 3
  fi
  [ -f "$DEV/main.py" ] && [ -L "$DEV/models" ] && [ -L "$DEV/input" ] || die "dev tree $DEV missing or incomplete: run devcomfy.sh sync"
  running=$(dev_pids | sort -u | tr '\n' ' ')
  [ -z "${running// /}" ] || die "dev instance already running: $running"
  answers && die "port $PORT already answers"
  ppid=$(systemctl show -p MainPID --value "comfyui@$n" 2>/dev/null)
  [[ "$ppid" =~ ^[1-9][0-9]*$ ]] || die "comfyui@$n has no MainPID"
  mapfile -d '' ARGS < "/proc/$ppid/cmdline"
  mapfile -d '' PENV < "/proc/$ppid/environ"
  [ "${ARGS[1]:-}" = main.py ] || die "unexpected prod cmdline: ${ARGS[*]}"
  for i in "${!ARGS[@]}"; do
    case "${ARGS[$i]}" in
      --port) ARGS[i + 1]=$PORT ;;
      --output-directory) ARGS[i + 1]=$OUT ;;
    esac
  done
  a=" ${ARGS[*]} "
  [[ "$a" == *" --port $PORT "* ]] && [[ "$a" == *" --output-directory $OUT "* ]] \
    || die "prod cmdline lacks --port / --output-directory: ${ARGS[*]}"
  for kv in "${PENV[@]}"; do
    k=${kv%%=*}
    [ -n "$k" ] && [ -n "${ADD[$k]+x}" ] && continue   # RT3: replaced by DEVCOMFY_ENV_ADD below
    case "$k" in
      CUDA_VISIBLE_DEVICES) ;;
      PYTHONUNBUFFERED | PYTORCH_* | LD_LIBRARY_PATH | SEEDVR2_* | CMP50_* | TVE_* | CUDA_* | LANG | PATH | HF_HOME | TORCH_* | COMFY*)
        ENVS+=("$kv") ;;
    esac
  done
  for k in $ADDKEYS; do ENVS+=("$k=${ADD[$k]}"); done   # RT3: DEVCOMFY_ENV_ADD
  ENVS+=("CUDA_VISIBLE_DEVICES=$n" "HOME=/root" "DEVCOMFY=1")
  mkdir -p "$OUT" "$GW"
  logf="$GW/devcomfy_g${n}_$(date -u +%Y%m%dT%H%M%SZ).log"
  envshow=$(printf '%s ' "${ENVS[@]}" | sed -E 's/([A-Z_]*(TOKEN|SECRET|PASS|KEY)[A-Z_]*)=[^ ]*/\1=***/g')
  say "env: $envshow"
  say "args: ${ARGS[*]}  (cwd $DEV, nice 5)"
  (cd "$DEV" && exec env -i "${ENVS[@]}" nice -n 5 "${ARGS[@]}") >> "$logf" 2>&1 < /dev/null &
  dpid=$!
  echo "$dpid $n $logf" > "$PIDF"
  say "started pid $dpid, log $logf; waiting for /system_stats (<= ${START_TO}s)"
  t0=$(date +%s)
  while :; do
    if ! kill -0 "$dpid" 2>/dev/null; then
      say "dev ComfyUI exited during start; log tail:"
      tail -n 30 "$logf"
      rm -f "$PIDF"
      exit 1
    fi
    answers && break
    if [ $(($(date +%s) - t0)) -ge "$START_TO" ]; then
      say "no answer within ${START_TO}s"
      do_stop "$n"
      exit 1
    fi
    sleep 1
  done
  say "up after $(($(date +%s) - t0))s"
  cwd=$(readlink "/proc/$dpid/cwd")
  if [ "$cwd" != "$DEV" ]; then
    say "pid $dpid cwd is $cwd, not $DEV"
    do_stop "$n"
    exit 1
  fi
  for key in CUDA_VISIBLE_DEVICES SEEDVR2_RESIDENT SEEDVR2_CACHE_QUANT_BYTES CMP50_TVE PYTORCH_CUDA_ALLOC_CONF LD_LIBRARY_PATH $ADDKEYS; do
    pv=$(tr '\0' '\n' < "/proc/$ppid/environ" | sed -n "s/^$key=//p")
    [ -n "${ADD[$key]+x}" ] && pv=${ADD[$key]}   # RT3: expected = prod + DEVCOMFY_ENV_ADD
    dv=$(tr '\0' '\n' < "/proc/$dpid/environ" | sed -n "s/^$key=//p")
    [ "$pv" = "$dv" ] || bad="$bad $key(expected='$pv' dev='$dv')"
  done
  if [ -n "$bad" ]; then
    say "env differs from prod comfyui@$n + DEVCOMFY_ENV_ADD:$bad"
    do_stop "$n"
    exit 1
  fi
  say "env equal to prod comfyui@$n (pid $ppid) + DEVCOMFY_ENV_ADD [${DEVCOMFY_ENV_ADD:-}] for CUDA_VISIBLE_DEVICES SEEDVR2_RESIDENT SEEDVR2_CACHE_QUANT_BYTES CMP50_TVE PYTORCH_CUDA_ALLOC_CONF LD_LIBRARY_PATH$ADDKEYS"
  ref=$(uuid_of_pid "$ppid")
  [ -n "$ref" ] || ref=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$n" 2>/dev/null | tr -d ' ')
  du_=""
  for i in $(seq 1 15); do
    du_=$(uuid_of_pid "$dpid")
    [ -n "$du_" ] && break
    sleep 1
  done
  if [ -n "$du_" ] && [ "$du_" != "$ref" ]; then
    say "dev pid $dpid has its CUDA context on $du_, but card $n is $ref: stopping at once"
    do_stop "$n"
    exit 1
  fi
  say "card: dev pid $dpid context on ${du_:-<none yet>}; card $n (prod comfyui@$n) = $ref"
  say "system_stats: $(curl -s -m 5 "http://127.0.0.1:$PORT/system_stats" | head -c 500)"
  say "DEVCOMFY UP pid=$dpid card=$n port=$PORT out=$OUT log=$logf"
}

do_status() {
  local n=$1 pids
  pids=$(dev_pids | sort -u | tr '\n' ' ')
  say "card $n: dev pids '${pids}', port $PORT $(answers && echo answers || echo closed), pidfile: $(cat "$PIDF" 2>/dev/null || echo none)"
  [ -n "${pids// /}" ] && nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null
  return 0
}

case "${1:-}" in
  sync) do_sync ;;
  0|1)
    case "${2:-}" in
      start) do_start "$1" ;;
      stop) do_stop "$1" ;;
      status) do_status "$1" ;;
      *) usage ;;
    esac ;;
  *) usage ;;
esac
