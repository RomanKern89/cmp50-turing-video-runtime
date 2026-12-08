#!/bin/bash
# gpuwin.sh - GPU window on lmserver card N while the EP01 4K run (ep01-prod4k) works
# (PERF-PROGRAM-2026-12-08 p.2, package W0). Run as root. Never repeat these steps by hand.
#
# usage: gpuwin.sh N MAXMIN PKG -- command [args...]        foreground controller
#        gpuwin.sh --bg N MAXMIN PKG -- command [args...]   controller detached as unit gpuwin-ctl-gN-<TS> (use from lm.py:
#                                                           its 900 s timeout must not cut a window, ERR-143815)
#        gpuwin.sh --check N                                 read-only preflight: card mapping, flags, budget
#   N = 0|1, MAXMIN = 1..30 (command run limit, minutes), PKG = package id ([A-Za-z0-9_.-]).
#   For a compound command pass a script file (or bash -c '...').
#
# Order:
#   1 lock:   mkdir FLAGDIR/gpuwin.lock.gN (busy -> refuse at once, exit 2; owner written to lock/owner)
#   2 budget: GW/budget.tsv; used + MAXMIN > BUDGET (60 card-min) -> refuse before the pause (exit 3); else reserve
#   3 pause:  touch FLAGDIR/prod4k.pause.gN, wait for a FRESH prod4k.idle.gN (mtime >= pause time) <= IDLE_TIMEOUT
#             (480 s); none -> remove pause, release lock, refuse (exit 5). The window clock starts at idle.
#   4 free:   POST URL/free {"unload_models":true,"free_memory":true} (exit 6 if not HTTP 200); within FREE_TIMEOUT
#             (60 s) card N must show < MEM_LIMIT (1024) MiB used and no compute process except prod comfyui@N (exit 7)
#   5 run:    systemd-run --wait --unit=PREFIX-gN-<TS> -p RuntimeMaxSec=MAXMIN*60 -E CUDA_VISIBLE_DEVICES=N ...,
#             stdout+stderr appended to GW/<PKG>_<TS>.log (same file as this controller's own lines)
#   6 close:  ONE handler for success / timeout / error / signal: stop the unit, wait until card N has no compute process
#             but prod comfyui@N, ONLY THEN rm the pause, write the budget row, rmdir the lock. If a foreign process
#             stays on the card, pause and lock are KEPT (prod must not start next to it): exit 9, ACTION REQUIRED.
#
# Env overrides (negative controls on a mock flag dir and a mock HTTP worker, never on live flags):
#   GPUWIN_FLAGDIR (/data/ep01)  GPUWIN_DIR (/data/ep01/gpuwin)  GPUWIN_URL (http://127.0.0.1:818N)
#   GPUWIN_IDLE_TIMEOUT (480)  GPUWIN_FREE_TIMEOUT (60)  GPUWIN_MEM_LIMIT_MIB (1024)  GPUWIN_BUDGET_MIN (60)
#   GPUWIN_CVD (N; an EMPTY value is kept: CUDA_VISIBLE_DEVICES= for controls)  GPUWIN_UNIT_PREFIX (gpuwin)
#   GPUWIN_PROD_UNIT (ep01-prod4k)  GPUWIN_MOCK_GPU=1 (skip nvidia-smi checks; refused when FLAGDIR is the live dir)
#   GPUWIN_LIVE_FLAGDIR (/data/ep01, the dir that mock mode must not touch)  GPUWIN_TS (set by --bg)
# Exit: 0 ok | 2 lock busy | 3 budget | 4 state (not root, pause already set, prod unit inactive) | 5 no idle |
#       6 /free failed | 7 card not free / mapping | 8 command failed or timed out | 9 close blocked | 10 usage | 11 signal
set -u
SELF=$(readlink -f "$0")
BG=0
CHECK=0
case "${1:-}" in
  --bg) BG=1; shift ;;
  --check) CHECK=1; shift ;;
esac
usage() {
  echo "usage: gpuwin.sh [--bg] N(0|1) MAXMIN(1-30) PKG -- command [args...]   |   gpuwin.sh --check N" >&2
  exit 10
}
isint() { [[ "${1:-}" =~ ^[0-9]+$ ]]; }

N=${1:-}
case "$N" in 0|1) ;; *) usage ;; esac
if [ "$CHECK" = 1 ]; then
  MAXMIN=0
  PKG=check
else
  [ $# -ge 5 ] || usage
  MAXMIN=$2
  PKG=$3
  [ "$4" = "--" ] || usage
  shift 4
  isint "$MAXMIN" && [ "$MAXMIN" -ge 1 ] && [ "$MAXMIN" -le 30 ] || usage
  [[ "$PKG" =~ ^[A-Za-z0-9_.-]{1,32}$ ]] || usage
fi
[ "$(id -u)" = 0 ] || { echo "gpuwin: must run as root (systemd-run, prod flag files)" >&2; exit 4; }

FLAGDIR=${GPUWIN_FLAGDIR:-/data/ep01}
LIVE=${GPUWIN_LIVE_FLAGDIR:-/data/ep01}
GW=${GPUWIN_DIR:-/data/ep01/gpuwin}
URL=${GPUWIN_URL:-http://127.0.0.1:$((8188 + N))}
IDLE_TO=${GPUWIN_IDLE_TIMEOUT:-480}
FREE_TO=${GPUWIN_FREE_TIMEOUT:-60}
MEMLIM=${GPUWIN_MEM_LIMIT_MIB:-1024}
BUDGET=${GPUWIN_BUDGET_MIN:-60}
CVD=${GPUWIN_CVD-$N}
PREFIX=${GPUWIN_UNIT_PREFIX:-gpuwin}
PROD_UNIT=${GPUWIN_PROD_UNIT:-ep01-prod4k}
MOCK=${GPUWIN_MOCK_GPU:-0}
TS=${GPUWIN_TS:-$(date -u +%Y%m%dT%H%M%SZ)}
for v in "$IDLE_TO" "$FREE_TO" "$MEMLIM" "$BUDGET"; do isint "$v" || usage; done
[[ "$PREFIX" =~ ^[a-z][a-z0-9-]{0,30}$ ]] || usage
[[ "$TS" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || usage
[[ "$CVD" =~ ^[0-9]?$ ]] || usage
case "$MOCK" in 0|1) ;; *) usage ;; esac
FD_REAL=$(readlink -f "$FLAGDIR")
LIVE_REAL=$(readlink -f "$LIVE")
if [ "$MOCK" = 1 ]; then
  if [ -z "$FD_REAL" ] || [ "$FD_REAL" = "$LIVE_REAL" ]; then
    echo "gpuwin: GPUWIN_MOCK_GPU=1 on the live flag dir ($LIVE) is refused" >&2
    exit 10
  fi
elif [ "$FD_REAL" != "$LIVE_REAL" ]; then
  echo "gpuwin: flag dir $FLAGDIR is not the live one ($LIVE): controls must set GPUWIN_MOCK_GPU=1" >&2
  exit 10
fi

if [ "$BG" = 1 ]; then
  mkdir -p "$GW" || exit 4
  ENVS=()
  while IFS= read -r v; do
    [ "$v" = GPUWIN_TS ] && continue
    ENVS+=(-E "$v=${!v}")
  done < <(compgen -e | grep '^GPUWIN_')
  CTL="$PREFIX-ctl-g$N-$TS"
  OUTF="$GW/ctl_${PKG}_$TS.out"
  if ! systemd-run --quiet --collect --unit="$CTL" -p TimeoutStopSec=240 -p StandardOutput=append:"$OUTF" \
      -p StandardError=append:"$OUTF" "${ENVS[@]}" -E GPUWIN_TS="$TS" "$SELF" "$N" "$MAXMIN" "$PKG" -- "$@"; then
    echo "gpuwin: could not start $CTL" >&2
    exit 4
  fi
  echo "GPUWIN BG started unit=$CTL log=$GW/${PKG}_$TS.log out=$OUTF"
  exit 0
fi

WID="${PKG}_g${N}_$TS"
LOG="$GW/${PKG}_$TS.log"
BF="$GW/budget.tsv"
LOCK="$FLAGDIR/gpuwin.lock.g$N"
PAUSE="$FLAGDIR/prod4k.pause.g$N"
IDLE="$FLAGDIR/prod4k.idle.g$N"
T_START=$(date +%s)
UUID=""
PROD_PID=""
RES=""

log() {
  local l
  l="$(date -u +%FT%TZ) [gpuwin $WID] $*"
  [ "$CHECK" = 1 ] || echo "$l" >> "$LOG"
  echo "$l"
}
nap() { sleep "$1" & wait $!; }
iso() { date -u -d "@$1" +%FT%TZ; }

budget_used() {  # last row per window id: open rows count their reservation, closed rows their real card-minutes
  [ -s "$BF" ] || { echo 0; return; }
  awk -F'\t' 'NR > 1 && NF >= 7 {m[$1] = $6} END {s = 0; for (w in m) s += m[w]; printf "%.2f", s}' "$BF"
}
budget_row() {  # idle_iso end_iso minutes status
  exec 9>>"$GW/budget.lock"
  flock -w 30 9
  printf '%s\t%s\tg%s\t%s\t%s\t%s\t%s\n' "$WID" "$PKG" "$N" "$1" "$2" "$3" "$4" >> "$BF"
  flock -u 9
  exec 9>&-
}

gpu_resolve() {  # sets UUID, PROD_PID, RES; card = nvidia-smi index N, cross-checked with prod comfyui@N context
  local where
  PROD_PID=$(systemctl show -p MainPID --value "comfyui@$N" 2>/dev/null)
  if ! isint "$PROD_PID" || [ "$PROD_PID" -eq 0 ]; then RES="comfyui@$N has no MainPID"; return 1; fi
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$N" 2>/dev/null | tr -d ' ')
  [[ "$UUID" =~ ^GPU- ]] || { RES="no GPU UUID for nvidia-smi index $N"; return 1; }
  where=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
    | awk -F', *' -v p="$PROD_PID" '$2 == p {print $1}' | head -n 1)
  if [ -n "$where" ] && [ "$where" != "$UUID" ]; then
    RES="comfyui@$N (pid $PROD_PID) has its context on $where, not on nvidia-smi index $N ($UUID)"
    return 1
  fi
  if [ -n "$where" ]; then
    RES="card g$N = $UUID; prod comfyui@$N pid $PROD_PID has its CUDA context on it"
  else
    RES="card g$N = $UUID; prod comfyui@$N pid $PROD_PID has no CUDA context (mapping by nvidia-smi index only)"
  fi
  return 0
}
mem_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$UUID" 2>/dev/null | tr -d ' '; }
foreign_apps() {  # compute processes on card N other than prod comfyui@N; non-empty on nvidia-smi failure (fail-safe)
  local out
  if ! out=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i "$UUID" 2>&1); then
    echo "ERR nvidia-smi: $(echo "$out" | head -n 1)"
    return
  fi
  echo "$out" | awk -F', *' -v p="$PROD_PID" 'NF >= 2 && $1 != p {printf "pid %s %s MiB; ", $1, $2}'
}

if [ "$CHECK" = 1 ]; then
  echo "gpuwin --check g$N: flagdir $FLAGDIR (mock=$MOCK) url $URL"
  if [ "$MOCK" != 1 ]; then
    if gpu_resolve; then echo "$RES"; else echo "MAPPING PROBLEM: $RES"; exit 7; fi
    echo "card used $(mem_used) MiB; processes other than prod: $(foreign_apps)"
  fi
  echo "prod unit $PROD_UNIT: $(systemctl is-active "$PROD_UNIT")"
  if [ -d "$LOCK" ]; then echo "lock: HELD ($(cat "$LOCK/owner" 2>/dev/null))"; else echo "lock: free"; fi
  if [ -e "$PAUSE" ]; then echo "pause: SET"; else echo "pause: no"; fi
  if [ -e "$IDLE" ]; then echo "idle: present, mtime $(stat -c %y "$IDLE")"; else echo "idle: no"; fi
  echo "budget: used $(budget_used) of $BUDGET card-min ($BF)"
  echo "prod log g$N: $(grep " g$N " "$FLAGDIR/prod4k.log" 2>/dev/null | tail -n 2 | tr '\n' '|')"
  exit 0
fi

mkdir -p "$GW" || { echo "gpuwin: cannot create $GW" >&2; exit 4; }
FINAL_RC=0
REASON=""
CLOSED=0
OWN_LOCK=0
OWN_PAUSE=0
RESERVED=0
UNIT=""
UNIT_STARTED=0
SRP=""
T_IDLE=""
T_END=""
MIN="0.00"

close_window() {
  [ "$CLOSED" = 1 ] && return 0
  CLOSED=1
  trap '' TERM INT HUP
  if [ -z "$REASON" ]; then REASON="unexpected_exit"; FINAL_RC=1; fi
  local blocked="" st left="" i idle_iso="-" end_iso="-" xid
  if [ "$UNIT_STARTED" = 1 ]; then
    st=$(systemctl show -p ActiveState --value "$UNIT" 2>/dev/null)
    case "$st" in
      active|activating|deactivating|reloading)
        log "stopping unit $UNIT (state $st)"
        systemctl stop "$UNIT" >> "$LOG" 2>&1 ;;
    esac
    [ -n "$SRP" ] && kill "$SRP" 2>/dev/null
    st=$(systemctl show -p ActiveState --value "$UNIT" 2>/dev/null)
    log "unit $UNIT state at close: ${st:-unloaded}"
    case "$st" in active|activating|deactivating|reloading) blocked="unit $UNIT is still $st" ;; esac
    systemctl reset-failed "$UNIT" >/dev/null 2>&1
  fi
  if [ -z "$blocked" ] && [ "$OWN_PAUSE" = 1 ] && [ "$MOCK" != 1 ] && [ -n "$UUID" ]; then
    PROD_PID=$(systemctl show -p MainPID --value "comfyui@$N" 2>/dev/null)
    for i in $(seq 1 30); do
      left=$(foreign_apps)
      [ -z "$left" ] && break
      sleep 2
    done
    [ -n "$left" ] && blocked="compute process(es) still on card g$N: $left"
    log "card g$N at close: used $(mem_used) MiB; processes other than prod comfyui@$N (pid $PROD_PID): ${left:-none}"
  fi
  if [ -n "$blocked" ]; then
    FINAL_RC=9
    REASON="close_blocked($REASON)"
    log "CLOSE BLOCKED: $blocked -> pause $PAUSE and lock $LOCK are KEPT so the prod shot does not start next to it. ACTION REQUIRED (budget reservation stays open)."
    log "GPUWIN CLOSE wid=$WID reason=$REASON rc=$FINAL_RC"
    return 0
  fi
  if [ "$OWN_PAUSE" = 1 ]; then
    rm -f "$PAUSE"
    T_END=$(date +%s)
    OWN_PAUSE=0
    log "pause removed $PAUSE"
  fi
  if [ -n "$T_IDLE" ]; then
    [ -n "$T_END" ] || T_END=$(date +%s)
    MIN=$(awk -v a="$T_IDLE" -v b="$T_END" 'BEGIN {printf "%.2f", (b - a) / 60}')
    idle_iso=$(iso "$T_IDLE")
    end_iso=$(iso "$T_END")
  fi
  if [ "$RESERVED" = 1 ]; then
    budget_row "$idle_iso" "$end_iso" "$MIN" "$REASON"
    RESERVED=0
    log "budget: this window $MIN card-min ($REASON); used now $(budget_used) of $BUDGET"
  fi
  if [ "$MOCK" != 1 ]; then
    xid=$(journalctl -k --since "@$T_START" --no-pager 2>/dev/null | grep -i 'xid')
    log "kernel Xid lines since $(iso "$T_START"): $(printf '%s' "$xid" | grep -c .)"
    [ -n "$xid" ] && echo "$xid" >> "$LOG"
  fi
  if [ "$OWN_LOCK" = 1 ]; then
    rm -f "$LOCK/owner"
    if rmdir "$LOCK"; then log "lock released $LOCK"; else log "WARNING: could not rmdir $LOCK"; fi
    OWN_LOCK=0
  fi
  log "GPUWIN CLOSE wid=$WID reason=$REASON rc=$FINAL_RC card_min=$MIN"
}
finish() {
  FINAL_RC=$1
  REASON=$2
  close_window
  exit "$FINAL_RC"
}
on_signal() {
  log "signal $1 received"
  finish 11 "signal_$1"
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
trap 'on_signal HUP' HUP
trap 'close_window' EXIT

log "START pkg=$PKG card=g$N maxmin=$MAXMIN flagdir=$FLAGDIR url=$URL mock=$MOCK cvd='$CVD' cmd: $*"

# 0. preflight, no side effects
if [ "$MOCK" != 1 ]; then
  gpu_resolve || { log "REFUSE preflight: $RES"; finish 7 "preflight"; }
  log "$RES"
  if ! systemctl is-active --quiet "$PROD_UNIT"; then
    log "REFUSE $PROD_UNIT is not active: no worker will go idle (after the run use the post-run regime)"
    finish 4 "prod_inactive"
  fi
fi

# 1. lock
if mkdir "$LOCK" 2>/dev/null; then
  OWN_LOCK=1
  printf 'wid=%s pid=%s start=%s cmd=%s\n' "$WID" "$$" "$(date -u +%FT%TZ)" "$*" > "$LOCK/owner"
  log "lock taken $LOCK"
else
  own=$(cat "$LOCK/owner" 2>/dev/null)
  opid=$(sed -n 's/.* pid=\([0-9]*\) .*/\1/p' "$LOCK/owner" 2>/dev/null)
  alive="owner pid unknown"
  if [ -n "$opid" ]; then
    if kill -0 "$opid" 2>/dev/null; then alive="owner alive"; else alive="owner DEAD: stale lock, remove by hand after checking"; fi
  fi
  log "REFUSE lock busy: $LOCK ($own; $alive)"
  finish 2 "lock_busy"
fi

# 2. budget (checked and reserved under flock, before the pause)
exec 9>>"$GW/budget.lock"
if ! flock -w 30 9; then
  log "REFUSE budget lock timeout"
  finish 3 "budget_lock"
fi
[ -s "$BF" ] || printf 'wid\tpkg\tcard\tidle_start\tend\tminutes\tstatus\n' > "$BF"
USED=$(budget_used)
if awk -v u="$USED" -v m="$MAXMIN" -v b="$BUDGET" 'BEGIN {exit !(u + m > b)}'; then
  flock -u 9
  exec 9>&-
  log "REFUSE budget: used $USED + requested $MAXMIN > $BUDGET card-min"
  finish 3 "budget"
fi
printf '%s\t%s\tg%s\t-\t-\t%s\topen\n' "$WID" "$PKG" "$N" "$MAXMIN" >> "$BF"
RESERVED=1
flock -u 9
exec 9>&-
log "budget: used $USED + reserved $MAXMIN of $BUDGET card-min"

# 3. pause, wait for a fresh idle flag
if [ -e "$PAUSE" ]; then
  log "REFUSE $PAUSE already exists (set by someone else, not ours)"
  finish 4 "pause_exists"
fi
T_PAUSE=$(date +%s)
if ! touch "$PAUSE"; then
  log "REFUSE cannot create $PAUSE"
  finish 4 "pause_failed"
fi
OWN_PAUSE=1
log "pause set $PAUSE; waiting up to ${IDLE_TO}s for a fresh $IDLE"
while :; do
  if [ -e "$IDLE" ]; then
    m=$(stat -c %Y "$IDLE" 2>/dev/null || echo 0)
    [ "$m" -ge "$T_PAUSE" ] && break
  fi
  if [ "$(date +%s)" -ge $((T_PAUSE + IDLE_TO)) ]; then
    log "REFUSE $IDLE did not appear within ${IDLE_TO}s"
    finish 5 "noidle"
  fi
  nap 2
done
T_IDLE=$(date +%s)
log "IDLE after $((T_IDLE - T_PAUSE))s, window clock starts $(iso "$T_IDLE"); prod log: $(grep " g$N paused before" "$FLAGDIR/prod4k.log" 2>/dev/null | tail -n 1)"

# 4. free the prod worker's VRAM and check the card
code=$(curl -s -m 30 -o /dev/null -w '%{http_code}' -X POST "$URL/free" -H 'Content-Type: application/json' \
  -d '{"unload_models":true,"free_memory":true}')
log "POST $URL/free -> HTTP $code"
[ "$code" = 200 ] || finish 6 "free_failed"
if [ "$MOCK" = 1 ]; then
  log "MOCK: card memory and process checks skipped"
else
  PROD_PID=$(systemctl show -p MainPID --value "comfyui@$N" 2>/dev/null)
  T_F=$(date +%s)
  while :; do
    used=$(mem_used)
    left=$(foreign_apps)
    if [ -z "$left" ] && isint "$used" && [ "$used" -lt "$MEMLIM" ]; then break; fi
    if [ "$(date +%s)" -ge $((T_F + FREE_TO)) ]; then
      log "REFUSE card g$N not free after ${FREE_TO}s: used ${used:-?} MiB (limit $MEMLIM); other processes: ${left:-none}"
      finish 7 "notfree"
    fi
    nap 2
  done
  log "card g$N free after $(($(date +%s) - T_F))s: used $used MiB (limit $MEMLIM), only prod comfyui@$N pid $PROD_PID on it"
fi

# 5. the command, as its own transient unit
UNIT="$PREFIX-g$N-$TS"
log "RUN unit=$UNIT RuntimeMaxSec=$((MAXMIN * 60)) CUDA_VISIBLE_DEVICES='$CVD'"
systemd-run --wait --collect --unit="$UNIT" -p Type=exec -p RuntimeMaxSec=$((MAXMIN * 60)) -p TimeoutStopSec=30 \
  -p StandardOutput=append:"$LOG" -p StandardError=append:"$LOG" \
  -E CUDA_VISIBLE_DEVICES="$CVD" -E GPUWIN_CARD="$N" -E GPUWIN_WID="$WID" -E GPUWIN_FLAGDIR="$FLAGDIR" \
  -E GPUWIN_DIR="$GW" -E GPUWIN_LOG="$LOG" -E PYTHONUNBUFFERED=1 \
  "$@" >> "$LOG" 2>&1 < /dev/null &
SRP=$!
UNIT_STARTED=1
wait "$SRP"
CRC=$?
SRP=""
RES=$(grep -a 'Finished with result:' "$LOG" | tail -n 1)
log "unit $UNIT ended, systemd-run rc=$CRC; ${RES:-no result line}"
if [ "$CRC" = 0 ]; then
  finish 0 "ok"
elif echo "$RES" | grep -q 'result: timeout'; then
  finish 8 "timeout"
else
  finish 8 "cmd_rc=$CRC"
fi
