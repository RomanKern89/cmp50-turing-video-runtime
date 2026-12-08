#!/bin/bash
# W0 negative controls WITHOUT GPU (run as root): mock flag dir, mock HTTP worker (w0_mockworker.py), mock prod worker loop
# for g0 only (same loop as prod4k.sh, 2 s step), CUDA_VISIBLE_DEVICES empty in the window units, unit prefix gpuwin-test.
# Live prod flags in /data/ep01 are never touched (listed before and after).
set -u
D=/home/lmserver/mf1207/ops4k
G=$D/gpuwin.sh
TS=$(date -u +%Y%m%dT%H%M%SZ)
MD=/data/ep01/gpuwin/mock_$TS
mkdir -p "$MD/gw"
echo "=== W0 controls $TS, mock dir $MD"
livestate() { ls -la --time-style=full-iso /data/ep01 | grep -E 'prod4k\.(pause|idle)|gpuwin\.lock' || echo "  (no live pause/idle/lock files)"; }
echo "=== live flags BEFORE"; livestate

echo "=== R0 read-only live preflight: gpuwin.sh --check"
for n in 0 1; do "$G" --check "$n"; echo "check g$n rc=$?"; done

echo "=== R1 read-only: per-UUID nvidia-smi queries used by gpuwin"
for n in 0 1; do
  u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$n" | tr -d ' ')
  echo "g$n $u: compute apps [$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i "$u" | tr '\n' ';')] mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$u") MiB; prod comfyui@$n pid $(systemctl show -p MainPID --value "comfyui@$n")"
done
nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i GPU-00000000-0000-0000-0000-000000000000 > /dev/null 2>&1
echo "bogus UUID query rc=$? (expected non-zero: gpuwin then reports 'ERR nvidia-smi' = not free / close blocked)"

PORT=""
MW=""
for p in $(seq 18290 18299); do
  [ -z "$(ss -Htln "sport = :$p")" ] || continue
  python3 "$D/w0_mockworker.py" "$p" "$MD/mockworker.log" < /dev/null > "$MD/mockworker.err" 2>&1 &
  MW=$!
  for i in $(seq 1 15); do
    if curl -sf -m 1 "http://127.0.0.1:$p/system_stats" > /dev/null; then PORT=$p; break; fi
    sleep 0.3
  done
  [ -n "$PORT" ] && break
  kill "$MW" 2>/dev/null
done
[ -n "$PORT" ] || { echo "no port for the mock worker"; exit 1; }
echo "mock worker pid $MW on :$PORT"
mock_prod() {
  while :; do
    if [ -e "$MD/prod4k.pause.g0" ]; then
      echo "$(date -u +%T) g0 paused before MOCK" >> "$MD/prod4k.log"
      while [ -e "$MD/prod4k.pause.g0" ]; do touch "$MD/prod4k.idle.g0"; sleep 2; done
      rm -f "$MD/prod4k.idle.g0"
      echo "$(date -u +%T) g0 resumed" >> "$MD/prod4k.log"
    fi
    sleep 1
  done
}
mock_prod < /dev/null > /dev/null 2>&1 &
MP=$!
trap 'kill "$MW" "$MP" 2>/dev/null' EXIT
export GPUWIN_FLAGDIR="$MD" GPUWIN_DIR="$MD/gw" GPUWIN_URL="http://127.0.0.1:$PORT" GPUWIN_MOCK_GPU=1 GPUWIN_CVD= \
  GPUWIN_UNIT_PREFIX=gpuwin-test GPUWIN_IDLE_TIMEOUT=20
state() {
  echo "  state g$1: lock=$([ -d "$MD/gpuwin.lock.g$1" ] && echo HELD || echo free) pause=$([ -e "$MD/prod4k.pause.g$1" ] && echo SET || echo no) idle=$([ -e "$MD/prod4k.idle.g$1" ] && echo yes || echo no)"
}
lastlog() { ls -t "$MD/gw/$1"_*.log 2>/dev/null | head -n 1; }
unit_of() {  # first active test unit for card $1
  systemctl list-units --type=service --state=active --no-legend --plain "gpuwin-test-g$1-*" | awk '{print $1}' | head -n 1
}
wait_unit() {
  local u="" i
  for i in $(seq 1 60); do u=$(unit_of "$1"); [ -n "$u" ] && break; sleep 1; done
  echo "$u"
}

echo
echo "=== P (positive): short command on g0 -> rc 0, pause and lock gone, budget row, /free body, CUDA_VISIBLE_DEVICES empty"
"$G" 0 1 CTLP -- /bin/sh -c 'echo "hello from the window: CUDA_VISIBLE_DEVICES=[$CUDA_VISIBLE_DEVICES] GPUWIN_CARD=$GPUWIN_CARD"; sleep 2'
echo "P rc=$? (expected 0)"
state 0
sleep 3
state 0
echo "--- P log:"; cat "$(lastlog CTLP)"
echo "executed-output lines starting 'hello from the window' in the P log: $(grep -c '^hello from the window' "$(lastlog CTLP)") (expected 1: proves the whole-line greps below can see command output)"
echo "--- mock worker requests:"; cat "$MD/mockworker.log"
echo "--- mock prod log:"; cat "$MD/prod4k.log"

echo
echo "=== B (limit 1 min, sleep 600) + A (second window on the same card while B holds the lock)"
"$G" 0 1 CTLB -- sleep 600 > "$MD/ctlb.out" 2>&1 &
GB=$!
U=$(wait_unit 0)
UPID=$(systemctl show -p MainPID --value "$U")
echo "B runs as $U, MainPID $UPID: $(tr '\0' ' ' < "/proc/$UPID/cmdline"); CUDA_VISIBLE_DEVICES in the unit: [$(tr '\0' '\n' < "/proc/$UPID/environ" | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')] (set: $(tr '\0' '\n' < "/proc/$UPID/environ" | grep -c '^CUDA_VISIBLE_DEVICES='))"
state 0
echo "--- A:"
tA=$(date +%s%N)
"$G" 0 1 CTLA -- /bin/sh -c 'echo SHOULD-NOT-RUN-A'
rcA=$?
tA=$((($(date +%s%N) - tA) / 1000000))
echo "A rc=$rcA (expected 2) after ${tA} ms"
state 0
echo "lock owner after A: $(cat "$MD/gpuwin.lock.g0/owner" 2>/dev/null)"
echo "--- waiting for B to hit RuntimeMaxSec=60"
wait "$GB"
rcB=$?
echo "B rc=$rcB (expected 8)"
state 0
if kill -0 "$UPID" 2>/dev/null; then echo "sleep pid $UPID STILL ALIVE -> FAIL"; else echo "sleep pid $UPID is gone"; fi
echo "unit $U now: ActiveState=$(systemctl show -p ActiveState --value "$U") LoadState=$(systemctl show -p LoadState --value "$U")"
echo "--- B log:"; cat "$(lastlog CTLB)"
echo "--- A log:"; cat "$(lastlog CTLA)"
echo "executed-output lines 'SHOULD-NOT-RUN-A' (whole line) in all logs: $(cat "$MD"/gw/*.log | grep -cx 'SHOULD-NOT-RUN-A') (expected 0; the START line only quotes the command)"

echo
echo "=== S (signal): SIGTERM to a controller while its command runs -> rc 11, unit stopped, pause and lock gone"
"$G" 0 2 CTLS -- sleep 600 > "$MD/ctls.out" 2>&1 &
GS=$!
U=$(wait_unit 0)
UPID=$(systemctl show -p MainPID --value "$U")
echo "S runs as $U, MainPID $UPID; sending SIGTERM to controller pid $GS"
kill -TERM "$GS"
wait "$GS"
rcS=$?
echo "S rc=$rcS (expected 11)"
state 0
if kill -0 "$UPID" 2>/dev/null; then echo "sleep pid $UPID STILL ALIVE -> FAIL"; else echo "sleep pid $UPID is gone"; fi
echo "--- S log:"; cat "$(lastlog CTLS)"

echo
echo "=== H (command error): exit 3 -> rc 8, cleaned"
"$G" 0 1 CTLH -- /bin/sh -c 'echo failing on purpose; exit 3'
echo "H rc=$? (expected 8)"
state 0
grep -E 'Finished with result|GPUWIN CLOSE' "$(lastlog CTLH)"

echo
echo "=== C (no idle): g1 has no mock prod worker, IDLE_TIMEOUT 20 s -> rc 5, pause removed, lock free, command never ran"
tC=$(date +%s)
"$G" 1 1 CTLC -- /bin/sh -c 'echo SHOULD-NOT-RUN-C'
rcC=$?
echo "C rc=$rcC (expected 5) after $(($(date +%s) - tC)) s"
state 1
echo "--- C log:"; cat "$(lastlog CTLC)"
echo "whole-line 'SHOULD-NOT-RUN-C' or lines starting 'Running as unit' in the C log: $(grep -cxE 'SHOULD-NOT-RUN-C|Running as unit.*' "$(lastlog CTLC)") (expected 0)"

echo
echo "=== D (budget exhausted): add a fake closed 58.00 card-min row, request 5 -> rc 3 BEFORE the pause"
echo "--- budget before:"; cat "$MD/gw/budget.tsv"
printf 'FAKE58\tFAKE\tg0\t-\t-\t58.00\tclosed\n' >> "$MD/gw/budget.tsv"
n0=$(wc -l < "$MD/prod4k.log")
"$G" 0 5 CTLD -- /bin/sh -c 'echo SHOULD-NOT-RUN-D'
rcD=$?
sleep 3
n1=$(wc -l < "$MD/prod4k.log")
echo "D rc=$rcD (expected 3)"
state 0
echo "mock prod log lines $n0 -> $n1 (expected equal: the worker never saw a pause)"
echo "--- D log:"; cat "$(lastlog CTLD)"
echo "'pause set' lines in the D log: $(grep -c 'pause set' "$(lastlog CTLD)") (expected 0); whole-line SHOULD-NOT-RUN-D: $(grep -cx 'SHOULD-NOT-RUN-D' "$(lastlog CTLD)") (expected 0)"
echo "--- budget after:"; cat "$MD/gw/budget.tsv"

echo
echo "=== E (mock mode pointed at the 'live' dir): GPUWIN_LIVE_FLAGDIR=mock dir -> rc 10, nothing created"
GPUWIN_LIVE_FLAGDIR="$MD" "$G" 0 1 CTLE -- /bin/true
echo "E rc=$? (expected 10)"
state 0
echo "CTLE log files: $(ls "$MD/gw" | grep -c CTLE) (expected 0)"
echo "=== E2 (real mode on a non-live dir) -> rc 10"
GPUWIN_MOCK_GPU=0 "$G" 0 1 CTLE2 -- /bin/true
echo "E2 rc=$? (expected 10)"

echo
echo "=== F (usage)"
"$G" 2 1 CTLF -- /bin/true; echo "card 2 rc=$? (expected 10)"
"$G" 0 31 CTLF -- /bin/true; echo "MAXMIN 31 rc=$? (expected 10)"
"$G" 0 1 CTLF /bin/true; echo "missing -- rc=$? (expected 10)"
"$G" 0 1 'bad pkg' -- /bin/true; echo "bad PKG rc=$? (expected 10)"

echo
echo "=== DV devcomfy guards (DEVCOMFY_DIR points to a missing dir as a safety net: no instance can start)"
env -u GPUWIN_CARD DEVCOMFY_DIR=/nonexistent-devcomfy GPUWIN_FLAGDIR=/data/ep01 "$D/devcomfy.sh" 1 start
echo "DV1 outside a window, prod active: rc=$? (expected 3)"
DEVCOMFY_DIR=/nonexistent-devcomfy GPUWIN_CARD=1 "$D/devcomfy.sh" 1 start
echo "DV2 GPUWIN_CARD=1 but no lock dir in the flag dir: rc=$? (expected 3)"
DEVCOMFY_DIR=/nonexistent-devcomfy DEVCOMFY_ALLOW_NO_WINDOW=1 "$D/devcomfy.sh" 1 start
echo "DV3 ALLOW_NO_WINDOW=1 while ep01-prod4k is active: rc=$? (expected 3)"
mkdir "$MD/gpuwin.lock.g1"
DEVCOMFY_DIR=/nonexistent-devcomfy GPUWIN_CARD=1 "$D/devcomfy.sh" 1 start
echo "DV4 guard passes (GPUWIN_CARD=1 + lock dir), stops at the missing tree: rc=$? (expected 1)"
rmdir "$MD/gpuwin.lock.g1"
"$D/devcomfy.sh" 1 stop
echo "DV5 stop with nothing running: rc=$? (expected 0)"
"$D/devcomfy.sh" 1 status

echo
echo "=== leftovers"
systemctl list-units --all --no-legend --plain 'gpuwin-test-*' | grep . || echo "  no gpuwin-test units left"
ls -la "$MD"
echo "=== live flags AFTER"; livestate
echo "CONTROLS_END"
