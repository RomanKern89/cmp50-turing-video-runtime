#!/bin/bash
# vf_win.sh N SHOT CAP CORE CTRLSHOT - V/F stability + bit-exact gate, runs INSIDE a gpuwin window on card N:
#   gpuwin.sh --bg N 14 VF -- /home/lmserver/mf1207/ops4k/vf/vf_win.sh N 008 2010 240 005
# 1) comparator negative control in background: prod master SHOT vs prod master CTRLSHOT must NOT match;
# 2) dev ComfyUI on card N, card N set to lock 210..CAP + core offset CORE (THIS card only, mem untouched);
# 3) re-render SHOT exactly like prod (sr4k.py, chunk 21/1) -> B; telemetry 1 Hz; compare B with the prod master
#    frame by frame (framemd5 of decoded frames);
# 4) B != prod -> card back to 1970/+200, render A, compare A with prod and with B (clock fault vs non-determinism);
# 5) verdict: PASS only if B == prod on every frame, negative control failed as it must, 0 Xid since start.
#    PASS -> the card KEEPS CAP/+CORE for the prod run (gpuwin then lifts the pause); anything else -> 1970/+200.
set -u
N=${1:?card}; SHOT=${2:?shot}; CAP=${3:?cap}; CORE=${4:?core}; CTRL=${5:?ctrlshot}
D=/home/lmserver/mf1207/ops4k
V=$D/vf
OUT=/data/ep01/ops4k/VF/win_$(date -u +%Y%m%dT%H%M%SZ)_g${N}_${SHOT}
OLD_CAP=1970
OLD_CORE=200
KEEP=0
SMP=
mkdir -p "$OUT"
log() { echo "$(date -u +%T) [vfwin g$N] $*"; }
restore() {
  if [ "$KEEP" = 1 ]; then
    log "KEEP new V/F: lock 210..$CAP core +$CORE on g$N"
  else
    python3 "$V/vfcard.py" set "$UUID" "$OLD_CAP" "$OLD_CORE" && log "restored $OLD_CAP/+$OLD_CORE on g$N" || log "RESTORE FAILED"
  fi
  python3 "$V/vfcard.py" get "$UUID"
}
cleanup() {
  [ -n "$SMP" ] && kill "$SMP" 2>/dev/null
  "$D/devcomfy.sh" "$N" stop
  restore
}
telemetry_summary() {
  awk -F', ' -v tag="$2" '{u=$4+0; s=$2+0; if (u>=90) {n++; ss+=s; pw+=$3+0; if ($5=="Active") {p++; sp+=s} else {f++; sf+=s}}}
    END {if (n==0) {print "TELEMETRY " tag " no busy samples"; exit}
         printf "TELEMETRY %s busy=%d pcap=%.1f%% sm_busy=%.0f sm_pcap=%.0f sm_free=%.0f pw=%.1f\n", tag, n, 100*p/n, ss/n, (p?sp/p:0), (f?sf/f:0), pw/n}' "$1"
}
UUID=$(nvidia-smi -i "$N" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
[ -n "$UUID" ] || { echo "no uuid for card $N"; exit 30; }
trap cleanup EXIT
T0=$(date -u +"%Y-%m-%d %H:%M:%S")
PROD=/data/ep01/sr4k/$SHOT/sr.mov
CTRLM=/data/ep01/sr4k/$CTRL/sr.mov
log "start uuid=$UUID shot=$SHOT ctrl=$CTRL new=$CAP/+$CORE out=$OUT"
python3 "$V/vfcard.py" get "$UUID"
[ -f "$PROD" ] && [ -f "$CTRLM" ] || { log "missing prod master"; exit 31; }
python3 "$V/vfcmp.py" "$PROD" "$CTRLM" NEGCTL_prod${SHOT}_vs_prod${CTRL} > "$OUT/negctl.txt" 2>&1 &
NEGPID=$!
"$D/devcomfy.sh" "$N" start || { log "devcomfy start failed"; exit 20; }
python3 "$V/vfcard.py" set "$UUID" "$CAP" "$CORE" || { log "set V/F failed"; exit 21; }
nvidia-smi -i "$UUID" --query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.sw_power_cap,temperature.gpu --format=csv,noheader -lms 1000 > "$OUT/telemetry_B.csv" &
SMP=$!
SR4K_ROOT=$OUT/B SR4K_CHUNK=21/1 python3 /home/lmserver/mf1207/sr4k.py 2 7b 1024 "$SHOT"
RB=$?
kill "$SMP" 2>/dev/null; SMP=
telemetry_summary "$OUT/telemetry_B.csv" "B_${CAP}_+${CORE}"
[ "$RB" = 0 ] || { log "render B failed rc=$RB"; exit 22; }
python3 "$V/vfcmp.py" "$PROD" "$OUT/B/$SHOT/sr.mov" B_vs_prod
CB=$?
wait "$NEGPID"; NEGRC=$?
cat "$OUT/negctl.txt"
CA=-; CAB=-
if [ "$CB" != 0 ]; then
  log "B differs from prod -> render A at $OLD_CAP/+$OLD_CORE to separate clock fault from non-determinism"
  python3 "$V/vfcard.py" set "$UUID" "$OLD_CAP" "$OLD_CORE"
  nvidia-smi -i "$UUID" --query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.sw_power_cap,temperature.gpu --format=csv,noheader -lms 1000 > "$OUT/telemetry_A.csv" &
  SMP=$!
  SR4K_ROOT=$OUT/A SR4K_CHUNK=21/1 python3 /home/lmserver/mf1207/sr4k.py 2 7b 1024 "$SHOT"
  RA=$?
  kill "$SMP" 2>/dev/null; SMP=
  telemetry_summary "$OUT/telemetry_A.csv" "A_${OLD_CAP}_+${OLD_CORE}"
  if [ "$RA" = 0 ]; then
    python3 "$V/vfcmp.py" "$PROD" "$OUT/A/$SHOT/sr.mov" A_vs_prod; CA=$?
    python3 "$V/vfcmp.py" "$OUT/A/$SHOT/sr.mov" "$OUT/B/$SHOT/sr.mov" A_vs_B; CAB=$?
  fi
fi
XID=$(journalctl -k --since "$T0" --no-pager | grep -ci xid)
log "results: B_vs_prod rc=$CB negctl rc=$NEGRC (must be 1) A_vs_prod rc=$CA A_vs_B rc=$CAB xid=$XID"
if [ "$CB" = 0 ] && [ "$NEGRC" = 1 ] && [ "$XID" = 0 ]; then
  KEEP=1
  log "VFWIN PASS: $CAP/+$CORE bit-exact with the 1970/+200 prod master, 0 Xid"
  exit 0
fi
if [ "$CB" != 0 ] && [ "$CA" = 0 ]; then
  log "VFWIN FAIL_CLOCK: new V/F changes bits while 1970/+200 reproduces prod"
elif [ "$CB" != 0 ]; then
  log "VFWIN NONDET: neither run reproduces prod bit-exactly (A_vs_B rc=$CAB)"
else
  log "VFWIN FAIL: negctl rc=$NEGRC xid=$XID"
fi
exit 1
