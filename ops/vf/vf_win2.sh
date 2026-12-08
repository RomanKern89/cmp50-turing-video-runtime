#!/bin/bash
# vf_win2.sh N SHOT CAP CORE PREVOUT - second V/F window on card N (inside gpuwin):
# 1) deterministic stress (vf_stress.py): references + 40 s baseline at 1970/+200, then 240 s at CAP/+CORE;
# 2) card back to 1970/+200; dev ComfyUI (fresh process = empty node cache) renders SHOT again -> A;
#    A vs prod master = baseline non-determinism of the pipeline; A vs PREVOUT/B (the CAP/+CORE render of window 1).
# The card always ends at 1970/+200 here; the decision to keep CAP/+CORE is taken after reading this log.
set -u
N=${1:?card}; SHOT=${2:?shot}; CAP=${3:?cap}; CORE=${4:?core}; PREV=${5:?prevout}
D=/home/lmserver/mf1207/ops4k
V=$D/vf
OUT=/data/ep01/ops4k/VF/win2_$(date -u +%Y%m%dT%H%M%SZ)_g${N}_${SHOT}
mkdir -p "$OUT"
log() { echo "$(date -u +%T) [vfwin2 g$N] $*"; }
UUID=$(nvidia-smi -i "$N" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
[ -n "$UUID" ] || { echo "no uuid"; exit 30; }
cleanup() {
  "$D/devcomfy.sh" "$N" stop
  python3 "$V/vfcard.py" set "$UUID" 1970 200 && log "card at 1970/+200"
  python3 "$V/vfcard.py" get "$UUID"
}
trap cleanup EXIT
T0=$(date -u +"%Y-%m-%d %H:%M:%S")
log "start uuid=$UUID shot=$SHOT stress point $CAP/+$CORE out=$OUT"
LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib OMP_NUM_THREADS=2 \
  /data/ai-venv-cu130/bin/python "$V/vf_stress.py" "$UUID" "$CAP" "$CORE" 240 2>&1 | tee "$OUT/stress.txt"
RS=${PIPESTATUS[0]}
python3 "$V/vfcard.py" set "$UUID" 1970 200
"$D/devcomfy.sh" "$N" start || { log "devcomfy start failed"; exit 20; }
SR4K_ROOT=$OUT/A SR4K_CHUNK=21/1 python3 /home/lmserver/mf1207/sr4k.py 2 7b 1024 "$SHOT"
RA=$?
CA=-; CAB=-
if [ "$RA" = 0 ]; then
  python3 "$V/vfcmp.py" /data/ep01/sr4k/$SHOT/sr.mov "$OUT/A/$SHOT/sr.mov" A1970_vs_prod; CA=$?
  python3 "$V/vfcmp.py" "$OUT/A/$SHOT/sr.mov" "$PREV/B/$SHOT/sr.mov" A1970_vs_B2010; CAB=$?
fi
XID=$(journalctl -k --since "$T0" --no-pager | grep -ci xid)
log "results: stress rc=$RS render A rc=$RA A_vs_prod rc=$CA A_vs_B rc=$CAB xid=$XID"
exit 0
