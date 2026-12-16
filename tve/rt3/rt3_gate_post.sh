#!/bin/bash
# rt3_gate_post.sh GATE_DIR [--keep] [--ref REF.mov] - CPU step after an RT3 GPU gate window (NOT inside a window, no GPU):
# for every variant the gate rendered, encode its raw master exactly like the prod graph's CreateVideo + SaveVideo(prores)
# (rt3_master_cmp.py, comfy_api of the prod tree imported read-only) and compare packet by packet with the reference SR
# master (only when the win.json next to it has the gate's window and chunk law; else SKIP). Then the raw masters and
# encodes are deleted (--keep: left in /data/ep01/ops4k/RT3/raw).
# Reference: --ref REF.mov (or env RT3_POST_REF); default /data/ep01/sr4k/NNN/sr.mov. The one used is printed. Since RT6
# (2026-12-09 03:25Z) the matching reference for a gate on the RT6 path is /data/ep01/sr4k_rt6ab/g0/NNN/sr.mov.
# CPU budget: nice 19, cores 0-3 (taskset), CUDA_VISIBLE_DEVICES empty. ~2-4 min per variant (ProRes 4444, 2560x1440).
# Run as root (venv python):
#   lm.py sudo "bash /data/ep01/ops4k/RT3/rt3_gate_post.sh /data/ep01/ops4k/RT3/gate_<TS> --ref /data/ep01/sr4k_rt6ab/g0/040/sr.mov"
# Last line: "RT3_POST PASS|FAIL|SKIP stock=<verdict> rt3=<verdict> ref=<path>". PASS needs rt3 PASS (and stock PASS when
# present).
set -u
G=${1:?gate dir}
shift
KEEP=""
REF=${RT3_POST_REF:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) KEEP=--keep ;;
    --ref) [ $# -ge 2 ] || { echo "--ref needs a path" >&2; exit 2; }; REF=$2; shift ;;
    --ref=*) REF=${1#--ref=} ;;
    *) echo "usage: rt3_gate_post.sh GATE_DIR [--keep] [--ref REF.mov]" >&2; exit 2 ;;
  esac
  shift
done
RT3=/data/ep01/ops4k/RT3
PY=/data/ai-venv-cu130/bin/python
case "$(readlink -f "$G")" in "$RT3"/gate_*) ;; *) echo "not a gate dir under $RT3: $G" >&2; exit 2 ;; esac
[ -f "$G/run_rt3.json" ] || { echo "no $G/run_rt3.json" >&2; exit 2; }
say() { echo "$(date -u +%T) [rt3post] $*"; }
SHOT=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['shot'])" "$G/run_rt3.json") || exit 2
[ -n "$REF" ] || REF=/data/ep01/sr4k/$SHOT/sr.mov
[ -f "$REF" ] || { echo "reference master $REF does not exist" >&2; exit 2; }
[ -f "$(dirname "$REF")/win.json" ] || { echo "no win.json next to the reference $REF" >&2; exit 2; }
say "reference master: $REF ($(stat -c '%s B, mtime %y' "$REF" | cut -c1-40)); win.json: $("$PY" -c "
import json, sys
w = json.load(open(sys.argv[1]))
print('src', w.get('src'), 'chunk', w.get('chunk'), w.get('chunks'), 'master', w.get('master'), 'finalized', w.get('finalized_utc'))" \
  "$(dirname "$REF")/win.json")"
declare -A V
for v in stock rt3; do
  [ -f "$G/run_$v.json" ] || continue
  say "variant $v: encode + compare with $REF"
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=4 nice -n 19 taskset -c 0-3 \
    "$PY" -B "$RT3/code/rt3_master_cmp.py" --gate "$G" --variant "$v" --ref "$REF" > "$G/master_$v.log" 2>&1
  rc=$?
  tail -n 1 "$G/master_$v.log" | cut -c1-600
  V[$v]=$(awk '/^RT3_MASTER/ {print $2}' "$G/master_$v.log" | tail -n 1)
  [ -n "${V[$v]}" ] || V[$v]="ERROR(rc=$rc)"
done
RAWB=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['raw_base'])" "$G/run_rt3.json")
if [ "$KEEP" != --keep ]; then
  case "$RAWB" in "$RT3"/raw/rt3g_*) rm -f "$RAWB"_* ; say "removed ${RAWB}_*" ;; *) say "raw base $RAWB not under $RT3/raw: not removed" ;; esac
fi
chown -R lmserver:lmserver "$G" 2>/dev/null
R=${V[rt3]:-none}
S=${V[stock]:-none}
if [ "$R" = PASS ] && { [ "$S" = PASS ] || [ "$S" = none ]; }; then
  OUT=PASS
elif [ "$R" = SKIP ] && { [ "$S" = SKIP ] || [ "$S" = none ]; }; then
  OUT=SKIP
else
  OUT=FAIL
fi
echo "RT3_POST $OUT stock=$S rt3=$R ref=$REF dir=$G"
[ "$OUT" = FAIL ] && exit 1
exit 0
