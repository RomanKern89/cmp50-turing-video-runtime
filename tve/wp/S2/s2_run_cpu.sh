#!/bin/bash
# S2 CPU test runner (sudo). No GPU: CUDA_VISIBLE_DEVICES empty, nice 19, small inputs (20 real frames).
# Arg 1: mode = main | breakdown | nice   (default main)
set -u
D=/data/ep01/ops4k/S2
PY=/data/ai-venv-cu130/bin/python
MODE=${1:-main}
SRC=/data/ep01/sr4k/001/sr.mov
cd $D || exit 2
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 S2_TORCH_THREADS=8
echo "start $(date -u +%FT%TZ) mode=$MODE load=$(cat /proc/loadavg)"
md5sum $D/node/prores_async.py $D/s2_cpu_test.py $D/s2_check_master.py
case $MODE in
  main)      timeout 780 nice -n 19 $PY -B $D/s2_cpu_test.py $D/run_main $SRC 20 > $D/run_main.log 2>&1; rc=$? ;;
  breakdown) timeout 300 nice -n 19 $PY -B $D/s2_cpu_test.py --breakdown $D/run_bd $SRC 10 > $D/run_bd.log 2>&1; rc=$? ;;
  nice)      timeout 120 nice -n 5 $PY -B $D/s2_cpu_test.py --nice-check $D/run_nice > $D/run_nice.log 2>&1; rc=$? ;;
  *) echo "bad mode"; exit 2 ;;
esac
echo "rc=$rc end $(date -u +%FT%TZ)"
LOG=$D/run_$( [ "$MODE" = main ] && echo main || ([ "$MODE" = breakdown ] && echo bd || echo nice) ).log
grep -E "^CHECK|^TIMING|^S2_CPU_TEST|^BREAKDOWN|^NICE_RESULT|Error|Traceback|error" "$LOG" | head -n 80 || true
echo "-- tail"
tail -n 8 "$LOG"
echo RUN_END
