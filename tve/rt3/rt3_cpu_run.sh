#!/bin/bash
# RT3: run one CPU test on lmserver (no GPU: CUDA_VISIBLE_DEVICES empty, nice 19, 4 threads, hard time limit).
# usage (via lm.py sudo, the venv python is root only): rt3_cpu_run.sh TEST.py [args...]
# Log: /data/ep01/ops4k/RT3/logs/<test>_<UTC>.log (owned by lmserver). Prints the log tail and RC.
set -u
D=/data/ep01/ops4k/RT3
PY=/data/ai-venv-cu130/bin/python
T=${1:?test file}
shift
mkdir -p $D/logs
chown lmserver:lmserver $D/logs
L=$D/logs/$(basename "$T" .py)_$(date -u +%Y%m%dT%H%M%SZ).log
cd $D/tests || exit 2
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  nice -n 19 timeout 1500 $PY -B "$D/tests/$T" "$@" > "$L" 2>&1
RC=$?
chown lmserver:lmserver "$L"
echo "LOG $L RC=$RC"
tail -n 60 "$L"
echo "RT3_CPU_RUN_DONE RC=$RC"
