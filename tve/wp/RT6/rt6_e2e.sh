#!/bin/bash
# RT6: start the CPU end-to-end fold proof detached (root: the venv is root-only). No GPU: CUDA_VISIBLE_DEVICES= .
set -u
OUT=/data/ep01/ops4k/RT6
LOG=$OUT/fold_e2e.log
test -d $OUT || { echo "no $OUT"; exit 1; }
cd /home/lmserver/rt6 || exit 1
ARGS="${RT6_ARGS:-}"
setsid nohup env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUTF8=1 \
  nice -n 19 /data/ai-venv-cu130/bin/python fold_e2e.py $ARGS > $LOG 2>&1 < /dev/null &
echo "started pid $! log $LOG"
