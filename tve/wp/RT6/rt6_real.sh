#!/bin/bash
# RT6: fp16 analysis of the fold on real decoder activations (CPU only), detached; root (venv is root-only).
set -u
OUT=/data/ep01/ops4k/RT6
cd /home/lmserver/rt6 || exit 1
setsid nohup env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUTF8=1 \
  nice -n 19 /data/ai-venv-cu130/bin/python fold_real.py $OUT/real_still.png ${RT6_ARGS:-} > $OUT/fold_real.log 2>&1 < /dev/null &
echo "started pid $! log $OUT/fold_real.log"
