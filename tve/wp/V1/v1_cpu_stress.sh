#!/bin/bash
# tve_stress.py --cpu-dry on the server (root: the venv python is root-only), no GPU.
V=/data/ep01/ops4k/V1
PY=/data/ai-venv-cu130/bin/python
cd $V
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 nice -n 19 timeout 300 \
  $PY -B $V/tve_stress.py $V/stage 200 --cpu-dry > $V/stress_cpu.log 2>&1 < /dev/null
echo "stress_cpu rc=$?" >> $V/stress_cpu.log
cat $V/stress_cpu.log
chown -R lmserver:lmserver $V
echo CPU_STRESS_DONE
