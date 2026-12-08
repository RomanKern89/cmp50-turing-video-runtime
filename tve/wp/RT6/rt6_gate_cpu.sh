#!/bin/bash
# RT6: CPU plumbing smoke test of rt6_gate.py's e2e part (no GPU: CUDA_VISIBLE_DEVICES=), foreground, root (venv).
set -u
cd /home/lmserver/rt6 || exit 1
md5sum rt6_gate.py tve6.py tve_upfold.py fold_patch.py up_fold.py
mkdir -p /data/ep01/ops4k/RT6/smoke
timeout 600 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 \
  nice -n 19 /data/ai-venv-cu130/bin/python rt6_gate.py --cpu --small --out /data/ep01/ops4k/RT6/smoke \
  --still /data/ep01/ops4k/RT6/real_still.png > /data/ep01/ops4k/RT6/smoke/gate_cpu.log 2>&1
echo "rc=$?"
grep -v "^WARNING:root:CMP50 TVE calls" /data/ep01/ops4k/RT6/smoke/gate_cpu.log | tail -n 25
chown -R lmserver:lmserver /data/ep01/ops4k/RT6/smoke
