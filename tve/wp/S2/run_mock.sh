#!/bin/bash
# S2 gate tooling self-test (root, CPU only, pinned 4 cores, nice 19)
cd /data/ep01/ops4k/S2 || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUTF8=1
timeout 800 taskset -c 32-35 nice -n 19 python3 -B s2_gate_mock.py /data/ep01/ops4k/S2/mock > mock.log 2>&1
echo "rc=$?" >> mock.log
cat mock.log | cut -c1-500
