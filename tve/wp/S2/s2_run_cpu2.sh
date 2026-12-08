#!/bin/bash
# S2 CPU test runner (root): CPU only, 4 pinned cores, nice 19. Log /data/ep01/ops4k/S2/cpu2.log
set -u
cd /data/ep01/ops4k/S2 || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUTF8=1
timeout 840 taskset -c 32-35 nice -n 19 /data/ai-venv-cu130/bin/python -B s2_cpu_test2.py /data/ep01/ops4k/S2/cpu2 > cpu2.log 2>&1
echo "rc=$?" >> cpu2.log
grep -E '^CHECK|^S2_CPU2|^start|^md5|^rc=|Error|Traceback' cpu2.log | cut -c1-400
