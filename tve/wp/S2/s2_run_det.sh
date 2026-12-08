#!/bin/bash
# S2 determinism probe of the STOCK encoder (sudo, CPU only, nice 19)
cd /data/ep01/ops4k/S2 || exit 2
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
md5sum s2_determinism.py
timeout 600 nice -n 19 /data/ai-venv-cu130/bin/python -B s2_determinism.py /data/ep01/ops4k/S2/run_det > run_det.log 2>&1
echo rc=$?
grep -E "^DET|Traceback|Error" run_det.log
echo RUN_END
