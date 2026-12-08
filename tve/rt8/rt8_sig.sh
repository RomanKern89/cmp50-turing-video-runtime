#!/bin/bash
# RT8: CPU-only pre-check of names/signatures/block loading (no GPU visible, no bytecode into the prod tree).
D=/data/ep01/ops4k/RT8
cd "$D" || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=4 RT8_OUT=$D/dry
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
mkdir -p $D/dry
touch $D/dry/.sig_start
timeout 600 nice -n 19 /data/ai-venv-cu130/bin/python $D/rt8_sig.py > $D/dry/sig.log 2>&1 < /dev/null
echo "RC=$?"
grep -E "^SIG|Error|error|Traceback" $D/dry/sig.log | tail -n 90
chown -R lmserver:lmserver $D
find /opt/ai/ComfyUI /data/ai-venv-cu130/lib/python3.12/site-packages/comfy_kitchen -newer $D/dry/.sig_start -type f 2>/dev/null | head -5 | sed 's/^/NEWER_IN_PROD_TREE: /'
# read-only telemetry query check (allowed: nvidia-smi --query-...)
nvidia-smi --query-gpu=index,uuid,name,memory.used,clocks.sm,power.draw,power.limit,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>&1 | sed 's/^/SMI: /'
echo SIG_DONE
