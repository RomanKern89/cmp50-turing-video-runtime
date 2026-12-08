#!/bin/bash
# RT8: CPU-only dry run of rt8_bench.py (no GPU visible, no bytecode written into the prod ComfyUI tree).
D=/data/ep01/ops4k/RT8
cd "$D" || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=4 RT8_OUT=$D/dry
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
mkdir -p $D/dry
timeout 300 nice -n 19 /data/ai-venv-cu130/bin/python $D/rt8_bench.py --dry > $D/dry/dry.log 2>&1 < /dev/null
echo "RC=$?"
grep -v -i "warn" $D/dry/dry.log | tail -n 40
chown -R lmserver:lmserver $D
# nothing new under the prod tree
find /opt/ai/ComfyUI -newer $D/rt8_bench.py -type f 2>/dev/null | head -5 | sed 's/^/NEWER_IN_PROD_TREE: /'
echo DRY_DONE
