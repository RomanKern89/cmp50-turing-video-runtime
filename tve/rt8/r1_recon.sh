#!/bin/bash
# RT8 recon (read-only): ComfyUI quant path, comfy_kitchen backends, model file header. No GPU use.
C=/opt/ai/ComfyUI
V=/data/ai-venv-cu130
SP=$V/lib/python3.12/site-packages
mkdir -p /data/ep01/ops4k/RT8
echo "== ComfyUI git"; (cd $C && git log -1 --format='%h %cd %s' 2>/dev/null)
echo "== quant files"; ls -la $C/comfy/quant_ops.py $C/comfy/ops.py 2>&1
echo "== grep messages"
grep -rn "Found quantization metadata\|Detected mixed precision\|Native ops\|emulated ops\|manual cast" $C/comfy/*.py | head -20
echo "== comfy_kitchen"
ls $SP | grep -i kitchen
pip_show=$($V/bin/python -m pip show comfy-kitchen 2>/dev/null | head -3); echo "$pip_show"
find $SP/comfy_kitchen -maxdepth 3 -name "*.py" | head -60
find $SP/comfy_kitchen -name "*.so" | head -20
echo "== nvidia-smi query"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,power.draw,power.limit,utilization.gpu,memory.used --format=csv,noheader
echo "== nvcc"
ls -d /usr/local/cuda*/bin/nvcc 2>&1
echo "== model"
ls -la /data/ai-models/hf/03_seedvr2/diffusion_models/ 2>&1
echo "== prior bench outputs"
ls -la /home/lmserver/vid1206/ 2>/dev/null | grep -i "bench\|bk\|out" | head
echo RECON1_DONE
