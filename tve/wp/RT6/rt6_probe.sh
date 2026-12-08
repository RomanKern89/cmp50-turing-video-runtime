#!/bin/bash
# RT6 probe (read-only): weights file, dev tree, nvcc, cpu load
set -u
mkdir -p /data/ep01/ops4k/RT6
ls -la /data/ai-models/hf/03_seedvr2/vae/ /data/ai-models/vae/ 2>&1 | head -20
ls -la /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/ 2>&1 | head -30
sha256sum /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py 2>&1
ls -la /usr/local/cuda-12.8/bin/nvcc /home/lmserver/tve5 /home/lmserver/tve4 2>&1 | head -30
ls -la /data/ep01/ops4k/ 2>&1 | head -30
uptime; nproc; free -g | head -2
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,clocks.sm,power.draw --format=csv,noheader
echo PROBE_DONE
