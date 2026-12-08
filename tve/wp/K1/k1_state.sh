#!/bin/bash
date -u +%FT%TZ
echo "== tve5"; ls -la /home/lmserver/tve5 2>&1
echo "== tve4"; ls -la /home/lmserver/tve4 2>&1
echo "== tve"; ls -la /home/lmserver/tve 2>&1 | head -40
echo "== ops4k"; ls -la /data/ep01/ops4k/ /data/ep01/ops4k/K1 /data/ep01/ops4k/V1 2>&1
echo "== M/ops4k"; ls -la /home/lmserver/mf1207/ops4k 2>&1
echo "== seedvr dir"; ls -la /opt/ai/ComfyUI/comfy/ldm/seedvr/ 2>&1
echo "== dev"; ls -la /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/ 2>&1
md5sum /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_rt.py /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/tve_rt.py 2>&1
echo "== prod"; tail -n 3 /data/ep01/prod4k.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,clocks.sm,power.draw --format=csv
uptime
