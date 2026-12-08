#!/bin/bash
# K1 recon (read-only): v4 build dir, installed runtime, toolchain, free space, GPU state (query only)
echo "== whoami: $(whoami)  date: $(date -u +%FT%TZ)"
echo "== v4 build dir"
ls -la /home/lmserver/tve4 2>&1 | head -30
echo "== tve5 exists?"
ls -la /home/lmserver/tve5 2>&1 | head -5
echo "== installed runtime (prod tree, read only)"
ls -la /opt/ai/ComfyUI/comfy/ldm/seedvr/ 2>&1 | grep -E "tve|vae.py" | head -20
md5sum /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_rt.py /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_conv.cubin /home/lmserver/tve4/tve.py /home/lmserver/tve4/tve_conv.cu /home/lmserver/tve4/tve_conv.cubin /home/lmserver/tve4/tve_bench4.py 2>&1
echo "== toolchain"
/usr/local/cuda-12.8/bin/nvcc --version 2>&1 | tail -n 2
ls /usr/bin/g++-13 2>&1
/usr/local/cuda-12.8/bin/cuobjdump --version 2>&1 | tail -n 1
echo "== ops4k"
ls -la /data/ep01/ops4k/ 2>&1 | head -30
df -h /home /data 2>&1
echo "== nproc / load"
nproc; uptime
echo "== GPU query"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,clocks.sm --format=csv,noheader 2>&1
echo "== venv torch (CPU only)"
CUDA_VISIBLE_DEVICES= /data/ai-venv-cu130/bin/python -c "import torch,sys;print(sys.version.split()[0], torch.__version__)" 2>&1 | tail -n 2
echo "== prod units"
systemctl is-active ep01-prod4k comfyui@0 comfyui@1 2>&1
tail -n 3 /data/ep01/prod4k.log 2>&1
echo PROBE_DONE
