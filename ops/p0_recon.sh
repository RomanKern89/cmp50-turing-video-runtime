#!/bin/bash
# P0 recon (read-only): prod state, ComfyUI event code paths, tools available. No GPU, no ComfyUI POST.
echo "=== P0 recon $(date -u +%FT%TZ) user=$(id -un)"
echo "--- units"
systemctl is-active ep01-prod4k comfyui@0 comfyui@1
systemctl show -p ActiveEnterTimestamp ep01-prod4k comfyui@0 comfyui@1
echo "--- prod4k.log tail"
tail -n 25 /data/ep01/prod4k.log
echo "--- prod4k_g0.log tail"
tail -n 8 /data/ep01/prod4k_g0.log
echo "--- prod4k_g1.log tail"
tail -n 8 /data/ep01/prod4k_g1.log
echo "--- pause/idle flags"
ls -la /data/ep01/ | grep -E 'pause|idle|gpuwin' || echo none
echo "--- sr4k dirs: $(ls /data/ep01/sr4k | wc -l)"
ls -lt --time-style=+%FT%T /data/ep01/sr4k | head -n 8
echo "--- ops4k"
ls -la /data/ep01/ops4k 2>&1 | head -n 20
echo "--- comfyui procs"
pgrep -af 'main.py' | cut -c1-250
echo "--- ComfyUI git"
git -C /opt/ai/ComfyUI log -1 --format='%H %cd %s' 2>&1 | head -n 2
cat /opt/ai/ComfyUI/comfyui_version.py 2>/dev/null | head -n 5
echo "--- tools"
for t in py-spy pidstat mpstat ss; do printf '%s: ' $t; command -v $t || echo missing; done
CUDA_VISIBLE_DEVICES= /data/ai-venv-cu130/bin/python -c "import aiohttp,sys; print('aiohttp', aiohttp.__version__, sys.version.split()[0])"
ls /data/ai-venv-cu130/bin/ | grep -i spy || echo 'no py-spy in venv'
echo "--- nvidia-smi"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv
echo "--- disk"
df -h /data | tail -n 1
echo "--- journal access"
journalctl -u comfyui@0 -n 3 --no-pager 2>&1 | cut -c1-200
echo "=== recon end"
