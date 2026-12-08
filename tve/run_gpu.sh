#!/bin/bash
# run a TVE script on one GPU as root in the ComfyUI venv; args file /home/lmserver/tve/args.txt: "GPU script.py [args...]"
# output -> /home/lmserver/tve/out.log (also printed)
cd /home/lmserver/tve
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
read -r GPU SCRIPT REST < /home/lmserver/tve/args.txt
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,clocks.sm,power.draw --format=csv,noheader
CUDA_VISIBLE_DEVICES=$GPU timeout 1500 /data/ai-venv-cu130/bin/python /home/lmserver/tve/$SCRIPT $REST > /home/lmserver/tve/out.log 2>&1 < /dev/null
echo "RC=$?" >> /home/lmserver/tve/out.log
grep -vE "Warning|warn\(" /home/lmserver/tve/out.log | tail -60
chown -R lmserver: /home/lmserver/tve
echo RUN_GPU_DONE
