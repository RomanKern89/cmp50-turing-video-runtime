#!/bin/bash
# P0 (sudo): own work dir only. Nothing else in /data/ep01 is touched.
mkdir -p /data/ep01/ops4k/P0
chown lmserver:lmserver /data/ep01/ops4k/P0
ls -ld /data/ep01/ops4k /data/ep01/ops4k/P0
ss -ltn | grep -E ':81(8[89]|9[0-9]) ' || echo "no listener on 8188-8199?"
nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv,noheader
echo "prod4k env SR4K_*:"
for p in $(pgrep -f 'prod4k.sh'); do tr '\0' '\n' < /proc/$p/environ | grep -E '^SR4K' | tr '\n' ' '; echo " (pid $p)"; done
echo MKDIR_DONE
