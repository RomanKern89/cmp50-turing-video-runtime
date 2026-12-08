#!/bin/bash
# P0 (sudo): 100-second fact test of the listener on the prod ports (read-only), detached via systemd-run.
P=/data/ep01/ops4k/P0
O=$P/fact_$(date -u +%H%M%S)
echo "sr4k.py env SR4K_*:"
for p in $(pgrep -f 'sr4k.py'); do tr '\0' '\n' < /proc/$p/environ | grep -E '^SR4K' | tr '\n' ' '; echo " (pid $p)"; done
systemctl reset-failed p0-fact 2>/dev/null
systemd-run --quiet --unit=p0-fact -p RuntimeMaxSec=300 -p Nice=10 -E CUDA_VISIBLE_DEVICES= \
  -p StandardOutput=append:$O.log -p StandardError=append:$O.log \
  /data/ai-venv-cu130/bin/python $P/passive_prof.py listen --out $O --duration 100
sleep 2
systemctl is-active p0-fact
echo "OUT=$O"
