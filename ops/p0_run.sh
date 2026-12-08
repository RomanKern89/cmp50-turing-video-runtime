#!/bin/bash
# P0 (sudo): main passive collection, detached (systemd-run), 45 min + final /history sweep; plus negative control:
# listener on a port with no ComfyUI (8197, checked free right before) must log only connect errors, no events.
P=/data/ep01/ops4k/P0
O=$P/raw_$(date -u +%H%M%S)
systemctl reset-failed p0-prof 2>/dev/null
systemd-run --quiet --unit=p0-prof -p RuntimeMaxSec=3300 -p Nice=10 -E CUDA_VISIBLE_DEVICES= \
  -p StandardOutput=append:$O.log -p StandardError=append:$O.log \
  /data/ai-venv-cu130/bin/python $P/passive_prof.py listen --out $O --duration 2700
NP=8197
if ss -ltn | grep -q ":$NP "; then echo "port $NP is busy - negative control skipped"; else
  N=$P/neg_$(date -u +%H%M%S)
  systemctl reset-failed p0-neg 2>/dev/null
  systemd-run --quiet --unit=p0-neg -p RuntimeMaxSec=120 -p Nice=10 -E CUDA_VISIBLE_DEVICES= \
    -p StandardOutput=append:$N.log -p StandardError=append:$N.log \
    /data/ai-venv-cu130/bin/python $P/passive_prof.py listen --out $N --ports $NP --duration 20 --no-samplers
  echo "NEG=$N port $NP (free at $(date -u +%T))"
fi
sleep 2
systemctl is-active p0-prof p0-neg
echo "OUT=$O"
