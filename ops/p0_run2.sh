#!/bin/bash
# P0 (sudo): second collection with listener v2 (throttle telemetry, precise boot time), 50 min, + dmon PCIe for
# the same window. The first collection (p0-prof, v1) keeps running to its end; v1 code kept as passive_prof_v1.py.
P=/data/ep01/ops4k/P0
test -f $P/passive_prof_v1.py || cp -p $P/passive_prof.py.v1 $P/passive_prof_v1.py 2>/dev/null
ls -la $P/passive_prof*.py
O=$P/raw2_$(date -u +%H%M%S)
systemctl reset-failed p0-prof2 2>/dev/null
systemd-run --quiet --unit=p0-prof2 -p RuntimeMaxSec=3600 -p Nice=10 -E CUDA_VISIBLE_DEVICES= \
  -p StandardOutput=append:$O.log -p StandardError=append:$O.log \
  /data/ai-venv-cu130/bin/python $P/passive_prof.py listen --out $O --duration 3000
D=$P/dmon2_$(date -u +%H%M%S).txt
systemctl reset-failed p0-dmon2 2>/dev/null
systemd-run --quiet --unit=p0-dmon2 -p RuntimeMaxSec=3200 -p Nice=10 \
  -p StandardOutput=append:$D -p StandardError=append:$D \
  /usr/bin/nvidia-smi dmon -s ut -o DT -d 1 -c 3050
sleep 4
systemctl is-active p0-prof p0-prof2 p0-dmon2
tail -n 3 $O.log
tail -n 1 $O/gpu.jsonl | cut -c1-600
echo "OUT=$O DMON=$D"
