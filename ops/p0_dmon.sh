#!/bin/bash
# P0 (sudo): read-only nvidia-smi dmon (utilization + PCIe rx/tx MB/s), 1 s, 600 samples, detached
P=/data/ep01/ops4k/P0
O=$P/dmon_$(date -u +%H%M%S).txt
systemctl reset-failed p0-dmon 2>/dev/null
systemd-run --quiet --unit=p0-dmon -p RuntimeMaxSec=700 -p Nice=10 \
  -p StandardOutput=append:$O -p StandardError=append:$O \
  /usr/bin/nvidia-smi dmon -s ut -o DT -d 1 -c 600
sleep 3
systemctl is-active p0-dmon
head -n 6 $O
echo "OUT=$O"
