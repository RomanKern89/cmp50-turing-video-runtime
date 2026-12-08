#!/bin/bash
# W0 read-only poll: wait (<= 600 s) for GPUWIN CLOSE in the newest W0 window log, progress every 20 s, then dump.
L=$(ls -t /data/ep01/gpuwin/W0_*.log | head -n 1)
echo "log $L"
t0=$(date +%s)
while [ $(($(date +%s) - t0)) -lt 600 ]; do
  grep -q 'GPUWIN CLOSE' "$L" && break
  echo "$(date -u +%T) | $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ')| $(tail -n 1 "$L" | cut -c1-200)"
  sleep 20
done
echo "=== window log"
cat "$L"
echo "=== ctl out tail"
tail -n 5 "/data/ep01/gpuwin/ctl_$(basename "$L" .log | sed 's/^W0_/W0_/').out" 2>/dev/null
echo "=== prod4k.log tail"
tail -n 8 /data/ep01/prod4k.log
echo "=== flags"
ls -la /data/ep01 | grep -E 'prod4k\.(pause|idle)|gpuwin\.lock' || echo "no live pause/idle/lock"
echo "=== budget"
cat /data/ep01/gpuwin/budget.tsv
echo "=== units"
systemctl list-units --all --no-legend --plain 'gpuwin-*' | grep . || echo "no gpuwin units"
