#!/bin/bash
L=/data/ep01/gpuwin/VF2_20261208T182948Z.log
for i in $(seq 1 100); do
  if grep -q "GPUWIN CLOSE" $L 2>/dev/null; then break; fi
  sleep 15
done
grep -vE "system_stats|\[devcomfy\] env" $L | tail -n 45
echo DONE_MARK
