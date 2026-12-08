#!/bin/bash
# P0 (as lmserver, read-only): wait (<= 16 min) until both v2 collectors have ended, then run the final analysis.
for i in $(seq 1 96); do
  a=$(systemctl is-active p0-prof2 2>/dev/null); b=$(systemctl is-active p0-dmon2 2>/dev/null)
  if [ "$a" != "active" ] && [ "$b" != "active" ]; then echo "collectors ended ($a/$b) at $(date -u +%T)"; break; fi
  sleep 10
done
bash /data/ep01/ops4k/P0/p0_final.sh
