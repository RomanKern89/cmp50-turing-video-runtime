#!/bin/bash
# W0 smoke window launch (the only GPU run of W0): card 1, MAXMIN 5, controller detached (gpuwin.sh --bg).
date -u +%FT%TZ
/home/lmserver/mf1207/ops4k/gpuwin.sh --bg 1 5 W0 -- /home/lmserver/mf1207/ops4k/w0_smoke.sh 1
echo "launch rc=$?"
sleep 3
ls -la /data/ep01/gpuwin/ | grep -E 'W0_|ctl_W0'
ls -la /data/ep01 | grep -E 'prod4k\.(pause|idle)|gpuwin\.lock'
cat /data/ep01/gpuwin/W0_*.log 2>/dev/null | tail -n 8
