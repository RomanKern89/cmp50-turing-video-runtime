#!/bin/bash
/home/lmserver/mf1207/ops4k/gpuwin.sh --bg 1 14 VF -- /home/lmserver/mf1207/ops4k/vf/vf_win.sh 1 008 2010 240 005
echo "launch rc=$?"
sleep 2
ls -t /data/ep01/gpuwin/VF_*.log | head -n 1
tail -n 5 $(ls -t /data/ep01/gpuwin/VF_*.log | head -n 1)
