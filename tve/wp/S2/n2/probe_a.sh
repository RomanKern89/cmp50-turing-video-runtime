#!/bin/bash
# S2 session-2 probe A (read-only): server state for the S1/S2 redesign.
set -u
date -u +%FT%TZ
echo "== prod unit"
systemctl show ep01-prod4k -p User -p ActiveState -p SubState -p ExecMainPID -p ActiveEnterTimestamp 2>&1
tail -n 6 /data/ep01/prod4k.log
echo "== shm / mem"
df -h /dev/shm; free -g; findmnt /dev/shm -o TARGET,SOURCE,FSTYPE,OPTIONS
ls -la /dev/shm | head -n 20
echo "== ops4k"
ls -la /data/ep01/ops4k/ /data/ep01/ops4k/S1 /data/ep01/ops4k/S2 2>&1 | head -n 80
echo "== files md5"
md5sum /home/lmserver/mf1207/sr4k.py /home/lmserver/mf1207/prod4k.sh /data/studio-video/bin/cmp50_video.py /opt/ai/ComfyUI/custom_nodes/cmp50_turing/__init__.py /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__init__.py /home/lmserver/mf1207/ops4k/gpuwin.sh /home/lmserver/mf1207/ops4k/devcomfy.sh /home/lmserver/mf1207/ops4k/w0_smoke.sh 2>&1
ls -la /opt/ai/ComfyUI/custom_nodes/cmp50_turing/ /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/ 2>&1 | head -n 40
ls -la /opt/ai/ComfyUI-dev | head -n 30
echo "== systemd-run"
which systemd-run; systemd-run --version | head -n 1
echo "== gpuwin dir"
ls -la /data/ep01/gpuwin 2>&1 | tail -n 20
cat /data/ep01/gpuwin/budget.tsv 2>&1 | tail -n 10
echo "== sr4k dirs"
ls /data/ep01/sr4k | wc -l; ls -la /data/ep01/sr4k/040 2>&1; ls -la /data/ep01/devsr 2>&1 | head
echo PROBE_A_END
