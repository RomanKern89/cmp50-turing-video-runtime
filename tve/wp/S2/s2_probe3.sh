#!/bin/bash
# S2 probe 3 (sudo, read-only): comfyui@ unit args, RAM, disk, imports of comfy.utils, PyAV threading defaults.
set -u
echo "== unit"
systemctl cat comfyui@0 2>&1 | grep -v '^#' | head -n 40
ls /etc/systemd/system/comfyui@0.service.d/ 2>&1
ps -eo pid,user,nice,etimes,args | grep -i '[m]ain.py' | head -n 5
echo "== mem/disk"
free -g
df -h /data /tmp | head -n 5
echo "== comfy.utils imports"
grep -n "^import\|^from" /opt/ai/ComfyUI/comfy/utils.py | head -n 30
echo "== load"
cat /proc/loadavg
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Socket'
echo PROBE3_END
