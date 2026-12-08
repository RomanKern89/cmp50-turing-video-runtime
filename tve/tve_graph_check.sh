#!/bin/bash
cd /home/lmserver/mf1207
cp /data/ep01/queue.json /tmp/q_b16.json
python3 requeue_live.py redo_b16.json /tmp/q_b16.json | tail -2
ls -la /home/lmserver/mf1207/kf6/kf_179_s33.png /data/ep01/locks/179.* /home/lmserver/mf1207/30-fp32vae.conf
python3 /home/lmserver/tve/tve_patch.py --check
bash -n /home/lmserver/tve/tve_graph.sh && echo SYNTAX_OK
ls -la --time-style=+%H:%M /home/lmserver/tve/tve_conv.cubin /home/lmserver/tve/tve_conv.cu /home/lmserver/tve/tve.py
md5sum /home/lmserver/tve/tve_conv.cu
for u in ep01-wan ep01-vaert tve-session ep01-tvegraph; do echo "$u $(systemctl is-active $u)"; done
ls /etc/systemd/system/comfyui@.service.d/ /etc/systemd/system/comfyui@0.service.d/ /etc/systemd/system/comfyui@1.service.d/ 2>&1
