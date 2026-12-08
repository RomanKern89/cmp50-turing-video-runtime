#!/bin/bash
echo "=== callers of cmp50_video"
grep -ln "cmp50_video" /home/lmserver/mf1207/*.py /home/lmserver/mf1207/*.sh /data/studio-video/bin/* /usr/local/bin/cmp50-video /usr/local/sbin/* 2>/dev/null
echo "=== free_worker overrides / SR4K_FREE"
grep -n "free_worker\|SR4K_FREE" /home/lmserver/mf1207/*.py /home/lmserver/mf1207/*.sh 2>/dev/null
echo "=== run_graph callers"
grep -n "run_graph" /home/lmserver/mf1207/*.py 2>/dev/null | head -30
echo "=== CausalMemoryCache uses"
grep -n "CausalMemoryCache(" /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py
echo "=== sr4k dir"
ls /data/ep01/sr4k | head -5; ls /data/ep01/sr4k | wc -l
ls /data/ep01/sr4k/*/sr.mov 2>/dev/null | wc -l
ls -la --time-style=full-iso /data/ep01/sr4k/001 /data/ep01/sr4k/002 2>&1
