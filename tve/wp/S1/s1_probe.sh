#!/bin/bash
date -u +%FT%TZ
md5sum /home/lmserver/mf1207/sr4k.py /data/studio-video/bin/cmp50_video.py
ls -la --time-style=full-iso /home/lmserver/mf1207/sr4k.py /data/studio-video/bin/cmp50_video.py
md5sum /home/lmserver/mf1207/prod4k.sh
cat /home/lmserver/mf1207/prod4k_chunk.txt 2>/dev/null
echo "--- prod4k.log tail"
tail -n 30 /data/ep01/prod4k.log
echo "--- g0 tail"
tail -n 12 /data/ep01/prod4k_g0.log
echo "--- g1 tail"
tail -n 12 /data/ep01/prod4k_g1.log
ls -la /data/ep01/ops4k 2>&1 | head -30
ls /data/ep01/prod4k.* 2>&1
