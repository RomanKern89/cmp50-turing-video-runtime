#!/bin/bash
# S2 probe 1 (read-only): where is cmp50_turing installed, what does add_upscale use to save the master.
set -u
echo "== ops dir"
mkdir -p /data/ep01/ops4k/S2 && ls -la /data/ep01/ops4k/S2
echo "== cmp50_turing locations"
ls -la /opt/ai/ComfyUI/custom_nodes/ 2>&1 | head -n 60
for d in /opt/ai/ComfyUI/custom_nodes/cmp50_turing /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing; do
  echo "-- $d"; ls -la "$d" 2>&1; md5sum "$d"/*.py 2>&1
done
echo "== find other copies"
find /opt/ai /data/studio-video -maxdepth 4 -type d -name 'cmp50_turing*' 2>/dev/null
echo "== cmp50_video.py md5 + add_upscale"
md5sum /data/studio-video/bin/cmp50_video.py
grep -n "def add_upscale" /data/studio-video/bin/cmp50_video.py
grep -n -i "SaveVideo\|CreateVideo\|prores\|codec\|SaveAnimated\|VHS_\|save_to\|Cmp50" /data/studio-video/bin/cmp50_video.py | head -n 80
echo "== sr4k.py"
md5sum /home/lmserver/mf1207/sr4k.py
grep -n -i "save\|prores\|mov\|codec\|master" /home/lmserver/mf1207/sr4k.py | head -n 60
echo "== masters"
ls -la /data/ep01/sr4k/ 2>&1 | head -n 30
echo "== dev tree"
ls -la /opt/ai/ComfyUI-dev 2>&1 | head -n 5
echo "== versions"
/data/ai-venv-cu130/bin/python -c "import av,sys;print('av',av.__version__);print(av.codec.Codec('prores_ks','w').name if hasattr(av,'codec') else '')" 2>&1
which ffmpeg ffprobe; ffmpeg -hide_banner -version 2>&1 | head -n 2
echo "== nproc / load"
nproc; cat /proc/loadavg
echo PROBE1_END
