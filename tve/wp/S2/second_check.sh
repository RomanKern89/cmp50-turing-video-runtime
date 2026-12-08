G=/data/ep01/ops4k/S2/gate_20261208T193933Z
for f in $G/C/005/sr.mov /data/ep01/sr4k/005/sr.mov /data/ep01/sr4k/008/sr.mov; do
  printf '%s ' "$f"; taskset -c 32-35 nice -n 19 ffmpeg -v error -nostdin -threads 4 -i "$f" -map 0:v:0 -f md5 - 2>&1
done
md5sum $G/C/005/sr.mov /data/ep01/sr4k/005/sr.mov | cut -c1-12
ls -l $G/C/005/; cat $G/C/005/win.json | head -c 600; echo
for i in $(seq 1 100); do grep -q '^S2_DRY_ALL' /data/ep01/ops4k/S2/dry_all.log && break; sleep 5; done
grep -E '^(RESULT|S2_DRY_ALL)' /data/ep01/ops4k/S2/dry_all.log | cut -c1-240
md5sum /home/lmserver/mf1207/sr4k.py /data/studio-video/bin/cmp50_video.py /opt/ai/ComfyUI/custom_nodes/cmp50_turing/__init__.py | cut -c1-8; ls /opt/ai/ComfyUI/custom_nodes/cmp50_turing/prores_async.py 2>&1 | tail -1; ls /dev/shm/cmp50sr 2>&1 | head -3
