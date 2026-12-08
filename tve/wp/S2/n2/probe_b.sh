#!/bin/bash
set -u
nproc; cat /proc/loadavg; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Socket|NUMA node'
echo "== vfset head"
sed -n 1,40p /home/lmserver/mf1207/vfset.py
echo "== W0 smoke log"
grep -E 'SMOKE|devcomfy\].*(UP|DOWN|start|ready|answers)|SR4K|idle|window' /data/ep01/gpuwin/W0_20261208T175535Z.log | head -n 40
echo "== run_main.log summary"
grep -E '^CHECK|^TIMING|S2_CPU|^start' /data/ep01/ops4k/S2/run_main.log | cut -c1-220 | head -n 80
echo "== run_det.log"
cat /data/ep01/ops4k/S2/run_det.log | cut -c1-400
echo "== a master ffprobe"
ffprobe -v error -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,color_range,color_space,color_transfer,color_primaries,codec_tag_string -of compact /data/ep01/sr4k/014/sr.mov
ffprobe -v error -show_entries format_tags -of compact /data/ep01/sr4k/014/sr.mov | cut -c1-300
cat /data/ep01/sr4k/014/win.json
echo PROBE_B_END
