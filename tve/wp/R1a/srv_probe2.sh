#!/bin/bash
date -u
grep " ok " /data/ep01/prod4k.log | tail -n 20
for s in 001 002 003 004 005; do
  f=/data/ep01/sr4k/$s/sr.mov
  echo "== $s $(stat -c '%s %y' $f)"
  cat /data/ep01/sr4k/$s/win.json; echo
  ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=width,height,r_frame_rate,nb_read_packets,pix_fmt -of csv=p=0 $f
done
for s in 029 037 040 084; do
  echo "== wan $s $(stat -c '%s %y' /data/ep01/wan/$s/master.mov) rife $(stat -c '%s %y' /data/ep01/rife/$s/rife.mov 2>&1)"
  ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=width,height,r_frame_rate,nb_read_packets -of csv=p=0 /data/ep01/wan/$s/master.mov
  md5sum /data/ep01/rife/$s/rife.mov
done
echo PROBE2_DONE
