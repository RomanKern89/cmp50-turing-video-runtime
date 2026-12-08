#!/bin/bash
# V1 gate input (CPU only, before the GPU window; as lmserver): 25 frames of shot 040, the window prod/bench used
# (src [14,39) of /data/ep01/wan/040/master.mov, see /data/ep01/vrt/Uy0/040/win.json), lanczos x2 to 2560x1440 as the
# graph's ImageScaleBy does, rgb24 raw. Output /data/ep01/ops4k/V1/data/shot040_src14_25f_2560x1440.rgb24 (276480000 B).
set -u
D=/data/ep01/ops4k/V1/data
SRC=/data/ep01/wan/040/master.mov
OUT=$D/shot040_src14_25f_2560x1440.rgb24
mkdir -p $D
cat /data/ep01/vrt/Uy0/040/win.json; echo
nice -n 19 ffmpeg -nostdin -v error -threads 4 -i $SRC \
  -vf "trim=start_frame=14:end_frame=39,setpts=PTS-STARTPTS,scale=2560:1440:flags=lanczos" \
  -frames:v 25 -pix_fmt rgb24 -f rawvideo -y $OUT.part < /dev/null
echo "ffmpeg rc=$?"
SZ=$(stat -c %s $OUT.part)
if [ "$SZ" = "276480000" ]; then mv $OUT.part $OUT; echo "size OK $SZ"; else echo "size FAIL $SZ"; exit 1; fi
sha256sum $OUT
# sanity: 25 distinct frames (md5 per 11059200-byte frame), not flat
for i in $(seq 0 24); do dd if=$OUT bs=11059200 skip=$i count=1 status=none | md5sum | cut -c1-12; done | sort -u | wc -l | sed 's/^/distinct frames: /'
dd if=$OUT bs=11059200 skip=12 count=1 status=none | od -An -tu1 -w3 -v | awk '{s+=$1+$2+$3; n+=3} END {printf "frame 12 mean %.1f of 255\n", s/n}'
ls -la /data/ep01/ops4k/V1/stage/
sha256sum /data/ep01/ops4k/V1/stage/vae_v1_neg_alias.py
grep -c "NEGATIVE CONTROL" /data/ep01/ops4k/V1/stage/vae_v1_neg_alias.py
echo PREP_DONE
