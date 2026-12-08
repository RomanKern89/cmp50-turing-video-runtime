#!/bin/bash
grep -E "VFCMP|TELEMETRY|vfwin|SR4K 008|CHUNKS" /data/ep01/gpuwin/VF_20261208T182228Z.log | cut -c1-300
O=$(ls -d /data/ep01/ops4k/VF/win_*_g1_008 | tail -n 1); echo $O; ls -la $O $O/B/008
cat $O/negctl.txt
cat $O/B/008/win.json; echo; cat /data/ep01/sr4k/008/win.json; echo
ffprobe -v error -show_entries stream=codec_name,pix_fmt,width,height,nb_frames,color_space,color_transfer,color_primaries,color_range -of compact $O/B/008/sr.mov
ffprobe -v error -show_entries stream=codec_name,pix_fmt,width,height,nb_frames,color_space,color_transfer,color_primaries,color_range -of compact /data/ep01/sr4k/008/sr.mov
echo DONE_MARK
