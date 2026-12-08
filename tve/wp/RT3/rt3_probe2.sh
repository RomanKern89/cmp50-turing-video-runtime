#!/bin/bash
# RT3 probe 2 (read only): more node sources for the fact table; RIFE model code; env of the prod workers.
R=/opt/ai/ComfyUI
O=/data/ep01/ops4k/RT3/ref
for f in comfy_extras/nodes_frame_interpolation.py comfy_extras/nodes_video.py comfy_extras/nodes_images.py \
         comfy_api/latest/_input_impl/video_types.py comfy_api/latest/_util/video_types.py; do
  if [ -f $R/$f ]; then b=$(echo $f | tr '/' '_'); cp $R/$f $O/$b; md5sum $R/$f; else echo "missing $f"; fi
done
echo "== RIFE model code location"
grep -n "^from\|^import" $R/comfy_extras/nodes_frame_interpolation.py | head -20
grep -rln "class IFNet\|def rife\|RIFE" $R/comfy $R/comfy_extras 2>/dev/null | head -10
echo "== worker env (no secrets expected; only names we need)"
for u in comfyui@0 comfyui@1; do
  P=$(systemctl show -p MainPID --value $u)
  echo "-- $u pid $P"
  tr '\0' '\n' < /proc/$P/environ 2>/dev/null | grep -E "^(SEEDVR2_|CMP50_|PYTORCH_|CUDA_VISIBLE)" | sort
  tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null; echo
done
echo "== prod chunk / log tail"
cat /home/lmserver/mf1207/prod4k_chunk.txt 2>/dev/null
tail -n 6 /data/ep01/prod4k.log
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw,clocks.sm --format=csv
echo PROBE2_DONE
