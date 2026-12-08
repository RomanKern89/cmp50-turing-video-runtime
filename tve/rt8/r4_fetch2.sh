#!/bin/bash
# RT8: more read-only sources: SeedVR2 node, prod pipeline, chunk setting, attention selection, comfy options. No GPU.
C=/opt/ai/ComfyUI
D=/tmp/rt8src2
rm -rf $D; mkdir -p $D
cp $C/comfy_extras/nodes_seedvr.py $D/ 2>&1
cp /data/studio-video/bin/cmp50_video.py $D/ 2>&1
cp /home/lmserver/mf1207/sr4k.py $D/ 2>&1
cat /home/lmserver/mf1207/prod4k_chunk.txt > $D/prod4k_chunk.txt 2>&1
cp $C/comfy/ldm/modules/attention.py $D/attention_modules.py
cp $C/comfy/cli_args.py $C/comfy/options.py $D/ 2>&1
cp $C/comfy/memory_management.py $D/ 2>/dev/null
md5sum $C/comfy/ops.py $C/comfy/quant_ops.py $C/comfy/ldm/seedvr/model.py $C/comfy/ldm/seedvr/attention.py \
  $C/comfy_extras/nodes_seedvr.py /data/ai-venv-cu130/lib/python3.12/site-packages/comfy_kitchen/backends/cuda/__init__.py \
  /data/ai-venv-cu130/lib/python3.12/site-packages/comfy_kitchen/backends/cuda/_C.abi3.so \
  /data/ai-venv-cu130/lib/python3.12/site-packages/comfy_kitchen/tensor/int8.py > $D/md5.txt
grep -rn "_full_precision_mm *= *True\|comfy_force_cast_weights *= *True\|full_precision_mm=True" $C/comfy $C/comfy_extras $C/custom_nodes 2>/dev/null | grep -v "\.bak" | head -20 > $D/fpmm_grep.txt
# prod journal lines with progress/timing of sampling (latest shots), for chunk count and latent shape
journalctl -u comfyui@0 --since "-30min" --no-pager -o cat 2>/dev/null | tr '\r' '\n' | grep -E "SeedVR2|chunk|latent|it/s|s/it|frames|tokens" | tail -40 > $D/journal_g0.txt
ls /data/ai-venv-cu130/lib/python3.12/site-packages | grep -iE "^safetensors|^nvidia_ml|^pynvml|^cupy|^cuda" > $D/pkgs.txt
ls /data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib 2>/dev/null | grep -i cublas >> $D/pkgs.txt
tar czf /tmp/rt8src2.tgz -C /tmp rt8src2
echo FETCH2_DONE
