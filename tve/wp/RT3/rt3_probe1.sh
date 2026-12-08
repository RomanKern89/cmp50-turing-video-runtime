#!/bin/bash
# RT3 probe 1 (read only): where the prod SR graph nodes live, versions, and copies of the sources for the fact table.
R=/opt/ai/ComfyUI
O=/data/ep01/ops4k/RT3
mkdir -p $O/ref
echo "== node class locations"
grep -rn --include=*.py -E "class (ImageScaleBy|VAEEncodeTiled|VAEDecodeTiled|SeedVR2Preprocess|SeedVR2PostProcessing|FrameInterpolate|FrameInterpolationModelLoader|LoadVideo|GetVideoComponents|ImageFromBatch|CreateVideo|SaveVideo|SeedVR2TemporalMerge|SeedVR2TemporalChunk)\b" $R/nodes.py $R/comfy_extras $R/custom_nodes 2>/dev/null | grep -v "/\.git/" | head -40
echo "== def lanczos / common_upscale / intermediate_device"
grep -n "def lanczos\|def common_upscale\|def bislerp" $R/comfy/utils.py
grep -n "def intermediate_device\|def intermediate_dtype\|def vae_offload_device\|def vae_device\|def vae_dtype" $R/comfy/model_management.py
echo "== sd.py VAE encode/decode tiled"
grep -n "def decode_tiled\|def encode_tiled\|def decode(\|def encode(\|comfy_has_chunked_io\|intermediate_device\|def decode_tiled_\|def encode_tiled_\|def process_output\|def process_input" $R/comfy/sd.py | head -60
echo "== versions"
/data/ai-venv-cu130/bin/python -c "import PIL, numpy, torch; print('PIL', PIL.__version__, 'numpy', numpy.__version__, 'torch', torch.__version__, torch.version.cuda)" 2>&1
echo "== md5 of live files"
md5sum $R/nodes.py $R/comfy/utils.py $R/comfy/sd.py $R/comfy/model_management.py $R/comfy/ldm/seedvr/vae.py $R/comfy_extras/nodes_seedvr.py 2>&1
md5sum /data/studio-video/bin/cmp50_video.py /home/lmserver/mf1207/sr4k.py /home/lmserver/mf1207/prod4k.sh 2>&1
echo "== copies"
for f in nodes.py comfy/utils.py comfy/sd.py comfy/model_management.py comfy_extras/nodes_seedvr.py comfy/ldm/seedvr/vae.py; do
  b=$(echo $f | tr '/' '__')
  cp $R/$f $O/ref/$b
done
ls -la $O/ref
echo PROBE1_DONE
