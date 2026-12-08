#!/bin/bash
# RT8: header summary of the 7B int8 file (CPU only, reads ~header + small comfy_quant blobs)
D=/tmp/rt8
mkdir -p $D
cp /tmp/rt8_r3_header.py $D/r3_header.py
CUDA_VISIBLE_DEVICES= nice -n 19 python3 $D/r3_header.py /data/ai-models/hf/03_seedvr2/diffusion_models/seedvr2_7b_int8_convrot.safetensors > $D/r3_header.out 2>&1
echo "RC=$?"
wc -l $D/r3_header.out
