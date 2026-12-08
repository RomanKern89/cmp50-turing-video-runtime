#!/bin/bash
# RT6: extract upsampler weights on the CPU (nice 19, 4 threads, no GPU visible)
set -u
D=/data/ep01/ops4k/RT6
cd $D || exit 1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nice -n 19 /data/ai-venv-cu130/bin/python $D/extract_up.py /data/ai-models/hf/03_seedvr2/vae/seedvr2_ema_vae_fp16.safetensors $D > $D/extract.log 2>&1
echo "RC=$?"
grep -vE "Warning|warn\(" $D/extract.log | tail -n 30
chown -R lmserver: $D
ls -la $D
md5sum $D/up_weights.safetensors
