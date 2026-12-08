#!/bin/bash
sed -n 1,12p /opt/ai/ComfyUI/extra_model_paths.yaml
f=$(find /data/ai-models /data/models -maxdepth 3 -name 'seedvr2_ema_vae_fp16.safetensors' 2>/dev/null | head -1)
echo "FILE=$f"
[ -n "$f" ] && nice -n 19 python3 /data/ep01/ops4k/K1/k1_vaehdr.py "$f"
true
