#!/bin/bash
sha256sum /data/ep01/ops4k/V1/stage/vae_a.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py 2>/dev/null | cut -c1-80
grep -nE "tile|argparse|add_argument" /home/lmserver/mf1207/sr4k.py | head -20
grep -nE "sr4k|--tile|tile" /data/ep01/M/prod4k.sh 2>/dev/null | head -10
grep -n "def slicing_decode\|def slicing_encode\|slicing_sample_min_size\|slicing_latent_min_size\|def encode\b\|def decode\b" /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py | head -20
