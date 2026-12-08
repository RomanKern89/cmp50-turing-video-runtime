#!/bin/bash
# P0: how SaveVideo writes ProRes (read-only)
C=/opt/ai/ComfyUI
grep -rn "prores" $C/comfy_api $C/comfy_extras/nodes_video.py 2>/dev/null | grep -v '\.pyc' | head -n 30
F=$(grep -rln "def save_to" $C/comfy_api | head -n 1)
echo "--- save_to in $F"
grep -n "def save_to\|add_stream\|pix_fmt\|thread\|options\|profile\|codec_context\|to_ndarray\|from_ndarray\|VideoFrame\|for i, frame\|clamp\|\* 255\|65535\|rgb48\|color" $F | head -n 60
nproc
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Socket'
