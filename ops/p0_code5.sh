#!/bin/bash
# P0: the ProRes branch of VideoFromComponents.save_to (read-only)
F=/opt/ai/ComfyUI/comfy_api/latest/_input_impl/video_types.py
grep -n "def save_to\|class VideoFromComponents\|class VideoFromFile" $F | head -n 20
L=$(grep -n "class VideoFromComponents" $F | head -n 1 | cut -d: -f1)
S=$(awk -v l=$L 'NR>l && /def save_to/ {print NR; exit}' $F)
echo "VideoFromComponents at $L, save_to at $S"
sed -n "${S},$((S+170))p" $F | grep -n "prores\|pix_fmt\|profile\|thread\|options\|add_stream\|to_ndarray\|from_ndarray\|VideoFrame\|for \|clamp\|255\|65535\|rgb48\|color\|encode\|cpu()\|numpy\|float\|half\|dtype" | head -n 70
