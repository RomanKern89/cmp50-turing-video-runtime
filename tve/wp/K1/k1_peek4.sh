#!/bin/bash
grep -nE "1280|720|2560|1440|3840|2160|scale|width|height" /home/lmserver/mf1207/sr4k.py | head -20
echo ====
grep -n "def tiled_scale_multidim" -A 40 /opt/ai/ComfyUI-dev/comfy/utils.py | grep -nE "def |range|pos =|l = |min\(|max\(" | head -20
echo ====
grep -n "def decode_tiled\b\|def decode_tiled_3d\|def encode_tiled_3d\|def encode_tiled\b" -A 14 /opt/ai/ComfyUI-dev/comfy/sd.py | grep -nE "def |tiled_scale_multidim|tile_x|tile_t|downscale|upscale_ratio|overlap" | head -30
