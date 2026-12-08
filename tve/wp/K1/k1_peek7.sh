#!/bin/bash
systemctl cat ep01-prod4k 2>/dev/null | grep -E "ExecStart|WorkingDir" | head -5
ls /data/ep01/M/ 2>/dev/null | head -20
journalctl -u ep01-prod4k --no-pager -o cat 2>/dev/null | grep -E "SR4K|tile" | tail -5
sed -n 1355,1470p /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py | grep -nE "BYTEDANCE_SLICING_SAMPLE_MIN|split_size|z_slices|x_slices|def |self.slicing" | head -30
grep -n "^BYTEDANCE_SLICING_SAMPLE_MIN\|^BYTEDANCE_VAE_TEMPORAL_DOWNSAMPLE" /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py
