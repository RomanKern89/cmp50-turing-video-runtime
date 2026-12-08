#!/bin/bash
grep -nE "encode\(|decode\(|reshape|px|frames|VAEEncodeTiled|VAEDecodeTiled|unload|free_memory" /home/lmserver/tve/prof0.py | head -40
echo ====
grep -nE "class VAEEncodeTiled|class VAEDecodeTiled" -A 22 /opt/ai/ComfyUI-dev/nodes.py | grep -nE "def (encode|decode)|class |return|encode_tiled|decode_tiled" | head -20
