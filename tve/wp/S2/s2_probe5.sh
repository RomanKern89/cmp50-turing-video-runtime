#!/bin/bash
# S2 probe 5 (read-only): device of FrameInterpolate output, intermediate device, ComfyUI cache flags.
set -u
C=/opt/ai/ComfyUI
f=$(grep -rln 'node_id="FrameInterpolate"\|"FrameInterpolate"' $C/comfy_extras $C/custom_nodes 2>/dev/null | head -n 3)
echo "files: $f"
for x in $f; do grep -n "intermediate_device\|\.cpu()\|\.to(\|output_device\|def execute\|torch.cat\|return io.NodeOutput" "$x" | head -n 30; done
grep -n "def intermediate_device" -A 6 $C/comfy/model_management.py | head -n 12
grep -n "cache-classic\|cache-lru\|cache-none\|cache-ram" $C/comfy/cli_args.py | head -n 8
echo PROBE5_END
