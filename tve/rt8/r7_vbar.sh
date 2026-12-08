#!/bin/bash
# RT8 read-only: how weights above the vbar watermark are cast per forward (stream / sync) and what sets the watermark.
C=/opt/ai/ComfyUI
echo "== ops.py 125-260"
sed -n 125,260p $C/comfy/ops.py
echo "== model_vbar.py"
sed -n 1,200p /data/ai-venv-cu130/lib/python3.12/site-packages/comfy_aimdo/model_vbar.py
echo "== offload stream / prefetch in ops.py"
grep -n "offload_stream\|prefetch\|non_blocking\|wait_stream\|record_stream\|get_offload_stream" $C/comfy/ops.py | head -40
echo "== DEFAULT_AIMDO / watermark / reserve in model_management"
grep -n "AIMDO\|watermark\|EXTRA_RESERVED\|def pinned_hostbuf_size\|def get_offload_stream\|NUM_STREAMS" $C/comfy/model_management.py | head -30
echo R7_DONE
