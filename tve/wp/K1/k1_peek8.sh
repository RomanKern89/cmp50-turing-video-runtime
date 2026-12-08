#!/bin/bash
grep -nE "sr4k|tile|1024|full" /home/lmserver/mf1207/prod4k.sh | head -12
grep -rn "BYTEDANCE_SLICING_SAMPLE_MIN *=" /opt/ai/ComfyUI/comfy/ldm/seedvr/*.py | head -3
ls -t /home/lmserver/mf1207/*.log 2>/dev/null | head -3
for f in $(ls -t /home/lmserver/mf1207/*.log 2>/dev/null | head -3); do grep -h "SR4K" $f | tail -2; done
true
