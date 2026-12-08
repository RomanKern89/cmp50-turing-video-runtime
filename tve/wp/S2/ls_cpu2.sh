#!/bin/bash
find /data/ep01/ops4k/S2/cpu2 -maxdepth 4 -type f -printf '%p %s\n' | grep -v '\.png' | head -40
ffmpeg -version | head -n 1
ls /home/lmserver/mf1207/ops4k/passive_prof.py /home/lmserver/mf1207/prod4k_chunk.txt && cat /home/lmserver/mf1207/prod4k_chunk.txt
python3 -c "import json;print(json.load(open('/data/ep01/edit_plan.json'))['040'])"
md5sum /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__init__.py /opt/ai/ComfyUI/custom_nodes/cmp50_turing/__init__.py
ls /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/ /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__pycache__ | head -30
