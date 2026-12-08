#!/bin/bash
# W0: create /opt/ai/ComfyUI-dev from the prod tree (low CPU/IO priority), then show it and prove prod was not changed.
echo "prod tree before: $(find /opt/ai/ComfyUI -xdev -newer /home/lmserver/mf1207/ops4k/gpuwin.sh -not -path '/opt/ai/ComfyUI/temp*' -not -path '/opt/ai/ComfyUI/input*' -not -path '/opt/ai/ComfyUI/output*' | wc -l) entries newer than gpuwin.sh (excl. temp/input/output)"
md5sum /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI/main.py
nice -n 10 ionice -c3 /home/lmserver/mf1207/ops4k/devcomfy.sh sync
echo "sync rc=$?"
ls -la /opt/ai/ComfyUI-dev | head -n 50
echo "prod tree after: $(find /opt/ai/ComfyUI -xdev -newer /home/lmserver/mf1207/ops4k/gpuwin.sh -not -path '/opt/ai/ComfyUI/temp*' -not -path '/opt/ai/ComfyUI/input*' -not -path '/opt/ai/ComfyUI/output*' | wc -l) entries newer than gpuwin.sh (excl. temp/input/output)"
md5sum /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI/main.py
df -h /
