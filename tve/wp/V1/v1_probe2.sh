#!/bin/bash
# V1 probe 2 (read only): how comfy.sd reaches the seedvr vae module; where shot 040 frames live.
C=/opt/ai/ComfyUI
echo "== seedvr references outside the vae module"
grep -rn "seedvr" $C/comfy/sd.py | head -40
grep -rln "ldm.seedvr.vae\|seedvr import vae\|from comfy.ldm.seedvr" $C/comfy $C/comfy_extras $C/nodes.py $C/custom_nodes 2>/dev/null | grep -v __pycache__
echo "== imports of the vae module elsewhere"
grep -rn "seedvr.vae\b\|seedvr\.vae\.\|from comfy.ldm.seedvr.vae import\|from comfy.ldm.seedvr import" $C/comfy $C/comfy_extras $C/nodes.py 2>/dev/null | grep -v "__pycache__\|^$C/comfy/ldm/seedvr/vae.py" | head -30
echo "== cudnn benchmark / deterministic settings"
grep -rn "cudnn.benchmark\|use_deterministic\|cudnn.deterministic" $C/comfy/*.py $C/main.py 2>/dev/null | head
echo "== shot 040 files"
ls -la /data/ep01/vrt 2>&1 | head -30
for d in /data/ep01/vrt/*/040 /data/ep01/sr4k/040 /data/ep01/wan/040 /data/ep01/cut; do ls -la $d 2>/dev/null | head -12; done
ls /data/ep01/cut | grep 040
ls -la /data/ep01/sr4k | head -20
echo "== sr4k.py input handling"
grep -n "SHIFT\|LEN\|src\|mov\|mp4\|def \|load" /home/lmserver/mf1207/sr4k.py | head -60
echo PROBE2_DONE
