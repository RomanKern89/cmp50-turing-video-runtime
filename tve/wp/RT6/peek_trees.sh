#!/bin/bash
# RT6: read-only look at the seedvr package of the prod and dev trees (no changes)
for t in /opt/ai/ComfyUI /opt/ai/ComfyUI-dev; do
  echo "== $t"; ls -la $t/comfy/ldm/seedvr/ | head -20
  md5sum $t/comfy/ldm/seedvr/vae.py $t/comfy/ldm/seedvr/tve_rt.py 2>&1
  grep -n "environ\|cubin" $t/comfy/ldm/seedvr/tve_rt.py 2>/dev/null | head -8
done
echo "== pyc newer than 18:00Z in prod tree:"
touch -d "2026-12-08 18:00:00 UTC" /tmp/rt6_ref_ts
find /opt/ai/ComfyUI -name '*.pyc' -newer /tmp/rt6_ref_ts 2>/dev/null | head -20
find /opt/ai/ComfyUI -name '*.pyc' -newer /tmp/rt6_ref_ts 2>/dev/null | wc -l
rm -f /tmp/rt6_ref_ts
systemctl show -p User comfyui@0 2>/dev/null; ps -o user,pid,lstart,cmd -C python3 2>/dev/null | grep -i comfy | head -4
