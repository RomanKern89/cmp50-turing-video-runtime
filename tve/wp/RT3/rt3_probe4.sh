#!/bin/bash
# RT3 probe 4 (read only): VAE dtype as logged by the workers, TVE output dtype in the live vae.py, test frame sources.
echo "== VAE / model load lines in the worker journals (last 4 each)"
for u in comfyui@0 comfyui@1; do
  echo "-- $u"
  journalctl -u $u --since "2026-12-08 00:00" --no-pager 2>/dev/null | grep -iE "VAE load device|model weight dtype|Using .* attention" | tail -n 4
done
echo "== TVE decode output dtype hints in the live vae.py"
grep -n "def slicing_decode\|def _decode\|def decode_tiled\|def encode_tiled\|\.float()\|to(dtype=" /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py | head -n 40
echo "== tve module location"
ls -la /opt/ai/ComfyUI/comfy/ldm/seedvr/ 2>&1 | head -n 20
python3 - <<'EOF' 2>&1 | head -n 20
import glob, os
for p in sorted(glob.glob('/data/ep01/**/040*', recursive=True))[:20]:
    print(p, os.path.getsize(p) if os.path.isfile(p) else 'dir')
EOF
echo "== shot sources dir"
ls /data/ep01 2>&1 | head -n 30
echo PROBE4_DONE
