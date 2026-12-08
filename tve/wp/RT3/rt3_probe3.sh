#!/bin/bash
# RT3 probe 3 (read only): LAB colour fix, RIFE model, SeedVR2 constants; copies into the RT3 ref dir.
R=/opt/ai/ComfyUI
O=/data/ep01/ops4k/RT3/ref
for f in comfy/ldm/seedvr/color_fix.py comfy/ldm/seedvr/constants.py comfy_extras/frame_interpolation_models/ifnet.py; do
  if [ -f $R/$f ]; then b=$(echo $f | tr '/' '_'); cp $R/$f $O/$b; md5sum $R/$f; else echo "missing $f"; fi
done
echo "== process_output in sd.py"
grep -n "process_output = \|self.process_output=" $R/comfy/sd.py | head
echo "== custom node cmp50_turing on server"
ls -la $R/custom_nodes/ 2>&1 | head -30
ls -la $R/custom_nodes/cmp50_turing 2>&1 | head -30
md5sum $R/custom_nodes/cmp50_turing/*.py 2>/dev/null
echo "== torch threads in a worker (from py-spy? no: from /proc status Threads)"
for u in comfyui@0 comfyui@1; do P=$(systemctl show -p MainPID --value $u); grep -E "Threads|VmRSS" /proc/$P/status; done
nproc; lscpu | grep -E "Model name|Socket|Core|Thread" | head -6
free -g | head -3
echo PROBE3_DONE
