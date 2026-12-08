#!/bin/bash
# Install the TVE v4 runtime (tve.py with variant "e" default + v4 cubin with all four kernels) into ComfyUI's SeedVR2
# dir as tve_rt.py / tve_conv.cubin. The vae.py patch (env-gated CMP50_TVE=1) stays as installed by tve_patch.py.
# Backups: tve_rt.py.bak-v3-<stamp>, tve_conv.cubin.bak-v3-<stamp>. Run as root via lm.py sudo, never during a GPU unit.
set -e
D=/opt/ai/ComfyUI/comfy/ldm/seedvr
S=/home/lmserver/tve4
grep -q "CMP50 TVE" $D/vae.py || { echo "vae.py has no TVE patch"; exit 1; }
for u in ep01-wan ep01-tvegraph tve-session2 ep01-vaert; do
  if systemctl is-active --quiet $u; then echo "unit $u active, refusing"; exit 1; fi
done
/data/ai-venv-cu130/bin/python -c "import ast;ast.parse(open('$S/tve.py').read())"
grep -q 'TVE_VARIANT", "e"' $S/tve.py || { echo "tve4/tve.py default is not e"; exit 1; }
/usr/local/cuda-12.8/bin/cuobjdump -symbols $S/tve_conv.cubin | grep -c "tve_conv3x3" | sed 's/^/kernels in cubin: /'
stamp=$(date +%Y%m%d-%H%M%S)
cp -p $D/tve_rt.py $D/tve_rt.py.bak-v3-$stamp
cp -p $D/tve_conv.cubin $D/tve_conv.cubin.bak-v3-$stamp
cp $S/tve.py $D/tve_rt.py.new && mv $D/tve_rt.py.new $D/tve_rt.py
cp $S/tve_conv.cubin $D/tve_conv.cubin.new && mv $D/tve_conv.cubin.new $D/tve_conv.cubin
cmp $S/tve.py $D/tve_rt.py && cmp $S/tve_conv.cubin $D/tve_conv.cubin && echo "INSTALLED v4 (backup suffix bak-v3-$stamp)"
md5sum $D/tve_rt.py $D/tve_conv.cubin
