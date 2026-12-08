#!/bin/bash
# V1 staging + CPU checks (as root via lm.py sudo: the venv python is root-only; no GPU; writes only /data/ep01/ops4k/V1).
#   stage/vae_a.py   = copy of the prod vae.py (must be sha256 ca1f7fdb...)
#   stage/vae_v1.py  = tve_patch.py --in vae_a.py (must be sha256 139ab4ea..., the same as built on the PC)
#   stage/tve_rt.py + tve_conv.cubin = copies of the prod runtime (a4eaafb1... / 8df0d9b1...)
# then v1_cpu.py in the ComfyUI venv with CUDA_VISIBLE_DEVICES= (comfy imported read-only from the prod tree, -B).
set -u
V=/data/ep01/ops4k/V1
S=$V/stage
P=/opt/ai/ComfyUI/comfy/ldm/seedvr
PY=/data/ai-venv-cu130/bin/python
mkdir -p $S
want() {  # file sha256
  got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" = "$2" ]; then echo "sha OK   $1"; else echo "sha FAIL $1 got $got want $2"; FAILED=1; fi
}
FAILED=0
cp -p $P/vae.py $S/vae_a.py
cp -p $P/tve_rt.py $S/tve_rt.py
cp -p $P/tve_conv.cubin $S/tve_conv.cubin
want $S/vae_a.py ca1f7fdb1c843b33877977b11dc33f8af0b2f6268f07e2e7d88803a5d5949ae8
want $S/tve_rt.py a4eaafb1aeca4fae2ce69fbdd247d9e36b1ebd9e423f582c0b3eab4c5db212bf
want $S/tve_conv.cubin 8df0d9b1e9ffe434dff8ba23874c613c49be0925c07a88cc6eef5e5b3d2f5c37
$PY -B $V/tve_patch.py --in $S/vae_a.py --out $S/vae_v1.py
want $S/vae_v1.py 139ab4ead47a1e4525286710c815f0e87e7a0476b457cc0c6916099a4de09d3a
$PY -B $V/tve_patch.py --in $S/vae_a.py --out $S/vae_base_check.py --base-only
want $S/vae_base_check.py ca1f7fdb1c843b33877977b11dc33f8af0b2f6268f07e2e7d88803a5d5949ae8
$PY -B -m py_compile $S/vae_v1.py && echo "py_compile vae_v1 OK"
rm -rf $S/__pycache__
if [ $FAILED != 0 ]; then echo "STAGE FAIL"; exit 1; fi
echo "== CPU checks"
cd $V
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
  LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib \
  nice -n 19 timeout 300 $PY -B $V/v1_cpu.py /opt/ai/ComfyUI $S/vae_a.py $S/vae_v1.py $S/tve_rt.py > $V/v1_cpu.log 2>&1 < /dev/null
echo "v1_cpu rc=$?" >> $V/v1_cpu.log
grep -vE "Warning|warn\(" $V/v1_cpu.log | tail -n 60
ls -la /opt/ai/ComfyUI/comfy/ldm/seedvr/ | grep -c pycache
find /opt/ai/ComfyUI -newer $S/vae_v1.py -name "*.pyc" 2>/dev/null | head -5
chown -R lmserver:lmserver $V
echo STAGE_DONE
