#!/bin/bash
# V1 re-check by k1v1-kernel (CPU only, no GPU, writes only /data/ep01/ops4k/V1/recheck_*): staged files unchanged,
# the transform still gives the staged vae_v1.py, v1_cpu.py still green against the dev tree (= prod files).
set -u
V=/data/ep01/ops4k/V1
S=$V/stage
PY=/data/ai-venv-cu130/bin/python
R=$V/recheck_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$R"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=4
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
md5sum $V/tve_patch.py $V/v1_cpu.py $V/tve_stress.py $V/v1_ab.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py \
  /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py $S/vae_a.py
sha256sum $S/vae_a.py $S/vae_v1.py $S/vae_v1_neg_alias.py $S/tve_rt.py $S/tve_conv.cubin
"$PY" -B $V/tve_patch.py --in $S/vae_a.py --out "$R/vae_v1_again.py"
sha256sum "$R/vae_v1_again.py"
cmp "$R/vae_v1_again.py" $S/vae_v1.py && echo "transform reproducible: identical to stage/vae_v1.py"
cd "$R"
nice -n 19 timeout 300 "$PY" -B $V/v1_cpu.py /opt/ai/ComfyUI-dev $S/vae_a.py $S/vae_v1.py $S/tve_rt.py > "$R/v1_cpu.log" 2>&1 < /dev/null
echo "v1_cpu rc=$?"
grep -E "PASS|FAIL|V1_CPU" "$R/v1_cpu.log" | tail -n 4
grep -cE "  PASS  " "$R/v1_cpu.log"
chown -R lmserver:lmserver "$R"
echo RECHECK_DONE
