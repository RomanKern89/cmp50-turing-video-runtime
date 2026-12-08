#!/bin/bash
# K1+V1 CPU dry checks on the server (no GPU: CUDA_VISIBLE_DEVICES= ; nice 19, 4 threads)
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
PY=/data/ai-venv-cu130/bin/python
K=/data/ep01/ops4k/K1
date -u +%FT%TZ
md5sum /home/lmserver/tve4/tve.py /home/lmserver/tve4/tve_conv.cubin /home/lmserver/tve5/tve.py \
  /home/lmserver/tve5/tve_conv_v5.cubin /home/lmserver/tve5/tve_bench5.py $K/tve_fake.py $K/k1_cpu.py \
  /data/ep01/ops4k/V1/v1_ab.py
echo "== k1_cpu"
nice -n 19 $PY -B $K/k1_cpu.py /home/lmserver/tve5/tve.py > $K/k1_cpu_server.log 2>&1
echo "rc=$?"; tail -n 4 $K/k1_cpu_server.log
echo "== gate --cpu-dry"
TVE_FAKE=$K/tve_fake.py nice -n 19 $PY -B /home/lmserver/tve5/tve_bench5.py gate /home/lmserver/tve4 \
  /home/lmserver/tve5 $K/cubin --cpu-dry --reps 1 > $K/gate_dry_server.log 2>&1
echo "rc=$?"; grep -E "FAIL|K1_GATE" $K/gate_dry_server.log | tail -n 8
echo "== v1_ab DRY (V1 + v5 dir for C)"
cd /opt/ai/ComfyUI-dev
V1_AB_DRY=1 V1_AB_V5=/home/lmserver/tve5 CMP50_TVE=1 SEEDVR2_RESIDENT=1 SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904 \
  nice -n 19 $PY -B /data/ep01/ops4k/V1/v1_ab.py /opt/ai/ComfyUI-dev /data/ep01/ops4k/V1/stage \
  /data/ep01/ops4k/V1/data/shot040_src14_25f_2560x1440.rgb24 25 > /data/ep01/ops4k/V1/v1_ab_dry.log 2>&1
echo "rc=$?"; tail -n 8 /data/ep01/ops4k/V1/v1_ab_dry.log
date -u +%FT%TZ
echo K1_DRY_DONE
