#!/bin/bash
# CPU only (no GPU): host cost per TVE call v4 vs v5, nice 19, one thread
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
PY=/data/ai-venv-cu130/bin/python
K=/data/ep01/ops4k/K1
date -u +%FT%TZ; lscpu | grep -E "Model name|MHz" | head -3
md5sum /home/lmserver/tve4/tve.py /home/lmserver/tve5/tve.py $K/k1_hostcost.py $K/k1_hostcost_abl.py
cd $K
nice -n 19 $PY -B k1_hostcost.py /home/lmserver/tve4/tve.py /home/lmserver/tve5/tve.py 5000 > hostcost_server.out 2>&1
echo "rc=$?"; cat hostcost_server.out
ABL_CALLS=5000 nice -n 19 $PY -B k1_hostcost_abl.py /home/lmserver/tve4/tve.py /home/lmserver/tve5/tve.py > hostcost_abl_server.out 2>&1
echo "rc=$?"; grep -E "ABL|Error" hostcost_abl_server.out
date -u +%FT%TZ
