#!/bin/bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
cd /data/ep01/ops4k/K1
md5sum k1_hostcost.py k1_hostcost_neg.py /home/lmserver/tve5/tve.py
nice -n 19 /data/ai-venv-cu130/bin/python -B k1_hostcost_neg.py /home/lmserver/tve4/tve.py /home/lmserver/tve5/tve.py > hostcost_neg_server.out 2>&1
echo "rc=$?"; grep -E "^PASS|^FAIL|HOSTCOST_NEG" hostcost_neg_server.out
