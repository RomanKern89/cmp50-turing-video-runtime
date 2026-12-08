#!/bin/bash
O=/data/ep01/ops4k/VF/win_20261208T182251Z_g1_008
OMP_NUM_THREADS=2 nice -n 19 /data/ai-venv-cu130/bin/python /home/lmserver/mf1207/ops4k/vf/vfdiff.py /data/ep01/sr4k/008/sr.mov $O/B/008/sr.mov 2>&1 | tee $O/diff_B_vs_prod.txt
echo "-- control: prod 008 vs itself"
OMP_NUM_THREADS=2 nice -n 19 /data/ai-venv-cu130/bin/python /home/lmserver/mf1207/ops4k/vf/vfdiff.py /data/ep01/sr4k/008/sr.mov /data/ep01/sr4k/008/sr.mov 2>&1 | tail -n 1
echo DONE_MARK
