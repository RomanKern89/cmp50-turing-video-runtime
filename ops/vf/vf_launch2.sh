#!/bin/bash
V=/home/lmserver/mf1207/ops4k/vf
chmod 755 $V/vf_win2.sh $V/vf_stress.py
CUDA_VISIBLE_DEVICES= /data/ai-venv-cu130/bin/python -c "import ast,sys;ast.parse(open('$V/vf_stress.py').read());print('ast ok')"
/home/lmserver/mf1207/ops4k/gpuwin.sh --bg 1 14 VF2 -- $V/vf_win2.sh 1 008 2010 240 /data/ep01/ops4k/VF/win_20261208T182251Z_g1_008
echo "launch rc=$?"
sleep 2; tail -n 3 $(ls -t /data/ep01/gpuwin/VF2_*.log | head -n 1)
