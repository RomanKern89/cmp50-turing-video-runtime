date -u +%T
C=/opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing
ls -la --time-style=full-iso $C/__init__.py $C/prores_async.py 2>&1; md5sum $C/__init__.py
ps -eo pid,lstart,args | grep -E '[s]2_gate|[g]puwin|[d]evcomfy|[C]omfyUI-dev' | cut -c1-200
ls -t /data/ep01/gpuwin/ | head -5
ls -dt /data/ep01/ops4k/S2/gate_* /data/ep01/ops4k/S2/drygate_* | head -6
