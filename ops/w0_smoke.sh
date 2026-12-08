#!/bin/bash
# W0 smoke-window command: runs INSIDE the gpuwin unit for card N (gpuwin.sh N 5 W0 -- w0_smoke.sh N).
# dev ComfyUI on card N, one 9-frame SR4K of shot 040 through it (sr4k.py GPU 2 = :8190 and /data/comfy-out/2,
# output root /data/ep01/devsr), dev stopped before the window closes. Exit 0 only if both the run and the stop succeeded.
N=${1:?card}
D=/home/lmserver/mf1207/ops4k
echo "SMOKE start $(date -u +%T) card=$N CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-}] wid=${GPUWIN_WID:-?}"
mkdir -p /data/ep01/devsr
"$D/devcomfy.sh" "$N" start && SR4K_ROOT=/data/ep01/devsr SR4K_LEN=9 python3 /home/lmserver/mf1207/sr4k.py 2 7b 1024 040
RC=$?
"$D/devcomfy.sh" "$N" stop
STOPRC=$?
echo "SMOKE end $(date -u +%T) rc=$RC stop_rc=$STOPRC"
[ "$RC" = 0 ] && [ "$STOPRC" = 0 ]
