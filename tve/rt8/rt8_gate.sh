#!/bin/bash
# RT8 GPU window entry. Run ONLY by the main agent through the window controller:
#   /data/ep01/ops4k/... gpuwin.sh --bg N 5 RT8 -- /data/ep01/ops4k/RT8/rt8_gate.sh
# One card (CUDA_VISIBLE_DEVICES=N from gpuwin), expected ~2 min, hard limit 280 s here (window RuntimeMaxSec 300).
# Touches nothing outside /data/ep01/ops4k/RT8; no V/F, no services; no bytecode into /opt/ai/ComfyUI.
set -u
set -o pipefail
D=/data/ep01/ops4k/RT8
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$D/run_$TS
mkdir -p "$OUT" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1 RT8_OUT=$OUT OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
echo "RT8 gate start $TS card=${GPUWIN_CARD:-?} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} out=$OUT"
case "${CUDA_VISIBLE_DEVICES-}" in
  0|1) ;;
  *) echo "RT8 refuse: CUDA_VISIBLE_DEVICES must be exactly 0 or 1 (got '${CUDA_VISIBLE_DEVICES-unset}')"; exit 10 ;;
esac
md5sum "$D/rt8_bench.py" "$D/rt8_peak.cubin" | sed 's/^/RT8 md5 /'
touch "$OUT/.start"
SMIQ=index,uuid,memory.used,clocks.sm,clocks.mem,power.draw,power.limit,clocks_event_reasons.sw_power_cap,temperature.gpu,utilization.gpu
nvidia-smi -i "${GPUWIN_CARD:-$CUDA_VISIBLE_DEVICES}" --query-gpu=$SMIQ --format=csv,noheader 2>&1 | sed 's/^/RT8 smi before /'
cd "$D" || exit 1
timeout -k 10 280 /data/ai-venv-cu130/bin/python "$D/rt8_bench.py" --budget 250 < /dev/null 2>&1 | tee "$OUT/bench.log"
RC=${PIPESTATUS[0]}
nvidia-smi -i "${GPUWIN_CARD:-$CUDA_VISIBLE_DEVICES}" --query-gpu=$SMIQ --format=csv,noheader 2>&1 | sed 's/^/RT8 smi after /'
NEWER=$(find /opt/ai/ComfyUI -newer "$OUT/.start" -type f 2>/dev/null | head -3)
[ -n "$NEWER" ] && echo "RT8 WARNING files newer than start in prod tree: $NEWER"
chown -R lmserver:lmserver "$D"
echo "RT8 gate end rc=$RC (0 ok | 2 phase error | 3 budget | 4 gate FAIL | 124 timeout) out=$OUT"
exit "$RC"
