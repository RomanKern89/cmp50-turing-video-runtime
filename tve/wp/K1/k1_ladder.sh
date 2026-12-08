#!/bin/bash
# K1 ablation ladder R0-R5 (+ the real v4 / v5c / v5-K2 kernels on the same shapes) - AFTER the EP01 run only.
# usage (root):  /data/ep01/ops4k/K1/k1_ladder.sh N [--take]
#   N       card 0|1 (this script sets CUDA_VISIBLE_DEVICES=N for its python only)
#   --take  run `studio-cards take` first and `studio-cards release` at exit (both cards; use it when nobody else holds
#           them). Without --take the caller must already have taken the cards (media mode).
# Refuses while ep01-prod4k is active, while SRBMiner-MULTI or llama-server runs, or when card N has > 1536 MiB used.
# ~1-2 min (2 shapes x 11 kernels x 3 repeats). Log /data/ep01/ops4k/K1/ladder_<TS>.log, ends K1_LADDER ALL_PASS/SOME_FAIL.
# Gates (tve_bench5.py ladder): R5 (= the real kernel's instruction mix) within +-5 % of the real v4 "e" kernel, and in
# the 46.8-68.2 TF band; the other rungs are measurements (where the time goes), not gates.
set -u
N=${1:?usage: k1_ladder.sh N [--take]}
[[ "$N" =~ ^[01]$ ]] || { echo "card must be 0 or 1"; exit 10; }
TAKE=0
[ "${2:-}" = --take ] && TAKE=1
K=/data/ep01/ops4k/K1
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$K/ladder_$TS.log
exec > >(tee -a "$LOG") 2>&1
echo "K1 ladder $TS card $N take=$TAKE"
if systemctl is-active --quiet ep01-prod4k; then echo "refuse: ep01-prod4k is active (ladder only after the run)"; exit 3; fi
if [ $TAKE = 1 ]; then
  trap 'echo "release: $(studio-cards release 2>&1 | tail -n 1)"' EXIT
  studio-cards take 2>&1 | tail -n 2
fi
pgrep -x SRBMiner-MULTI >/dev/null && { echo "refuse: miner running (cards not taken)"; exit 3; }
pgrep -x llama-server >/dev/null && { echo "refuse: llama-server running (cards not taken)"; exit 3; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$N" | tr -d ' ')
[ "${USED:-99999}" -le 1536 ] || { echo "refuse: card $N has $USED MiB used"; exit 3; }
nvidia-smi --query-gpu=index,name,memory.used,clocks.sm,power.draw,power.limit --format=csv,noheader -i "$N"
md5sum /home/lmserver/tve4/tve.py /home/lmserver/tve5/tve.py /home/lmserver/tve5/tve_bench5.py /home/lmserver/tve5/tve_ladder.cubin
export CUDA_VISIBLE_DEVICES=$N PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset TVE_K2_CACHE_MB TVE_K2_R1_GAIN TVE_FAKE
rc=0
timeout -k 10 300 /data/ai-venv-cu130/bin/python -B /home/lmserver/tve5/tve_bench5.py ladder /home/lmserver/tve4 \
  /home/lmserver/tve5 /home/lmserver/tve5/tve_ladder.cubin --reps 3 || rc=$?
nvidia-smi --query-gpu=index,clocks.sm,power.draw,clocks_event_reasons.sw_power_cap --format=csv,noheader -i "$N"
echo "K1 ladder rc=$rc log $LOG"
exit $rc
