#!/bin/bash
# Unit script (root), unit tve-session2. Waits for ep01-tvegraph (never alongside a queued unit, ERR-143825), then:
#   take cards (studio, video V/F) + deadman re-arm, ComfyUI stopped (both GPUs free), miner must be off
#   GPU0: v4 kernel variants gate + speed (tve4/tve_bench4.py), then VAE-only base at tile 1536 (no TVE)
#   GPU1: VAE-only (prof0 resident, 25 frames 1440p): A/B cuDNN vs TVE in one process at tile 1024 (times x2, PSNR),
#         then TVE at tiles 1536, 2048, full (memory + time)
#   ComfyUI started again, release (cards back to mining). Log /home/lmserver/tve/session2.log
L=/home/lmserver/tve/session2.log
T=/home/lmserver/tve
T4=/home/lmserver/tve4
PY=/data/ai-venv-cu130/bin/python
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
log() { echo "$(date -u +%T) $*" >> $L; }
log "wait for ep01-tvegraph"
while systemctl is-active --quiet ep01-tvegraph; do sleep 20; done
log "tvegraph done: $(tail -1 /data/ep01/tve_graph.log)"
for u in ep01-wan ep01-vaert ep01-srphase3; do
  if systemctl is-active --quiet $u; then log "unit $u active, abort"; exit 1; fi
done
/usr/local/sbin/studio-cards take >> $L 2>&1
( while true; do sleep 600; systemctl stop studio-deadman.timer >/dev/null 2>&1
    systemctl reset-failed studio-deadman.timer studio-deadman.service >/dev/null 2>&1
    systemd-run --quiet --unit=studio-deadman --on-active=40m --timer-property=AccuracySec=5s \
      /usr/local/sbin/studio-cards release >/dev/null 2>&1; done ) &
RE=$!
trap 'kill $RE 2>/dev/null' EXIT
if pgrep -x SRBMiner-MULTI >/dev/null; then log "miner still running - abort"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; fi
systemctl stop comfyui@0 comfyui@1
sleep 3
log "vf: $(/usr/local/sbin/cmp50-gpu-vf get 2>&1 | tr '\n' ' ')"
nvidia-smi --query-gpu=index,clocks.sm,memory.used,power.draw --format=csv,noheader >> $L
grep -q "CMP50 TVE" /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py && log "vae.py has the TVE patch" || log "vae.py WITHOUT TVE patch"
(
  cd $T4
  CUDA_VISIBLE_DEVICES=0 timeout 1500 $PY $T4/tve_bench4.py > $T4/bench4.log 2>&1 < /dev/null
  log "GPU0 bench4 rc=$? $(grep -E 'ALL_PASS|SOME_FAIL' $T4/bench4.log)"
  cd $T
  CUDA_VISIBLE_DEVICES=0 timeout 1200 $PY $T/prof0.py resident 1536 25 noprof > $T/p_base1536.log 2>&1 < /dev/null
  log "GPU0 base 1536 rc=$? $(grep -E 'wall|peak' $T/p_base1536.log | tr '\n' ' ')"
) &
G0=$!
cd $T
CUDA_VISIBLE_DEVICES=1 timeout 1500 $PY $T/prof0.py resident 1024 25 noprof ab > $T/p_ab1024.log 2>&1 < /dev/null
log "GPU1 AB 1024 rc=$? $(grep -E '^AB|Error|Traceback' $T/p_ab1024.log | tr '\n' ' ')"
for tl in 1536 2048 full; do
  CMP50_TVE=1 CUDA_VISIBLE_DEVICES=1 timeout 1200 $PY $T/prof0.py resident $tl 25 noprof > $T/p_tve$tl.log 2>&1 < /dev/null
  log "GPU1 TVE $tl rc=$? $(grep -E 'wall|peak|counters|OutOfMemory|Error' $T/p_tve$tl.log | tail -5 | tr '\n' ' ')"
done
wait $G0
chown -R lmserver: $T $T4
systemctl start comfyui@0 comfyui@1
/usr/local/sbin/cmp50-gpu-vf reset >> $L 2>&1
/usr/local/sbin/studio-cards release >> $L 2>&1
log "SESSION2 DONE"
