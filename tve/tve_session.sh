#!/bin/bash
# Unit script (root), runs AFTER ep01-vaert (waits for it - never alongside a queued unit, ERR-143825):
#   take cards (studio, video V/F) + deadman re-arm
#   GPU0: FLUX keyframes for shot 179 (comfy@0, kgen.py jobs_kf6_g0.json, as lmserver)
#   GPU1: TVE K1 kernel gates (tve_test.py), then resident-cache memory check on an 81-frame window (prof0 noprof)
#   release (cards back to mining). Log /home/lmserver/tve/session.log
L=/home/lmserver/tve/session.log
T=/home/lmserver/tve
M=/home/lmserver/mf1207
PY=/data/ai-venv-cu130/bin/python
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib
log() { echo "$(date -u +%T) $*" >> $L; }
log "wait for ep01-vaert"
while systemctl is-active --quiet ep01-vaert; do sleep 20; done
log "vaert done: $(tail -1 /data/ep01/vae_rt.log)"
/usr/local/sbin/studio-cards take >> $L 2>&1
( while true; do sleep 600; systemctl stop studio-deadman.timer >/dev/null 2>&1
    systemctl reset-failed studio-deadman.timer studio-deadman.service >/dev/null 2>&1
    systemd-run --quiet --unit=studio-deadman --on-active=40m --timer-property=AccuracySec=5s \
      /usr/local/sbin/studio-cards release >/dev/null 2>&1; done ) &
RE=$!
trap 'kill $RE 2>/dev/null' EXIT
if pgrep -x SRBMiner-MULTI >/dev/null; then log "miner still running - abort"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; fi
log "vf: $(/usr/local/sbin/cmp50-gpu-vf get 2>&1 | tr '\n' ' ')"
for i in $(seq 1 60); do
  curl -sf 127.0.0.1:8188/system_stats >/dev/null && curl -sf 127.0.0.1:8189/system_stats >/dev/null && break; sleep 5
done
log "comfy up: $(curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8188/system_stats) $(curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8189/system_stats)"
curl -s -X POST -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}' 127.0.0.1:8189/free >/dev/null
sudo -u lmserver bash -c "cd $M && python3 kgen.py jobs_kf6_g0.json > kf6_g0.log 2>&1 < /dev/null" &
KG=$!
cd $T
nvidia-smi --query-gpu=index,clocks.sm,memory.used,power.draw --format=csv,noheader >> $L
CUDA_VISIBLE_DEVICES=1 timeout 1200 $PY $T/tve_test.py > $T/test.log 2>&1 < /dev/null
log "tve_test rc=$? $(grep -E 'ALL_PASS|SOME_FAIL' $T/test.log)"
CUDA_VISIBLE_DEVICES=1 timeout 1500 $PY $T/prof0.py resident 1024 81 noprof > $T/prof81.log 2>&1 < /dev/null
log "prof81 rc=$? $(grep -E 'wall|peak' $T/prof81.log | tr '\n' ' ')"
wait $KG
log "kgen rc=$? $(grep -c RESULT $M/kf6_g0.log) results; $(ls $M/kf6 2>/dev/null | tr '\n' ' ')"
chown -R lmserver: $T
/usr/local/sbin/studio-cards release >> $L 2>&1
log "SESSION DONE"
