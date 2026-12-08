#!/bin/bash
# Unit script (root), unit ep01-tvegraph3. Waits for tve-session2 (never alongside a queued unit, ERR-143825), then:
#   take cards + deadman re-arm; QA sheet of shot 182 (redo take 52182, never looked at); install TVE v4 runtime
#   (tve_install4.sh: variant "e" = staged coalesced epilogue); SeedVR2 7B, 25 frames of shot 040, clocks uv200:
#     round 1: GPU0 Cy0 (C = RESIDENT + no int8) | GPU1 Uy1 (C + TVE v4)
#     round 2: GPU0 Uy0 (C + TVE v4)            | GPU1 Cy1 (C)
#   PSNR vs A1/Cx0/Tx0 (ep01-tvegraph runs); instance drop-ins removed, V/F reset, cards to mining.
# Log /data/ep01/tve_graph3.log
L=/data/ep01/tve_graph3.log
M=/home/lmserver/mf1207
T=/home/lmserver/tve
R=/data/ep01/vrt
log() { echo "$(date -u +%T) $*" >> $L; }
log "wait for tve-session2"
while systemctl is-active --quiet tve-session2; do sleep 20; done
log "session2 done: $(tail -1 $T/session2.log)"
for u in ep01-wan ep01-vaert ep01-tvegraph ep01-srphase3; do
  if systemctl is-active --quiet $u; then log "unit $u is active, refusing"; exit 1; fi
done
/usr/local/sbin/studio-cards take >> $L 2>&1
( while true; do sleep 600; systemctl stop studio-deadman.timer >/dev/null 2>&1
    systemctl reset-failed studio-deadman.timer studio-deadman.service >/dev/null 2>&1
    systemd-run --quiet --unit=studio-deadman --on-active=40m --timer-property=AccuracySec=5s \
      /usr/local/sbin/studio-cards release >/dev/null 2>&1; done ) &
RE=$!
trap 'kill $RE 2>/dev/null' EXIT
if pgrep -x SRBMiner-MULTI >/dev/null; then log "miner still running - abort"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; fi
( cd $M && LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib CUDA_VISIBLE_DEVICES=0 \
    /data/ai-venv-cu130/bin/python clipcheck.py $M/cc 182 2>&1 | grep -v Warning | tail -3 >> $L )
chown -R lmserver:lmserver $M/cc
bash $T/tve_install4.sh >> $L 2>&1 || { log "install v4 FAILED"; /usr/local/sbin/cmp50-gpu-vf reset >> $L 2>&1
  /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; }
setenv() {  # instance, env lines
  mkdir -p /etc/systemd/system/comfyui@$1.service.d
  printf '[Service]\n%s\n' "$2" > /etc/systemd/system/comfyui@$1.service.d/40-vaetest.conf
}
restart() {
  systemctl daemon-reload; systemctl restart comfyui@0 comfyui@1
  for i in $(seq 1 60); do
    curl -sf 127.0.0.1:8188/system_stats >/dev/null && curl -sf 127.0.0.1:8189/system_stats >/dev/null && break; sleep 5
  done
  for p in $(pgrep -f 'main.py --listen'); do echo "pid $p: $(tr '\0' '\n' < /proc/$p/environ | grep -E 'SEEDVR2|CUDA_VISIBLE|CMP50_TVE|TVE_VARIANT' | tr '\n' ' ') $(tr '\0' ' ' < /proc/$p/cmdline | grep -o 'fp32-vae')" >> $L; done
}
run_round() {  # name0 name1
  rm -rf $R/$1 $R/$2; mkdir -p $R
  S=$(date -u '+%Y-%m-%d %H:%M:%S')
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,memory.used,power.draw,utilization.gpu --format=csv,noheader -lms 1000 > $R/$1_$2.smi &
  SMI=$!
  SR4K_SHIFT=5 SR4K_LEN=25 SR4K_FREE=1 SR4K_ROOT=$R/$1 python3 $M/sr4k.py 0 7b 1024 040 > $R/$1.log 2>&1 &
  A=$!
  SR4K_SHIFT=5 SR4K_LEN=25 SR4K_FREE=1 SR4K_ROOT=$R/$2 python3 $M/sr4k.py 1 7b 1024 040 > $R/$2.log 2>&1 &
  B=$!
  wait $A; RA=$?; wait $B; RB=$?
  kill $SMI 2>/dev/null
  log "round $1|$2 rc=$RA/$RB [$(tail -2 $R/$1.log | head -1)] [$(tail -2 $R/$2.log | head -1)] vram_max g0=$(awk -F', ' '$2==0{print $4+0}' $R/$1_$2.smi | sort -n | tail -1) g1=$(awk -F', ' '$2==1{print $4+0}' $R/$1_$2.smi | sort -n | tail -1)"
  for i in 0 1; do
    log "  comfyui@$i: $(journalctl -u comfyui@$i --since "$S" --no-pager 2>/dev/null | grep -oE 'CMP50 TVE.*|OutOfMemory.*' | tail -3 | tr '\n' ' ')"
  done
}
C_ENV="Environment=SEEDVR2_RESIDENT=1
Environment=SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904"
setenv 0 "$C_ENV"; setenv 1 "$C_ENV
Environment=CMP50_TVE=1"
restart
python3 $M/vfset.py 1970 200 200 0 >> $L 2>&1 || log "vfset FAILED"
run_round Cy0 Uy1
setenv 0 "$C_ENV
Environment=CMP50_TVE=1"; setenv 1 "$C_ENV"
restart
python3 $M/vfset.py 1970 200 200 0 >> $L 2>&1 || log "vfset FAILED"
run_round Uy0 Cy1
psnr() {
  if [ -f $R/$1/040/sr.mov ] && [ -f $R/$2/040/sr.mov ]; then
    log "psnr $1 vs $2: $(ffmpeg -nostdin -i $R/$1/040/sr.mov -i $R/$2/040/sr.mov -lavfi psnr -f null - 2>&1 | grep -o 'average:[^ ]*')"
  else
    log "psnr $1 vs $2: missing file"
  fi
}
psnr Cx0 Cy0; psnr Cy0 Cy1; psnr Uy0 Uy1; psnr Cy0 Uy0; psnr Tx0 Uy0; psnr A1 Uy0
rm -f /etc/systemd/system/comfyui@0.service.d/40-vaetest.conf /etc/systemd/system/comfyui@1.service.d/40-vaetest.conf
systemctl daemon-reload; systemctl restart comfyui@0 comfyui@1
/usr/local/sbin/cmp50-gpu-vf reset >> $L 2>&1
/usr/local/sbin/studio-cards release >> $L 2>&1
log "tve_graph3 DONE"
