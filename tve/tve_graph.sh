#!/bin/bash
# Unit script (root), unit ep01-tvegraph. Nothing else may use the GPUs while it runs (ERR-143825).
#  W: shot 179 Wan redo with the new overhead keyframe (kf6 s33): take, fp32 VAE drop-in (Wan 2.1 VAE NaN in fp16),
#     restart ComfyUI, requeue_live redo_b16.json, ep01-wan supervisor (it releases the cards when done); QA sheet.
#  T: TVE in the real SeedVR2 graph, 7B, 25 frames of shot 040 (same as ep01-vaert), clocks uv200:
#     C = SEEDVR2_RESIDENT=1 + no int8 packing (ep01-vaert C0 = 132 s), CT = C + CMP50_TVE=1, BT = RESIDENT + TVE
#     round 1: GPU0 Cx0 | GPU1 Tx1     round 2: GPU0 Tx0 | GPU1 Bt1
#     PSNR vs A1 (prod) and between runs (CPU ffmpeg on 25 frames: analysis only).
#  end: instance drop-ins removed, TVE patch stays installed but off (env-gated), fp16 VAE, V/F reset, cards to mining.
# Log /data/ep01/tve_graph.log
L=/data/ep01/tve_graph.log
M=/home/lmserver/mf1207
T=/home/lmserver/tve
R=/data/ep01/vrt
log() { echo "$(date -u +%T) $*" >> $L; }
for u in ep01-wan ep01-vaert tve-session ep01-srphase3 ep01-afterp3; do
  if systemctl is-active --quiet $u; then log "unit $u is active, refusing"; exit 1; fi
done

# ---------------- W: shot 179 ----------------
log "W: take"
/usr/local/sbin/studio-cards take >> $L 2>&1
cp $M/30-fp32vae.conf /etc/systemd/system/comfyui@.service.d/30-fp32vae.conf
systemctl daemon-reload
systemctl restart comfyui@0 comfyui@1
for i in $(seq 1 60); do
  curl -sf 127.0.0.1:8188/system_stats >/dev/null && curl -sf 127.0.0.1:8189/system_stats >/dev/null && break
  sleep 5
done
if [ "$(ps -eo args | grep '[m]ain.py' | grep -c fp32-vae)" != 2 ]; then
  log "fp32-vae NOT on both workers, abort"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1
fi
log "W: workers up with fp32 VAE"
cd $M && python3 requeue_live.py redo_b16.json /data/ep01/queue.json --live >> $L 2>&1 || {
  log "requeue FAILED"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; }
md5sum /data/ep01/queue.json >> $L
systemctl reset-failed ep01-wan 2>/dev/null
systemd-run --unit=ep01-wan --property=StandardOutput=append:/data/ep01/sup.log \
  --property=StandardError=append:/data/ep01/sup.log /data/ep01/ep01_sup.sh >> $L 2>&1
sleep 20
log "W: ep01-wan $(systemctl is-active ep01-wan); locks: $(ls /data/ep01/locks | grep -E '^179' | tr '\n' ' ')"
t0=$(date +%s)
while systemctl is-active --quiet ep01-wan; do
  sleep 30
  if [ $(( $(date +%s) - t0 )) -gt 5400 ]; then log "W: ep01-wan still running after 90 min, stop here (no T phase)"; exit 1; fi
done
log "W: wan done in $(( $(date +%s) - t0 )) s: $(ls /data/ep01/locks | grep -E '^179' | tr '\n' ' ') $(tail -2 /data/ep01/wan_g0.log | tr '\n' ' ') | $(tail -2 /data/ep01/wan_g1.log | tr '\n' ' ')"

# ---------------- T: TVE in the graph ----------------
/usr/local/sbin/studio-cards take >> $L 2>&1
( while true; do sleep 600; systemctl stop studio-deadman.timer >/dev/null 2>&1
    systemctl reset-failed studio-deadman.timer studio-deadman.service >/dev/null 2>&1
    systemd-run --quiet --unit=studio-deadman --on-active=40m --timer-property=AccuracySec=5s \
      /usr/local/sbin/studio-cards release >/dev/null 2>&1; done ) &
RE=$!
trap 'kill $RE 2>/dev/null' EXIT
# QA sheet of the new 179 take (GPU0, cards are ours now)
mkdir -p $M/cc
( cd $M && LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib CUDA_VISIBLE_DEVICES=0 \
    /data/ai-venv-cu130/bin/python clipcheck.py $M/cc 179 2>&1 | grep -v Warning | tail -3 >> $L )
chown -R lmserver:lmserver $M/cc

systemctl stop comfyui@0   # its models off GPU0 for the kernel gate
( cd $T && LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib CUDA_VISIBLE_DEVICES=0 \
    timeout 900 /data/ai-venv-cu130/bin/python $T/tve_test.py > $T/gate_graph.log 2>&1 < /dev/null )
log "T: kernel gate: $(grep -E 'ALL_PASS|SOME_FAIL' $T/gate_graph.log)"
grep -q ALL_PASS $T/gate_graph.log || { log "T: kernel gate FAILED, no graph test"; systemctl start comfyui@0
  /usr/local/sbin/cmp50-gpu-vf reset >> $L 2>&1; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; }
rm -f /etc/systemd/system/comfyui@.service.d/30-fp32vae.conf
python3 $T/tve_patch.py >> $L 2>&1 || { log "tve_patch FAILED"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; }
/data/ai-venv-cu130/bin/python -c "import ast,sys;[ast.parse(open(f).read()) for f in sys.argv[1:]]" \
  /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_rt.py || {
  log "patched files do not parse"; /usr/local/sbin/studio-cards release >> $L 2>&1; exit 1; }
cmp -s $T/tve_conv.cubin /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_conv.cubin && cmp -s $T/tve.py /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_rt.py \
  && log "T: tve_rt.py + cubin match $T" || log "T: WARNING tve_rt/cubin differ from $T"
setenv() {  # instance, env lines
  mkdir -p /etc/systemd/system/comfyui@$1.service.d
  printf '[Service]\n%s\n' "$2" > /etc/systemd/system/comfyui@$1.service.d/40-vaetest.conf
}
restart() {
  systemctl daemon-reload; systemctl restart comfyui@0 comfyui@1
  for i in $(seq 1 60); do
    curl -sf 127.0.0.1:8188/system_stats >/dev/null && curl -sf 127.0.0.1:8189/system_stats >/dev/null && break; sleep 5
  done
  for p in $(pgrep -f 'main.py --listen'); do echo "pid $p: $(tr '\0' '\n' < /proc/$p/environ | grep -E 'SEEDVR2|CUDA_VISIBLE|CMP50_TVE' | tr '\n' ' ') $(tr '\0' ' ' < /proc/$p/cmdline | grep -o 'fp32-vae')" >> $L; done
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
    log "  comfyui@$i TVE: $(journalctl -u comfyui@$i --since "$S" --no-pager 2>/dev/null | grep -o 'CMP50 TVE.*' | tail -4 | tr '\n' ' ')"
  done
}
C_ENV="Environment=SEEDVR2_RESIDENT=1
Environment=SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904"
setenv 0 "$C_ENV"; setenv 1 "$C_ENV
Environment=CMP50_TVE=1"
restart
python3 $M/vfset.py 1970 200 200 0 >> $L 2>&1 || log "vfset FAILED"
run_round Cx0 Tx1
setenv 0 "$C_ENV
Environment=CMP50_TVE=1"; setenv 1 "Environment=SEEDVR2_RESIDENT=1
Environment=CMP50_TVE=1"
restart
python3 $M/vfset.py 1970 200 200 0 >> $L 2>&1 || log "vfset FAILED"
run_round Tx0 Bt1
psnr() {
  if [ -f $R/$1/040/sr.mov ] && [ -f $R/$2/040/sr.mov ]; then
    log "psnr $1 vs $2: $(ffmpeg -nostdin -i $R/$1/040/sr.mov -i $R/$2/040/sr.mov -lavfi psnr -f null - 2>&1 | grep -o 'average:[^ ]*') frames $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $R/$2/040/sr.mov)"
  else
    log "psnr $1 vs $2: missing file"
  fi
}
psnr A1 C0; psnr A1 Cx0; psnr C0 Cx0; psnr A1 Tx1; psnr A1 Tx0; psnr Cx0 Tx0; psnr Cx0 Tx1; psnr Tx0 Tx1; psnr B1 Bt1; psnr A1 Bt1
rm -f /etc/systemd/system/comfyui@0.service.d/40-vaetest.conf /etc/systemd/system/comfyui@1.service.d/40-vaetest.conf
systemctl daemon-reload; systemctl restart comfyui@0 comfyui@1
/usr/local/sbin/cmp50-gpu-vf reset >> $L 2>&1
/usr/local/sbin/studio-cards release >> $L 2>&1
log "tve_graph DONE"
