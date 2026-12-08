#!/bin/bash
# RT6 GPU gate entry for gpuwin.sh (gpuwin sets CUDA_VISIBLE_DEVICES=N and the run limit). One card, <= 10 min
# (internal limit RT6_GATE_LIMIT_S=540). Arguments go to rt6_gate.py (default: all parts kernel fold e2e).
# md5 lock: every input is checked before the run; any mismatch -> SOME_FAIL md5-lock, nothing runs.
# Writes only /data/ep01/ops4k/RT6/ (gate_<ts>.json, vae_upfold_gate.py); no .pyc (PYTHONDONTWRITEBYTECODE).
# Last line: ALL_PASS | SOME_FAIL <parts>.
cd /home/lmserver/rt6 || { echo "SOME_FAIL no-dir"; exit 1; }
LOCK=$(mktemp /dev/shm/rt6_lock.XXXXXX) || { echo "SOME_FAIL mktemp"; exit 1; }
cat > "$LOCK" <<'EOF'
2877d896ab47235a933b4ceb455e62c3  /home/lmserver/rt6/rt6_gate.py
3b45dc2a452c3fa8617897a02488633d  /home/lmserver/rt6/tve6.py
a7a6c9a63f4eb277ad547b06f135c6e6  /home/lmserver/rt6/tve_upfold.py
fbb3ff27185b04b152d0c4a3313c19fc  /home/lmserver/rt6/up_fold.py
8969f38efee119df1478038709232f45  /home/lmserver/rt6/fold_patch.py
ad8872e94ce0f295b83bdaaf83b0e618  /home/lmserver/rt6/tve_conv_v6.cubin
9c282711c687492a2aa00922a780a030  /home/lmserver/rt6/ref_v5/v5_sm_75.cubin
92d5fd575a8763454cdfd36c02e073e0  /data/ep01/ops4k/RT6/up_weights.safetensors
cdaee46fe593d884c3a2e3129f631349  /data/ep01/ops4k/RT6/up_inputs_real.pt
ae4e245bfb5246af82abfd5ad2843371  /data/ep01/ops4k/RT6/real_still.png
22b1da260ebdfb472168c807a8c14116  /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py
53e9506e43a52e2af3e0ee272de938cb  /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_rt.py
8c72467bbda48650ce80243f6e7149ef  /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_conv.cubin
86259c91257ced5b35fc43ac7aba674f  /data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors
EOF
if ! md5sum -c --quiet "$LOCK"; then
  rm -f "$LOCK"
  echo "SOME_FAIL md5-lock"
  exit 1
fi
rm -f "$LOCK"
echo "md5 lock OK (14 inputs); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
env PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 RT6_GATE_LIMIT_S="${RT6_GATE_LIMIT_S:-540}" \
  /data/ai-venv-cu130/bin/python /home/lmserver/rt6/rt6_gate.py "$@"
rc=$?
[ $rc -eq 0 ] || echo "SOME_FAIL rc=$rc"
exit $rc
