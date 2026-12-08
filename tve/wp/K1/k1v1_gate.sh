#!/bin/bash
# K1+V1 GPU gate - ONE entry for one gpuwin window on one card. Launched by the main agent only:
#   M/ops4k/gpuwin.sh --bg N 10 K1V1 -- /data/ep01/ops4k/K1/k1v1_gate.sh
# Runs inside the gpuwin unit (root, CUDA_VISIBLE_DEVICES=N, prod worker of card N paused and /free'd).
# Steps (each under its own timeout, the whole script under K1V1_LIMIT seconds, default 540 = 9 of the 10 minutes):
#   1 K1     tve_bench5.py gate: tve5c / K-2 table / auto path == v4 (torch.equal, 10 shapes x 4 variants x 2 rasters),
#            order-0 cubin, fp32 reference, negatives N1-N6, speed per shape (3 interleaved repeats, spread)
#   2 ST4    tve_stress.py on the prod runtime copy (V1 stage: tve_rt.py + v4 cubin), 200 reps + negatives
#   3 ST5    tve_stress.py on the v5 runtime (/home/lmserver/tve5), 200 reps + negatives
#   4 V1     v1_ab.py: vae.py now (A) vs V1 (B), 25 frames of shot 040, encode + decode bit-exact, peak, counters,
#            controls C1/N1 -> V1_AB_CORE; then G6 (V1 vae.py + v5 runtime == A) if the clock allows
# Every step's full output: $OUT/<step>.log; this script's own output (summary) goes to the gpuwin log and $OUT/gate.log.
# Ends with K1V1_GATE ALL_PASS / SOME_FAIL; exit 0 only on ALL_PASS.
# K1V1_DRY=1: the same script on the CPU (no GPU touched: CUDA_VISIBLE_DEVICES= , fake kernel, tve_stress --cpu-dry,
#   v1_ab setup only) - checks this script's flow, md5 guard, parsing and summary; K1V1_T4=DIR only for the md5 control.
set -u
T0=$(date +%s)
LIMIT=${K1V1_LIMIT:-540}
K=/data/ep01/ops4k/K1
V=/data/ep01/ops4k/V1
T4=${K1V1_T4:-/home/lmserver/tve4}
DRY=${K1V1_DRY:-0}
T5=/home/lmserver/tve5
DEV=/opt/ai/ComfyUI-dev
PY=/data/ai-venv-cu130/bin/python
FR=$V/data/shot040_src14_25f_2560x1440.rgb24
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$K/gate_$TS
[ "$DRY" = 1 ] && OUT=$K/gate_dry_$TS
mkdir -p "$OUT" || { echo "K1V1: cannot create $OUT"; exit 4; }
exec > >(tee -a "$OUT/gate.log") 2>&1

# the prod worker's environment (systemctl cat comfyui@N), K-2 cache at its prod default (off)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export SEEDVR2_RESIDENT=1 SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904 CMP50_TVE=1
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset TVE_K2_CACHE_MB TVE_K2_R1_GAIN TVE_FAKE

el() { echo $(( $(date +%s) - T0 )); }
left() { echo $(( LIMIT - $(date +%s) + T0 )); }
declare -A VERD DET
ORDER=()
verdict() { ORDER+=("$1"); VERD[$1]=$2; DET[$1]=$3; echo "STEP $1 $2  $3  (t=$(el) s)"; }
[ "$DRY" = 1 ] && export CUDA_VISIBLE_DEVICES= TVE_FAKE=$K/tve_fake.py
KDRY=(); SDRY=(); KREPS=3
[ "$DRY" = 1 ] && { KDRY=(--cpu-dry); SDRY=(--cpu-dry); KREPS=1; }
gpu() { [ "$DRY" = 1 ] && { echo "dry (no GPU query)"; return; }; nvidia-smi --query-gpu=index,name,memory.used,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap \
          --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" 2>&1; }

echo "K1V1 start $(date -u +%FT%TZ) card=[${CUDA_VISIBLE_DEVICES-unset}] wid=${GPUWIN_WID:-?} limit=${LIMIT}s out=$OUT"
if [ "$DRY" != 1 ] && ! [[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-9]$ ]]; then
  echo "K1V1 refuse: CUDA_VISIBLE_DEVICES must be ONE card (run through gpuwin.sh), got [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "K1V1_GATE SOME_FAIL (setup)"; exit 2
fi
echo "GPU start: $(gpu)"

# inputs must be exactly the reviewed files (v4 = reference/rollback, untouched)
MD5_WANT="53e9506e43a52e2af3e0ee272de938cb $T4/tve.py
8c72467bbda48650ce80243f6e7149ef $T4/tve_conv.cubin
187b01dc3aee520f679a2d9863302ab3 $T5/tve.py
2e4a84a164a2ba94ca1b4cbb9e9a509b $T5/tve_conv_v5.cubin
a90d14a30d7fb6b56d54e6a7cb8ba099 $T5/tve_bench5.py
17ced3d981ac0a8da0c84235d7b0e6c7 $K/cubin/v5_order0.cubin
5c646a005ebbb2e1b6f97bda50a5b9e3 $K/cubin/v5_kswap.cubin
eb110fa4789b42127fe178a7d3973014 $V/tve_stress.py
f0ebf3c4e1739e950fec91771e4f884b $V/v1_ab.py"
BAD=$(echo "$MD5_WANT" | while read -r h f; do
  got=$(md5sum "$f" 2>/dev/null | cut -c1-32); [ "$got" = "$h" ] || echo "$f(${got:-missing})"; done)
if [ -n "$BAD" ]; then
  echo "K1V1 refuse: input md5 mismatch: $BAD"; echo "K1V1_GATE SOME_FAIL (setup)"; exit 2
fi
echo "inputs: md5 ok (9 files); stage sha256 checked by v1_ab G0"

# 1 K1 kernel gate
rc=0; timeout -k 10 150 "$PY" -B "$T5/tve_bench5.py" gate "$T4" "$T5" "$K/cubin" --deadline 120 --reps $KREPS \
  "${KDRY[@]}" > "$OUT/k1.log" 2>&1 || rc=$?
grep -E "^(GATE|SPEED|INFO|torch|GPU)" "$OUT/k1.log"
L=$(grep -E "^K1_GATE " "$OUT/k1.log" | tail -n 1)
if [ $rc -eq 0 ] && [[ "$L" == "K1_GATE ALL_PASS"* ]]; then verdict K1 PASS "$L"
else verdict K1 FAIL "rc=$rc ${L:-no K1_GATE line} | $(tail -n 2 "$OUT/k1.log" | tr '\n' ' ' | cut -c1-200)"; fi

# 2-3 lifetime stress on the prod runtime copy and on the v5 runtime
for s in "ST4 $V/stage" "ST5 $T5"; do
  set -- $s
  if [ "$(left)" -lt 280 ]; then verdict "$1" FAIL "NOT RUN: clock ($(left) s left, V1 A/B needs ~250 s)"; continue; fi
  rc=0; timeout -k 10 75 "$PY" -B "$V/tve_stress.py" "$2" 200 "${SDRY[@]}" > "$OUT/${1,,}.log" 2>&1 || rc=$?
  grep -E "(PASS|FAIL|SKIP)  |^peak|runtime" "$OUT/${1,,}.log"
  L=$(grep -E "^TVE_STRESS " "$OUT/${1,,}.log" | tail -n 1)
  if [ $rc -eq 0 ] && [[ "$L" == "TVE_STRESS ALL_PASS"* ]]; then verdict "$1" PASS "$2: $L"
  else verdict "$1" FAIL "$2: rc=$rc ${L:-no TVE_STRESS line} | $(tail -n 2 "$OUT/${1,,}.log" | tr '\n' ' ' | cut -c1-200)"; fi
done

# 4 V1 A/B (+ G6 with the v5 runtime when the clock allows: C must start 110 s before the end)
T_LEFT=$(left)
if [ "$T_LEFT" -lt 200 ]; then
  verdict V1 FAIL "NOT RUN: clock ($T_LEFT s left)"
else
  rc=0
  ( cd "$DEV" && V1_AB_DRY=$DRY V1_AB_V5="$T5" V1_AB_C_DEADLINE=$(( T0 + LIMIT - 110 )) \
      timeout -k 10 $(( T_LEFT - 5 )) "$PY" -B "$V/v1_ab.py" "$DEV" "$V/stage" "$FR" 25 ) > "$OUT/v1.log" 2>&1 || rc=$?
  grep -E "(PASS|FAIL)  |^(RUN|TIME|INFO|input|torch|v5 runtime|G6|V1_AB|total|modules|runtime routing)" "$OUT/v1.log"
  L=$(grep -E "^V1_AB_CORE " "$OUT/v1.log" | tail -n 1)
  [ "$DRY" = 1 ] && L=$(grep -E "^V1_AB DRY_OK" "$OUT/v1.log" | tail -n 1)
  if [[ "$L" == "V1_AB_CORE ALL_PASS"* ]] || { [ "$DRY" = 1 ] && [ $rc -eq 0 ] && [ -n "$L" ]; }; then verdict V1 PASS "$L"
  else verdict V1 FAIL "rc=$rc ${L:-no V1_AB_CORE line} | $(tail -n 2 "$OUT/v1.log" | tr '\n' ' ' | cut -c1-200)"; fi
  G6=$(grep -E "^G6 " "$OUT/v1.log" | tail -n 1)
  if [[ "$G6" == *" PASS "* ]]; then verdict G6 PASS "V1 + v5 runtime == A (D1 pre-check)"
  elif [[ "$G6" == *" FAIL "* ]]; then verdict G6 FAIL "$(echo "$G6" | cut -c1-220)"
  else ORDER+=(G6); VERD[G6]="NOT-RUN"; DET[G6]="${G6:-no G6 line (rc=$rc)} - informational, not a V1 failure"
    echo "STEP G6 NOT-RUN  ${DET[G6]}"; fi
fi

echo "GPU end: $(gpu)"
echo "K1V1 SUMMARY ($(el) s of $LIMIT, logs $OUT)"
FAILN=0
for k in "${ORDER[@]}"; do
  printf '  %-4s %-8s %s\n' "$k" "${VERD[$k]}" "${DET[$k]}"
  [ "${VERD[$k]}" = FAIL ] && FAILN=$((FAILN + 1))
done
if [ $FAILN -eq 0 ]; then echo "K1V1_GATE ALL_PASS ($(el) s)"; RC=0
else echo "K1V1_GATE SOME_FAIL ($FAILN failed, $(el) s)"; RC=1; fi
sleep 1
exit $RC
