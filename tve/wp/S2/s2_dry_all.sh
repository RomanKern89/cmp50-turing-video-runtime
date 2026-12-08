#!/bin/bash
# Dry runs of s2_gate.sh to the LAST line without GPU/ComfyUI (root, 4 cores, nice 19) + controls.
#  1 bash -n of the uploaded script; NEG: a broken copy must fail bash -n
#  2 DRY short (the mode for the window): must end with "S2_GATE_FINAL PASS", mock tree restored
#  3 DRY full: must reach the last line ("S2_GATE_FINAL ...")
#  4 snapshot protection: a gate copy overwritten in place 3 s after start must still finish (POS);
#    the same with S2_GATE_SNAP=1 (no snapshot) must break (NEG)
S2=/data/ep01/ops4k/S2
cd "$S2" || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 GPUWIN_CARD=0
W=$S2/dry
rm -rf "$W"; mkdir -p "$W"
RES=""
res() { RES="$RES $1=$2"; echo "RESULT $1 $2 $3"; }
mkmock() {
  rm -rf "$1"; mkdir -p "$1/custom_nodes/cmp50_turing"
  cp /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__init__.py "$1/custom_nodes/cmp50_turing/"
}
mockok() {
  [ "$(md5sum < "$1/custom_nodes/cmp50_turing/__init__.py")" = "$(md5sum < /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__init__.py)" ] \
    && [ ! -e "$1/custom_nodes/cmp50_turing/prores_async.py" ]
}
run() {  # name out mock [env...]
  local name=$1 out=$2 mock=$3; shift 3
  env "$@" S2_GATE_DRY=1 S2_GATE_DEV="$mock" timeout 600 taskset -c 32-35 nice -n 19 bash "${GATE:-$S2/s2_gate.sh}" 0 > "$out" 2>&1
  echo "rc=$?" >> "$out"
}
# 1
if bash -n s2_gate.sh; then res BASHN PASS "s2_gate.sh $(md5sum < s2_gate.sh | cut -c1-8)"; else res BASHN FAIL ""; fi
sed '0,/^PRE=/s//PRE=$( /' s2_gate.sh > "$W/broken.sh"
if bash -n "$W/broken.sh" 2> "$W/broken.err"; then res BASHN_NEG FAIL "broken copy passed bash -n"; else res BASHN_NEG PASS "$(head -c 120 "$W/broken.err")"; fi
# 2
mkmock "$W/mock_s"
run DRY_SHORT "$W/short.log" "$W/mock_s"
L=$(grep -v '^rc=' "$W/short.log" | tail -n 1)
if [[ "$L" == "S2_GATE_FINAL PASS"* ]] && mockok "$W/mock_s"; then res DRY_SHORT PASS "$L"; else res DRY_SHORT FAIL "$L"; fi
grep -E 'CHECK|render|restart:|S2_GATE' "$W/short.log" | cut -c1-200
# 3
mkmock "$W/mock_f"
run DRY_FULL "$W/full.log" "$W/mock_f" S2_GATE_MODE=full
L=$(grep -v '^rc=' "$W/full.log" | tail -n 1)
if [[ "$L" == "S2_GATE_FINAL "* ]] && mockok "$W/mock_f"; then res DRY_FULL PASS "reached last line: $L"; else res DRY_FULL FAIL "$L"; fi
grep -E 'render [A-Z0-9]+ rc|S2_GATE ' "$W/full.log" | cut -c1-200
# 4
for t in pos neg; do
  cp s2_gate.sh "$W/gate_$t.sh"
  mkmock "$W/mock_$t"
  E=""; [ "$t" = neg ] && E="S2_GATE_SNAP=1"
  GATE="$W/gate_$t.sh" run SNAP_$t "$W/snap_$t.log" "$W/mock_$t" $E &
  P=$!
  sleep 3
  head -c 30000 /dev/zero | tr '\0' ')' > "$W/gate_$t.sh"   # in-place overwrite, same inode
  wait $P
done
L=$(grep -v '^rc=' "$W/snap_pos.log" | tail -n 1)
if [[ "$L" == "S2_GATE_FINAL PASS"* ]] && mockok "$W/mock_pos"; then res SNAP_POS PASS "$L"; else res SNAP_POS FAIL "$L"; fi
if grep -q 'syntax error' "$W/snap_neg.log" && ! grep -q '^S2_GATE_FINAL' "$W/snap_neg.log" && mockok "$W/mock_neg"; then
  res SNAP_NEG PASS "without snapshot: $(grep -m1 'syntax error' "$W/snap_neg.log" | cut -c1-120); mock restored by trap"
else
  res SNAP_NEG FAIL "$(tail -n 2 "$W/snap_neg.log" | tr '\n' ' ')"
fi
rm -f "$S2"/drygate_*/neg_drop.mov
echo "S2_DRY_ALL $([[ "$RES" == *FAIL* ]] && echo FAIL || echo PASS):$RES"
