#!/bin/bash
# K1: assemble the v5 deploy kit (/data/ep01/ops4k/K1/deploy_v5) and test install/rollback on a SCRATCH root
# (copies in /data/ep01/ops4k/K1/deploy_test) - no ComfyUI tree is changed, no GPU, no service touched.
set -u
K=/data/ep01/ops4k/K1
KIT=$K/deploy_v5
SRC=/home/lmserver/tve5
DEVD=/opt/ai/ComfyUI-dev/comfy/ldm/seedvr
export CUDA_VISIBLE_DEVICES= PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
PY=/data/ai-venv-cu130/bin/python
m() { md5sum "$1" 2>/dev/null | cut -c1-32; }
date -u +%FT%TZ
echo "== assemble kit"
mkdir -p "$KIT"
cp "$SRC/tve.py" "$KIT/tve_rt.py"
cp "$SRC/tve_conv_v5.cubin" "$KIT/tve_conv_v5.cubin"
chmod 755 "$KIT/tve_install5.sh" "$KIT/tve_rollback5.sh"
chmod 644 "$KIT/tve_rt.py" "$KIT/tve_conv_v5.cubin"
( cd "$KIT" && md5sum tve_rt.py tve_conv_v5.cubin tve_install5.sh tve_rollback5.sh > MANIFEST.md5 && cat MANIFEST.md5 )
bash -n "$KIT/tve_install5.sh" && bash -n "$KIT/tve_rollback5.sh" && echo "bash -n ok"

T=$K/deploy_test
rm -rf "$T"
mkdir -p "$T/root/comfy/ldm/seedvr" "$T/v3root/comfy/ldm/seedvr"
cp -a "$KIT" "$T/kit"
R=$T/root
cp -p "$DEVD/tve_rt.py" "$DEVD/tve_conv.cubin" "$R/comfy/ldm/seedvr/"
echo "scratch root: $(m $R/comfy/ldm/seedvr/tve_rt.py) $(m $R/comfy/ldm/seedvr/tve_conv.cubin) (copied from dev)"
pass=0; fail=0
ok() { if [ "$1" = 0 ]; then pass=$((pass+1)); echo "TEST $2 PASS"; else fail=$((fail+1)); echo "TEST $2 FAIL"; fi; }

out=$("$T/kit/tve_install5.sh" "$R" 2>&1); rc=$?; echo "$out" | tail -n 2
[ $rc = 0 ] && [[ "$out" == *CHECK_OK* ]] && [ "$(m $R/comfy/ldm/seedvr/tve_rt.py)" = 53e9506e43a52e2af3e0ee272de938cb ]; ok $? "I1 dry install: CHECK_OK, nothing written"

out=$("$T/kit/tve_install5.sh" "$R" --apply 2>&1); rc=$?; echo "$out" | tail -n 6
TS=$(echo "$out" | sed -n 's/^INSTALL5_DONE \([0-9TZ]*\).*/\1/p')
D=$R/comfy/ldm/seedvr
[ $rc = 0 ] && [ -n "$TS" ] && [ "$(m $D/tve_rt.py)" = 187b01dc3aee520f679a2d9863302ab3 ] \
  && [ "$(m $D/tve_conv_v5.cubin)" = 2e4a84a164a2ba94ca1b4cbb9e9a509b ] \
  && [ "$(m $D/tve_conv.cubin)" = 8c72467bbda48650ce80243f6e7149ef ] \
  && [ "$(m $D/tve_rt.py.bak-v4-$TS)" = 53e9506e43a52e2af3e0ee272de938cb ] && ! ls $D/.tve_* >/dev/null 2>&1
ok $? "I2 apply: v5 runtime + v5 cubin, v4 cubin kept, backup v4, no temp files left (TS=$TS)"

"$PY" -I -c "
import importlib.util, os, sys
sys.stdout.reconfigure(encoding='utf-8')
s = importlib.util.spec_from_file_location('tve_rt_kittest', sys.argv[1]); t = importlib.util.module_from_spec(s)
s.loader.exec_module(t)
ok = os.path.basename(t._CUBIN) == 'tve_conv_v5.cubin' and os.path.exists(t._CUBIN) and t.K2_CACHE_BYTES == 0 \
     and t.supported(128, 128, 3) and not t.supported(100, 128, 3)
print('import: cubin', t._CUBIN, 'exists', os.path.exists(t._CUBIN), 'K2 budget', t.K2_CACHE_BYTES)
sys.exit(0 if ok else 1)
" "$D/tve_rt.py"; ok $? "I3 installed runtime imports (CPU), finds tve_conv_v5.cubin next to it, K-2 off"

out=$("$T/kit/tve_install5.sh" "$R" --apply 2>&1); rc=$?; echo "$out" | tail -n 1
[ $rc = 0 ] && [[ "$out" == *ALREADY* ]]; ok $? "I4 second install: ALREADY v5, nothing done"

out=$("$T/kit/tve_rollback5.sh" "$R" 20990101T000000Z --apply 2>&1); rc=$?; echo "$out" | tail -n 1
[ $rc = 2 ] && [ "$(m $D/tve_rt.py)" = 187b01dc3aee520f679a2d9863302ab3 ]; ok $? "R0 NEG rollback with a wrong TS: STOP, nothing changed"

out=$("$T/kit/tve_rollback5.sh" "$R" "$TS" 2>&1); rc=$?; echo "$out" | tail -n 1
[ $rc = 0 ] && [[ "$out" == *CHECK_OK* ]] && [ "$(m $D/tve_rt.py)" = 187b01dc3aee520f679a2d9863302ab3 ]; ok $? "R1 dry rollback: CHECK_OK, nothing written"

out=$("$T/kit/tve_rollback5.sh" "$R" "$TS" --apply 2>&1); rc=$?; echo "$out" | tail -n 5
[ $rc = 0 ] && [ "$(m $D/tve_rt.py)" = 53e9506e43a52e2af3e0ee272de938cb ] && [ ! -e $D/tve_conv_v5.cubin ] \
  && [ "$(m $T/kit/rolledback_$TS/tve_conv_v5.cubin)" = 2e4a84a164a2ba94ca1b4cbb9e9a509b ] \
  && [ "$(m $D/tve_conv.cubin)" = 8c72467bbda48650ce80243f6e7149ef ]
ok $? "R2 apply rollback: v4 runtime back, v5 cubin moved to the kit, v4 cubin untouched"
cmp "$D/tve_rt.py" "$DEVD/tve_rt.py" >/dev/null; ok $? "R3 restored runtime byte-identical to the dev (= prod) v4 runtime"

cp -p /home/lmserver/tve/tve.py "$T/v3root/comfy/ldm/seedvr/tve_rt.py"
cp -p "$DEVD/tve_conv.cubin" "$T/v3root/comfy/ldm/seedvr/"
out=$("$T/kit/tve_install5.sh" "$T/v3root" --apply 2>&1); rc=$?; echo "$out" | tail -n 1
[ $rc = 2 ] && [ ! -e "$T/v3root/comfy/ldm/seedvr/tve_conv_v5.cubin" ]; ok $? "N1 NEG install over a non-v4 runtime: STOP, nothing written"

cp "$T/kit/tve_rt.py" "$T/kit/tve_rt.py.orig"; printf '# x\n' >> "$T/kit/tve_rt.py"
out=$("$T/kit/tve_install5.sh" "$R" --apply 2>&1); rc=$?; echo "$out" | tail -n 1
[ $rc = 2 ] && [ "$(m $D/tve_rt.py)" = 53e9506e43a52e2af3e0ee272de938cb ]; ok $? "N2 NEG kit runtime altered: STOP, nothing written"

echo "KITTEST $([ $fail = 0 ] && echo ALL_PASS || echo SOME_FAIL) ($pass passed, $fail failed)"
rm -rf "$T"
ls -la "$KIT"
date -u +%FT%TZ
