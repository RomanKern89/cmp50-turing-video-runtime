#!/bin/bash
# TVE v5 -> v4 runtime rollback (package K1). PREPARED, not run by K1.
# usage (root):  tve_rollback5.sh ROOT TS [--apply]
#   ROOT  the ComfyUI tree tve_install5.sh changed;  TS  the stamp it printed (D/tve_rt.py.bak-v4-TS must exist)
# --apply: D/tve_rt.py <- the v4 backup (temp name + mv, fresh mtime so no stale bytecode), D/tve_conv_v5.cubin moved
#   to KIT/rolledback_TS/ (kept, not deleted). The v4 cubin was never touched. Restart the worker(s) afterwards (D1).
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:?usage: tve_rollback5.sh ROOT TS [--apply]}
TS=${2:?usage: tve_rollback5.sh ROOT TS [--apply]}
APPLY=0
[ "${3:-}" = --apply ] && APPLY=1
D=$ROOT/comfy/ldm/seedvr
V4RT=53e9506e43a52e2af3e0ee272de938cb
V4CU=8c72467bbda48650ce80243f6e7149ef
V5RT=187b01dc3aee520f679a2d9863302ab3
m() { md5sum "$1" 2>/dev/null | cut -c1-32 || true; }
stop() { echo "ROLLBACK5 STOP: $*"; exit 2; }

[[ "$TS" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || stop "TS format"
B=$D/tve_rt.py.bak-v4-$TS
[ "$(m "$B")" = "$V4RT" ] || stop "backup $B missing or not v4 ($(m "$B"))"
[ "$(m "$D/tve_conv.cubin")" = "$V4CU" ] || stop "D/tve_conv.cubin is not v4"
CUR=$(m "$D/tve_rt.py")
if [ "$CUR" = "$V4RT" ] && [ ! -e "$D/tve_conv_v5.cubin" ]; then echo "ROLLBACK5 ALREADY v4 in $D"; exit 0; fi
[ "$CUR" = "$V5RT" ] || [ "$CUR" = "$V4RT" ] || stop "D/tve_rt.py is neither v5 nor v4 ($CUR): look first"
echo "ROLLBACK5 plan for $D: tve_rt.py -> v4 from $B; tve_conv_v5.cubin -> $KIT/rolledback_$TS/"
if [ $APPLY = 0 ]; then echo "ROLLBACK5 CHECK_OK (dry, nothing written; add --apply)"; exit 0; fi
{
  cp "$B" "$D/.tve_rt.py.rb-$TS"
  chown --reference="$D/tve_conv.cubin" "$D/.tve_rt.py.rb-$TS"
  chmod --reference="$D/tve_conv.cubin" "$D/.tve_rt.py.rb-$TS"
  mv "$D/.tve_rt.py.rb-$TS" "$D/tve_rt.py"
  [ "$(m "$D/tve_rt.py")" = "$V4RT" ] || stop "restored md5"
  if [ -e "$D/tve_conv_v5.cubin" ]; then
    mkdir -p "$KIT/rolledback_$TS"
    mv "$D/tve_conv_v5.cubin" "$KIT/rolledback_$TS/"
  fi
  ls -la "$D"/tve_*
  echo "ROLLBACK5_DONE $TS (restart the ComfyUI worker(s) of $ROOT)"
} 2>&1 | tee "$KIT/rollback_$TS.log"
exit "${PIPESTATUS[0]}"
