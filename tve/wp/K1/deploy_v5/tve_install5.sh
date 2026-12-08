#!/bin/bash
# TVE v5 runtime install (package K1). PREPARED by K1, NOT run by K1: D1 runs it (dev tree first, prod between shots).
# usage (root):  tve_install5.sh ROOT [--apply]
#   ROOT  ComfyUI tree: /opt/ai/ComfyUI-dev (rehearsal) or /opt/ai/ComfyUI (D1). Without --apply: checks + plan only.
# --apply changes in D = ROOT/comfy/ldm/seedvr, in this order:
#   1 D/tve_rt.py.bak-v4-<TS>   copy of the current v4 runtime (cp -p) = the rollback copy
#   2 D/tve_conv_v5.cubin       NEW file (v5 cubin), written as a temp name then mv
#   3 D/tve_rt.py               v5 runtime, written as a temp name then mv (a reader sees v4 or v5, never a part)
#   D/tve_conv.cubin (v4) is NOT touched: the v4 runtime (rollback) keeps working with it.
# Owner and mode of the new files are taken from D/tve_conv.cubin. Log: KIT/install_<TS>.log (+ the rollback command).
# Not done here (D1's steps): restarting ComfyUI (a running worker keeps the imported module until its process restarts),
# V1 (tve_patch.py, independent: it touches vae.py only, the runtime only on a base install).
# K-2 cache: TVE_K2_CACHE_MB unset (= 0) -> the v5 runtime launches tve5c_* = the v4 kernels instruction for instruction.
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:?usage: tve_install5.sh ROOT [--apply]}
APPLY=0
[ "${2:-}" = --apply ] && APPLY=1
D=$ROOT/comfy/ldm/seedvr
V4RT=53e9506e43a52e2af3e0ee272de938cb
V4CU=8c72467bbda48650ce80243f6e7149ef
V5RT=187b01dc3aee520f679a2d9863302ab3
V5CU=2e4a84a164a2ba94ca1b4cbb9e9a509b
PY=${TVE_PY:-/data/ai-venv-cu130/bin/python}
m() { md5sum "$1" 2>/dev/null | cut -c1-32 || true; }
stop() { echo "INSTALL5 STOP: $*"; exit 2; }

[ -d "$D" ] || stop "no directory $D"
[ "$(m "$KIT/tve_rt.py")" = "$V5RT" ] || stop "kit tve_rt.py md5 $(m "$KIT/tve_rt.py") != v5 $V5RT"
[ "$(m "$KIT/tve_conv_v5.cubin")" = "$V5CU" ] || stop "kit cubin md5 != v5 $V5CU"
[ "$(m "$D/tve_conv.cubin")" = "$V4CU" ] || stop "D/tve_conv.cubin is not the v4 cubin ($(m "$D/tve_conv.cubin"))"
CUR=$(m "$D/tve_rt.py")
if [ "$CUR" = "$V5RT" ] && [ "$(m "$D/tve_conv_v5.cubin")" = "$V5CU" ]; then
  echo "INSTALL5 ALREADY v5 in $D (nothing to do)"; exit 0
fi
[ "$CUR" = "$V4RT" ] || stop "D/tve_rt.py is neither v4 nor v5 ($CUR)"
[ -e "$D/tve_conv_v5.cubin" ] && stop "D/tve_conv_v5.cubin exists but D/tve_rt.py is v4: look before installing"
"$PY" -I -c "import ast,sys; ast.parse(open(sys.argv[1],'rb').read())" "$KIT/tve_rt.py" || stop "kit tve_rt.py: syntax"

echo "INSTALL5 plan for $D: tve_rt.py v4 ($V4RT) -> v5 ($V5RT); + tve_conv_v5.cubin ($V5CU); tve_conv.cubin v4 kept"
if [ $APPLY = 0 ]; then echo "INSTALL5 CHECK_OK (dry, nothing written; add --apply)"; exit 0; fi

TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$KIT/install_$TS.log
{
  echo "install $TS root $ROOT"
  cp -p "$D/tve_rt.py" "$D/tve_rt.py.bak-v4-$TS"
  [ "$(m "$D/tve_rt.py.bak-v4-$TS")" = "$V4RT" ] || stop "backup md5"
  cp "$KIT/tve_conv_v5.cubin" "$D/.tve_conv_v5.cubin.tmp-$TS"
  chown --reference="$D/tve_conv.cubin" "$D/.tve_conv_v5.cubin.tmp-$TS"
  chmod --reference="$D/tve_conv.cubin" "$D/.tve_conv_v5.cubin.tmp-$TS"
  mv "$D/.tve_conv_v5.cubin.tmp-$TS" "$D/tve_conv_v5.cubin"
  cp "$KIT/tve_rt.py" "$D/.tve_rt.py.tmp-$TS"
  chown --reference="$D/tve_conv.cubin" "$D/.tve_rt.py.tmp-$TS"
  chmod --reference="$D/tve_conv.cubin" "$D/.tve_rt.py.tmp-$TS"
  mv "$D/.tve_rt.py.tmp-$TS" "$D/tve_rt.py"
  [ "$(m "$D/tve_rt.py")" = "$V5RT" ] || stop "installed tve_rt.py md5"
  [ "$(m "$D/tve_conv_v5.cubin")" = "$V5CU" ] || stop "installed cubin md5"
  [ "$(m "$D/tve_conv.cubin")" = "$V4CU" ] || stop "v4 cubin changed"
  ls -la "$D"/tve_*
  echo "rollback: $KIT/tve_rollback5.sh $ROOT $TS --apply"
  echo "INSTALL5_DONE $TS (restart the ComfyUI worker(s) of $ROOT to load it)"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
