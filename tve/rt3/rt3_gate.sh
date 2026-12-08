#!/bin/bash
# rt3_gate.sh N SHOT - GPU gate of RT3 + RT4 (frames on the card), RUNTIME-DRIVER-PLAN 3.1 / PERF-PROGRAM-2026-12-08.
# Runs INSIDE a gpuwin.sh window for card N (root), launched only by the main agent:
#     /home/lmserver/mf1207/ops4k/gpuwin.sh --bg N 20 RT3 -- /data/ep01/ops4k/RT3/rt3_gate.sh N 040
# Dev ComfyUI only (:8190, devcomfy.sh) on card N; the prod tree, prod units, flags and V/F are not touched.
#
# Steps:
#   0 preflight (CPU): files, root, window card, plan + master, RAM for the raw masters, both graphs built (dry)
#   1 install into the DEV tree (backups first; restored at the end by the trap and checked by md5):
#       comfy/ldm/seedvr/vae.py   <- rt3_patch.py applied to the dev file itself (+ rt3_patch.py --check)
#       custom_nodes/cmp50_rt3_gate/{__init__.py,rt3_core.py,rt3_nodes.py}   (new package, removed afterwards)
#     input: master.mov copied to <dev output>/rt3gate/NNN.mov (LoadVideo "rt3gate/NNN.mov [output]"), removed afterwards
#   2 RT4 bandwidth on the card (rt3_bw.py, < 30 s, before the dev start)
#   3 dev start -> STOCK render -> dev restart (fresh caches and peak counters) -> RT3 render -> dev stop
#   4 dev tree restored, input copy removed -> rt3_verdict.py (PASS/FAIL with numbers) -> raw masters deleted
# Every render gets `timeout` = time left - reserve, so the gate reaches stop/restore before the window limit.
#
# Card time: the window is ~4.7 s/frame per render (P0) x 2 renders + ~4 min fixed. Shot 040 (68 frames): ~15 min ->
# MAXMIN 20 (default limit 1140 s). The longest windows (095/098/156, ~104-112 frames): ~22 min -> MAXMIN 26 with
# RT3_GATE_LIMIT=1500, or cap the window with RT3_GATE_LEN.
# Env: RT3_GATE_LIMIT (s of command time, default 1140), RT3_GATE_LEN (cap window frames), RT3_GATE_HASH=1 (post-LAB
#      hashes too; slows the RT3 tail by one D2H per frame), RT3_GATE_RAW (raw master dir; default /dev/shm/cmp50sr when
#      MemAvailable >= 40 GB, else /data/ep01/ops4k/RT3/raw), RT3_GATE_KEEP_RAW=1, RT3_GATE_DEV (dev tree),
#      RT3_GATE_PREFLIGHT=1: CPU-only self check (mock dev tree made in the gate dir, install + restore exercised, both
#      graphs built but not run; no ComfyUI, no GPU, not root needed).
# Output: /data/ep01/ops4k/RT3/gate_<TS>/ (logs, run_*.json, probes, verdict.json); last line "RT3_GATE PASS|FAIL ...".
set -u
N=${1:-}
SHOT=${2:-}
case "$N" in 0|1) ;; *) echo "usage: rt3_gate.sh N(0|1) SHOT" >&2; exit 2 ;; esac
[[ "$SHOT" =~ ^[0-9]{1,3}$ ]] || { echo "usage: rt3_gate.sh N(0|1) SHOT" >&2; exit 2; }
KEY=$(printf '%03d' "$((10#$SHOT))")
RT3=/data/ep01/ops4k/RT3
CODE=$RT3/code
OPS=/home/lmserver/mf1207/ops4k
REALDEV=/opt/ai/ComfyUI-dev
PRE=${RT3_GATE_PREFLIGHT:-0}
LIMIT=${RT3_GATE_LIMIT:-1140}
GLEN=${RT3_GATE_LEN:-0}
HASH=${RT3_GATE_HASH:-0}
PORT=8190
DEVOUT=/data/comfy-out/2
TS=$(date -u +%Y%m%dT%H%M%SZ)
G=$RT3/gate_$TS
[ "$PRE" = 1 ] && G=$RT3/preflight_$TS
DEV=${RT3_GATE_DEV:-$REALDEV}
[ "$PRE" = 1 ] && DEV=$G/mockdev
VAE=$DEV/comfy/ldm/seedvr/vae.py
PKG=$DEV/custom_nodes/cmp50_rt3_gate
INCOPY=$DEVOUT/rt3gate/$KEY.mov
[ "$PRE" = 1 ] && INCOPY=$G/mockout/rt3gate/$KEY.mov
VENV=/data/ai-venv-cu130/bin/python
PY=$VENV
[ "$(id -u)" = 0 ] || PY=python3
T0=$(date +%s)
DEVUP=0
INSTALLED=0
RESTORED=0
mkdir -p "$G/devbak" || exit 1
CHK=$G/gate_checks.tsv
: > "$CHK"

say() { echo "$(date -u +%T) [rt3gate] $*"; }
chk() {  # name PASS|FAIL detail
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$CHK"
  say "CHECK $1 $2 $3"
}
left() { echo $((LIMIT - ($(date +%s) - T0))); }
md5() { [ -e "$1" ] && md5sum "$1" | cut -c1-32 || echo absent; }
devc() {
  "$OPS/devcomfy.sh" "$N" "$1" >> "$G/devcomfy.log" 2>&1
  local rc=$?
  tail -n 1 "$G/devcomfy.log" | sed "s/^/  devcomfy $1: /"
  return $rc
}
registered() {
  local c
  for c in Cmp50RT3ImageScaleBy Cmp50RT3VAEEncodeTiled Cmp50RT3VAEDecodeTiled Cmp50RT3Tail Cmp50RT3DumpStock Cmp50RT3Probe; do
    curl -sf -m 10 "http://127.0.0.1:$PORT/object_info/$c" 2>/dev/null | grep -q "\"$c\"" || { echo "$c"; return 1; }
  done
  return 0
}

install_dev() {
  cp -p "$VAE" "$G/devbak/vae.py" || return 1
  printf 'vae.py %s\npkg %s\n' "$(md5 "$VAE")" "$([ -e "$PKG" ] && echo present || echo absent)" > "$G/devbak/before.txt"
  if [ -e "$PKG" ]; then say "refuse: $PKG already exists (a previous gate did not clean up?)"; return 1; fi
  INSTALLED=1
  "$PY" -B "$CODE/rt3_patch.py" --in "$VAE" --out "$G/vae_rt3.py" --block "$CODE/rt3_blend_block.py" > "$G/patch.log" 2>&1 \
    || { cat "$G/patch.log"; return 1; }
  "$PY" -B "$CODE/rt3_patch.py" --check "$G/vae_rt3.py" >> "$G/patch.log" 2>&1 || { cat "$G/patch.log"; return 1; }
  "$PY" -B -c "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')" "$G/vae_rt3.py" || return 1
  cp "$G/vae_rt3.py" "$VAE.rt3tmp" && chmod --reference="$VAE" "$VAE.rt3tmp" && chown --reference="$VAE" "$VAE.rt3tmp" \
    && mv -f "$VAE.rt3tmp" "$VAE" || return 1
  mkdir "$PKG" && cp "$CODE/rt3_gate_init.py" "$PKG/__init__.py" && cp "$CODE/rt3_core.py" "$CODE/rt3_nodes.py" "$PKG/" || return 1
  chown -R --reference="$DEV/custom_nodes" "$PKG" 2>/dev/null
  "$PY" -B -c "import sys
for p in sys.argv[1:]:
    compile(open(p, encoding='utf-8').read(), p, 'exec')" "$PKG/__init__.py" "$PKG/rt3_core.py" "$PKG/rt3_nodes.py" || return 1
  say "dev installed: vae.py $(md5 "$G/devbak/vae.py") -> $(md5 "$VAE"); package $PKG: rt3_core $(md5 "$PKG/rt3_core.py") rt3_nodes $(md5 "$PKG/rt3_nodes.py")"
  return 0
}

restore_dev() {
  [ "$INSTALLED" = 1 ] && [ "$RESTORED" = 0 ] || return 0
  RESTORED=1
  local ok=1 bv
  cp -p "$G/devbak/vae.py" "$VAE.rt3tmp" && mv -f "$VAE.rt3tmp" "$VAE" || ok=0
  rm -rf "$PKG"
  bv=$(awk '$1 == "vae.py" {print $2}' "$G/devbak/before.txt")
  if [ "$ok" = 1 ] && [ "$(md5 "$VAE")" = "$bv" ] && [ ! -e "$PKG" ]; then
    chk G_RESTORE PASS "dev tree back: vae.py $bv, package removed"
  else
    chk G_RESTORE FAIL "dev tree NOT restored: vae.py $(md5 "$VAE") (want $bv), package $([ -e "$PKG" ] && echo present || echo absent); backup in $G/devbak"
  fi
}

cleanup() {
  if [ "$DEVUP" = 1 ]; then
    devc stop
    DEVUP=0
  fi
  restore_dev
  rm -f "$INCOPY"
  rmdir "$(dirname "$INCOPY")" 2>/dev/null
  chown -R lmserver:lmserver "$G" 2>/dev/null
}
trap cleanup EXIT
trap 'say "signal: cleaning up"; exit 11' TERM INT HUP

render() {  # variant
  local v=$1 budget rc lenarg=() hasharg=()
  budget=$(($(left) - 150))
  if [ "$budget" -lt 120 ]; then
    chk "G_TIME_$v" FAIL "only ${budget}s left for the $v render"
    return 99
  fi
  [ "$GLEN" -gt 0 ] && lenarg=(--len "$GLEN")
  [ "$HASH" = 1 ] && hasharg=(--hash)
  say "render $v (timeout ${budget}s)"
  timeout $((budget + 30)) "$PY" -B "$CODE/rt3_gate_run.py" "$v" "$KEY" "$G" "$RAWB" "${lenarg[@]}" "${hasharg[@]}" \
    --timeout "$budget" > "$G/run_$v.log" 2>&1
  rc=$?
  curl -s -m 10 "http://127.0.0.1:$PORT/history" > "$G/hist_$v.json" 2>/dev/null
  grep -E 'rt3run' "$G/run_$v.log" | tail -n 40 | cut -c1-220 | sed "s/^/  /"
  say "render $v rc=$rc"
  return $rc
}

say "RT3 gate start card=$N shot=$KEY CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-}] wid=${GPUWIN_WID:-?} limit=${LIMIT}s dir=$G preflight=$PRE"
# ---------------------------------------------------------------- 0 preflight (CPU)
for f in rt3_core.py rt3_nodes.py rt3_blend_block.py rt3_patch.py rt3_gate_init.py rt3_gate_run.py rt3_bw.py rt3_verdict.py; do
  [ -f "$CODE/$f" ] || { chk G_PRE FAIL "missing $CODE/$f"; exit 1; }
done
[ -f /data/ep01/wan/$KEY/master.mov ] || { chk G_PRE FAIL "no master /data/ep01/wan/$KEY/master.mov"; exit 1; }
if [ "$PRE" = 1 ]; then
  mkdir -p "$G/mockdev/comfy/ldm/seedvr" "$G/mockdev/custom_nodes" "$G/mockout/rt3gate" || exit 1
  cp -p "$REALDEV/comfy/ldm/seedvr/vae.py" "$VAE" || { chk G_PRE FAIL "cannot copy the dev vae.py"; exit 1; }
else
  [ "$(id -u)" = 0 ] || { chk G_PRE FAIL "must run as root (inside gpuwin.sh)"; exit 1; }
  [ "${CUDA_VISIBLE_DEVICES:-x}" = "$N" ] || { chk G_PRE FAIL "CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-}] is not card $N (run inside gpuwin.sh $N)"; exit 1; }
  [ -x "$OPS/devcomfy.sh" ] || { chk G_PRE FAIL "no $OPS/devcomfy.sh"; exit 1; }
  if curl -sf -m 3 "http://127.0.0.1:$PORT/system_stats" > /dev/null 2>&1; then
    chk G_PRE FAIL "a ComfyUI already answers on :$PORT (dev left running by someone else?)"
    exit 1
  fi
fi
MEMAV=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ -n "${RT3_GATE_RAW:-}" ]; then
  RAWD=$RT3_GATE_RAW
elif [ "$MEMAV" -ge 40 ]; then
  RAWD=/dev/shm/cmp50sr
else
  RAWD=$RT3/raw
fi
[ "$PRE" = 1 ] && RAWD=$RT3/raw
mkdir -p "$RAWD" || { chk G_PRE FAIL "cannot create $RAWD"; exit 1; }
RAWB=$RAWD/rt3g_${TS}_$KEY
for v in stock rt3; do
  lenarg=()
  [ "$GLEN" -gt 0 ] && lenarg=(--len "$GLEN")
  "$PY" -B "$CODE/rt3_gate_run.py" "$v" "$KEY" "$G" "$RAWB" "${lenarg[@]}" --dry > "$G/dry_$v.log" 2>&1 \
    || { chk G_PRE FAIL "graph $v: $(tail -n 2 "$G/dry_$v.log")"; exit 1; }
  grep DRY "$G/dry_$v.log" | cut -c1-400 | sed "s/^/  /"
done
"$PY" - "$G/meta.json" "$N" "$KEY" "$LIMIT" "$GLEN" "$HASH" "$RAWB" "$TS" "$DEV" "$MEMAV" "$CODE" "$REALDEV" <<'EOF'
import hashlib, json, os, sys
o, n, key, limit, glen, hsh, rawb, ts, dev, memav, code, realdev = sys.argv[1:]
md = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
files = ["rt3_core.py", "rt3_nodes.py", "rt3_blend_block.py", "rt3_patch.py", "rt3_gate_init.py", "rt3_gate_run.py",
         "rt3_bw.py", "rt3_verdict.py"]
json.dump({"card": int(n), "shot": key, "limit": int(limit), "len": int(glen), "hash": hsh == "1", "raw_base": rawb,
           "ts": ts, "dev": dev, "mem_available_gb": int(memav), "code_md5": {f: md(os.path.join(code, f)) for f in files},
           "dev_vae_md5": md(os.path.join(dev, "comfy/ldm/seedvr/vae.py")),
           "prod_vae_md5": md("/opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py"),
           "sr4k_md5": md("/home/lmserver/mf1207/sr4k.py"), "cmp50_video_md5": md("/data/studio-video/bin/cmp50_video.py"),
           "port": 8190}, open(o, "w"), indent=1)
EOF
chk G_PRE PASS "files, plan, master, both graphs built; raw masters in $RAWD (MemAvailable ${MEMAV} GB); dev vae.py $(md5 "$VAE")"

# ---------------------------------------------------------------- 1 install
install_dev || { chk G_INSTALL FAIL "install into $DEV failed (see $G/patch.log)"; exit 1; }
chk G_INSTALL PASS "vae.py $(md5 "$G/devbak/vae.py") -> $(md5 "$VAE"), package cmp50_rt3_gate"
mkdir -p "$(dirname "$INCOPY")" && cp "/data/ep01/wan/$KEY/master.mov" "$INCOPY" || { chk G_INPUT FAIL "cannot copy the master"; exit 1; }
if [ "$PRE" = 1 ]; then
  restore_dev
  RC=0
  grep -q $'\tFAIL\t' "$CHK" && RC=1
  say "RT3_GATE_PREFLIGHT $([ $RC = 0 ] && echo PASS || echo FAIL) dir=$G"
  exit $RC
fi

# ---------------------------------------------------------------- 2 RT4 bandwidth (card N, before the dev start)
timeout 120 "$PY" -B "$CODE/rt3_bw.py" "$G/bw.json" "$CODE" > "$G/bw.log" 2>&1
say "bandwidth rc=$?: $(tail -n 1 "$G/bw.log" | cut -c1-300)"

# ---------------------------------------------------------------- 3 renders
devc start || { chk G_DEV FAIL "dev start failed (see $G/devcomfy.log)"; exit 1; }
DEVUP=1
miss=$(registered) || { chk G_DEV FAIL "dev ComfyUI does not know $miss (custom node import failed? see the dev log)"; exit 1; }
render stock
RS=$?
devc stop
DEVUP=0
if [ "$RS" = 0 ]; then
  devc start || { chk G_DEV FAIL "dev restart failed"; exit 1; }
  DEVUP=1
  registered > /dev/null || { chk G_DEV FAIL "RT3 nodes missing after the restart"; exit 1; }
  render rt3
  devc stop
  DEVUP=0
else
  chk G_RENDER FAIL "stock render rc=$RS: RT3 render skipped"
fi

# ---------------------------------------------------------------- 4 restore + verdict
cleanup
"$PY" -B "$CODE/rt3_verdict.py" "$G" "$RAWB" > "$G/verdict.log" 2>&1
VRC=$?
cat "$G/verdict.log"
if [ "${RT3_GATE_KEEP_RAW:-0}" = 1 ] && [ "$RAWD" != /dev/shm/cmp50sr ]; then
  say "raw masters kept: $RAWB_*"
else
  rm -f "${RAWB}"_stock.rgb48 "${RAWB}"_stock.json "${RAWB}"_rt3.rgb48 "${RAWB}"_rt3.json "${RAWB}"_rt3.rt3hash.json \
    "${RAWB}"_stock.rgb48.part "${RAWB}"_rt3.rgb48.part
  rmdir /dev/shm/cmp50sr 2>/dev/null
fi
RC=$VRC
grep -q $'\tFAIL\t' "$CHK" && RC=1
chown -R lmserver:lmserver "$G" 2>/dev/null
LAST=$(tail -n 1 "$G/verdict.log")
if [ "$RC" != 0 ] && [ "$VRC" = 0 ]; then
  LAST="RT3_GATE FAIL (gate step failed: $(grep $'\tFAIL\t' "$CHK" | cut -f1 | tr '\n' ' ')) ${LAST#RT3_GATE PASS }"
fi
say "elapsed $(( $(date +%s) - T0 ))s"
echo "$LAST"
exit $RC
