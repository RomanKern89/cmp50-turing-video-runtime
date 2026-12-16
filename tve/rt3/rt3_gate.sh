#!/bin/bash
# rt3_gate.sh N SHOT MAXMIN [full|rt3only] - GPU gate of RT3 + RT4 (frames on the card), RUNTIME-DRIVER-PLAN 3.1.
# Root, launched only by the main agent, either INSIDE a gpuwin.sh window for card N (MAXMIN must equal the window's;
# the window must hold both renders, see Time below):
#     /home/lmserver/mf1207/ops4k/gpuwin.sh --bg 1 20 RT3 -- /data/ep01/ops4k/RT3/rt3_gate.sh 1 040 20
# or DIRECTLY on card N when no prod run is active (cards taken with studio-cards take, comfyui@N idle and freed);
# MAXMIN is then not a limit (the budget is RT3_GATE_BUDGET, default = what both renders need):
#     setsid nohup env CUDA_VISIBLE_DEVICES=1 DEVCOMFY_ALLOW_NO_WINDOW=1 /data/ep01/ops4k/RT3/rt3_gate.sh 1 040 15 \
#         > /data/ep01/ops4k/RT3/logs/gate_040_direct.log 2>&1 < /dev/null &
# then (CPU only, no card):  /data/ep01/ops4k/RT3/rt3_gate_post.sh /data/ep01/ops4k/RT3/gate_<TS>
# Dev ComfyUI only (:8190) on card N; the prod tree, prod units, flags and V/F are not touched.
# Dev env = prod pass C: the dev instance is started by code/devcomfy_rt3.sh (copy of devcomfy.sh fea37771 +
# DEVCOMFY_ENV_ADD) with the C_ENV block of prod4k.sh (SEEDVR2_RESIDENT=1, SEEDVR2_CACHE_QUANT_BYTES, CMP50_TVE=1) on top
# of the live comfyui@N env, and every start is checked on /proc/<dev pid>/environ (G_ENV_<variant>). Reason: the 4K
# masters were made in pass C, and comfyui@N runs without that drop-in outside a prod run (2026-12-09 02:46Z: stock 040
# took 549 s without it vs 294 s with it, and the rt3 render no longer fit). RT3_GATE_ENV=prod keeps the plain live env;
# RT3_GATE_ENV_EXTRA="K=V K=V" or K=V,K=V (SEEDVR2_*/CMP50_* only) is added on top, e.g. CMP50_TVE6=0,CMP50_TVE_UPFOLD=0 for the
# pre-RT6 output path (the 4K masters in /data/ep01/sr4k were made before RT6). Other CMP50_* vars of comfyui@N (RT6
# drop-ins) are inherited as devcomfy.sh does and listed in the G_ENV line.
#
# Steps:
#   0 preflight (CPU): files, root, window card, plan + master, graphs built (dry), disk for the raw masters
#   1 devcomfy.sh sync (dev tree = prod, verified by devcomfy), then install into the DEV tree (backups first; restored
#     at the end by the trap and checked by md5):
#       comfy/ldm/seedvr/vae.py   <- rt3_patch.py applied to the dev file itself (+ rt3_patch.py --check)
#       custom_nodes/cmp50_rt3_gate/{__init__.py,rt3_core.py,rt3_nodes.py}   (new package, removed afterwards)
#     input: master.mov copied to <dev output>/rt3gate/NNN.mov (LoadVideo "rt3gate/NNN.mov [output]"), removed afterwards
#   2 RT4 bandwidth on the card (rt3_bw.py, < 30 s, before the dev start)
#   3 full:    dev start -> STOCK render -> dev restart (fresh caches and peak counters) -> RT3 render -> dev stop
#     rt3only: dev start -> RT3 render -> dev stop
#   4 dev tree restored, input copy removed -> rt3_verdict.py (PASS/FAIL with numbers). Raw masters are KEPT in
#     /data/ep01/ops4k/RT3/raw for rt3_gate_post.sh (ProRes encode like SaveVideo + packet compare with the prod master
#     /data/ep01/sr4k/NNN/sr.mov), which deletes them.
# Time: every render is capped at RMAX = RT3_GATE_RENDER_MAX (default 600 s) and a render may only use the time that
# leaves the later renders their full RMAX (the stock render can no longer eat the rt3 slot). The budget must hold
# TNEED = 40 + renders x (RMAX + 60) + 150 s (stop/restore/verdict reserve), else G_PRE FAILs before the card is used.
# Budget: RT3_GATE_BUDGET (s) if set, else RT3_GATE_LIMIT (old name), else inside gpuwin MAXMIN*60 - 75 (RMAX then
# defaults to what fits, at most 600), else TNEED. RMAX must also cover the estimate 5 s x window frames + 60 s.
# Measured in pass C env: 040 (68 frames) stock render 294 s -> full ~10.5 min of card time (cap 25 min).
# Env: RT3_GATE_BUDGET, RT3_GATE_RENDER_MAX, RT3_GATE_ENV (C|B|prod), RT3_GATE_LEN (cap window frames), RT3_GATE_HASH=1 (post-LAB hashes,
#      adds one D2H per frame to the RT3 tail), RT3_GATE_SYNC=0 (skip devcomfy sync), RT3_GATE_DEV (dev tree),
#      RT3_GATE_PREFLIGHT=1: CPU-only self check (mock dev tree in the gate dir, install + restore exercised, graphs
#      built but not run; no ComfyUI, no GPU, no sync, root not needed).
# gpuwin.sh passes no custom env to the command: use `-- env RT3_GATE_HASH=1 /data/ep01/ops4k/RT3/rt3_gate.sh ...`.
# Output: /data/ep01/ops4k/RT3/gate_<TS>/ (logs, run_*.json, probes, verdict.json); last line "RT3_GATE PASS|FAIL ...".
set -u
N=${1:-}
SHOT=${2:-}
MAXMIN=${3:-}
MODE=${4:-full}
usage() { echo "usage: rt3_gate.sh N(0|1) SHOT MAXMIN(5-30) [full|rt3only]" >&2; exit 2; }
case "$N" in 0|1) ;; *) usage ;; esac
[[ "$SHOT" =~ ^[0-9]{1,3}$ ]] || usage
[[ "$MAXMIN" =~ ^[0-9]{1,2}$ ]] && [ "$MAXMIN" -ge 5 ] && [ "$MAXMIN" -le 30 ] || usage
case "$MODE" in full|rt3only) ;; *) usage ;; esac
KEY=$(printf '%03d' "$((10#$SHOT))")
RT3=/data/ep01/ops4k/RT3
CODE=$RT3/code
OPS=/home/lmserver/mf1207/ops4k
REALDEV=/opt/ai/ComfyUI-dev
PRE=${RT3_GATE_PREFLIGHT:-0}
GLEN=${RT3_GATE_LEN:-0}
HASH=${RT3_GATE_HASH:-0}
SYNC=${RT3_GATE_SYNC:-1}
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
RAWD=$RT3/raw
VARIANTS="stock rt3"
[ "$MODE" = rt3only ] && VARIANTS="rt3"
NVAR=$(echo $VARIANTS | wc -w)
# ---- time budget (see Time in the header)
RESERVE=150
INWIN=0
[ "${GPUWIN_CARD:-}" = "$N" ] && [ -d "${GPUWIN_FLAGDIR:-/data/ep01}/gpuwin.lock.g$N" ] && INWIN=1
WINLIM=$((MAXMIN * 60 - 75))
if [ -n "${RT3_GATE_RENDER_MAX:-}" ]; then
  RMAX=$RT3_GATE_RENDER_MAX
elif [ "$INWIN" = 1 ]; then
  RMAX=$(( (WINLIM - 40 - RESERVE) / NVAR - 60 ))
  [ "$RMAX" -gt 600 ] && RMAX=600
  [ "$RMAX" -lt 0 ] && RMAX=0   # G_PRE then reports the window as too short
else
  RMAX=600
fi
[[ "$RMAX" =~ ^[0-9]+$ ]] || usage
TNEED=$((40 + NVAR * (RMAX + 60) + RESERVE))
if [ -n "${RT3_GATE_BUDGET:-}" ]; then
  LIMIT=$RT3_GATE_BUDGET
elif [ -n "${RT3_GATE_LIMIT:-}" ]; then
  LIMIT=$RT3_GATE_LIMIT
elif [ "$INWIN" = 1 ]; then
  LIMIT=$WINLIM
else
  LIMIT=$TNEED
fi
[[ "$LIMIT" =~ ^[0-9]+$ ]] || usage
# ---- dev env profile (see the header): prod4k.sh pass block on top of the live comfyui@N env
ENVPROF=${RT3_GATE_ENV:-C}
case "$ENVPROF" in C|B|prod) ;; *) usage ;; esac
PROD4K=/home/lmserver/mf1207/prod4k.sh
DEVC_ORIG_MD5=fea37771d88d3f8adec55ed177930619
ENVADD=""
VENV=/data/ai-venv-cu130/bin/python
PY=$VENV
[ "$(id -u)" = 0 ] || PY=python3
T0=$(date +%s)
DEVUP=0
INSTALLED=0
RESTORED=0
FINAL=0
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
devc() {   # start: the RT3 copy with the env profile; sync/stop/status: devcomfy.sh itself
  if [ "${2:-}" = start ]; then
    DEVCOMFY_ENV_ADD="$ENVADD" "$CODE/devcomfy_rt3.sh" "$@" >> "$G/devcomfy.log" 2>&1
  else
    "$OPS/devcomfy.sh" "$@" >> "$G/devcomfy.log" 2>&1
  fi
  local rc=$?
  tail -n 1 "$G/devcomfy.log" | sed "s/^/  devcomfy $*: /"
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
    devc "$N" stop
    DEVUP=0
  fi
  restore_dev
  rm -f "$INCOPY"
  rmdir "$(dirname "$INCOPY")" 2>/dev/null
  chown -R lmserver:lmserver "$G" 2>/dev/null
}
on_exit() {   # every exit: clean up; an early exit still ends with a verdict line
  cleanup
  if [ "$FINAL" != 1 ]; then
    local f
    f=$(grep $'\tFAIL\t' "$CHK" 2>/dev/null | cut -f1 | tr '\n' ' ')
    if [ "$PRE" = 1 ]; then
      echo "RT3_GATE_PREFLIGHT FAIL (stopped early: ${f:-no check recorded}) dir=$G"
    else
      echo "RT3_GATE FAIL mode=$MODE shot=$KEY stopped early: ${f:-no check recorded} (dir $G)"
    fi
  fi
}
trap on_exit EXIT
trap 'say "signal: cleaning up"; exit 11' TERM INT HUP

render() {  # variant, number of renders after it (each of them keeps its full RMAX + 60 s)
  local v=$1 after=${2:-0} budget rc lenarg=() hasharg=()
  budget=$(($(left) - RESERVE - after * (RMAX + 60)))
  [ "$budget" -gt "$RMAX" ] && budget=$RMAX
  if [ "$budget" -lt 120 ]; then
    chk "G_TIME_$v" FAIL "only ${budget}s left for the $v render (after it: $after render(s) x $((RMAX + 60))s kept)"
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

say "RT3 gate start card=$N shot=$KEY mode=$MODE CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-}] wid=${GPUWIN_WID:-?} in_window=$INWIN maxmin=$MAXMIN limit=${LIMIT}s (need ${TNEED}s, render cap ${RMAX}s) env=$ENVPROF dir=$G preflight=$PRE"
# ---------------------------------------------------------------- 0 preflight (CPU)
for f in rt3_core.py rt3_nodes.py rt3_blend_block.py rt3_patch.py rt3_gate_init.py rt3_gate_run.py rt3_bw.py rt3_verdict.py \
    rt3_master_cmp.py rt3_envcheck.py devcomfy_rt3.sh; do
  [ -f "$CODE/$f" ] || { chk G_PRE FAIL "missing $CODE/$f"; exit 1; }
done
[ -x "$CODE/devcomfy_rt3.sh" ] || { chk G_PRE FAIL "$CODE/devcomfy_rt3.sh is not executable"; exit 1; }
[ -f /data/ep01/wan/$KEY/master.mov ] || { chk G_PRE FAIL "no master /data/ep01/wan/$KEY/master.mov"; exit 1; }
[ "$LIMIT" -ge 300 ] || { chk G_PRE FAIL "limit ${LIMIT}s too short"; exit 1; }
[ "$LIMIT" -ge "$TNEED" ] || { chk G_PRE FAIL "budget ${LIMIT}s < needed ${TNEED}s ($NVAR render(s) x (cap ${RMAX}s + 60 s) + 190 s): raise RT3_GATE_BUDGET (or the window), or lower RT3_GATE_RENDER_MAX"; exit 1; }
[ "$INWIN" = 0 ] || [ "$LIMIT" -le "$WINLIM" ] || { chk G_PRE FAIL "budget ${LIMIT}s outlives the gpuwin window (${WINLIM}s)"; exit 1; }
DEVC_MD5=$(md5 "$OPS/devcomfy.sh")
[ "$DEVC_MD5" = "$DEVC_ORIG_MD5" ] \
  || { chk G_PRE FAIL "devcomfy.sh is $DEVC_MD5 but code/devcomfy_rt3.sh is a copy of $DEVC_ORIG_MD5: refresh the copy first"; exit 1; }
if [ "$ENVPROF" != prod ]; then
  ENVADD=$(python3 -B "$CODE/rt3_envcheck.py" --prod4k "$PROD4K" --pass "$ENVPROF" 2>&1) \
    || { chk G_PRE FAIL "env profile $ENVPROF from $PROD4K: $ENVADD"; exit 1; }
fi
RT3_GATE_ENV_EXTRA=${RT3_GATE_ENV_EXTRA:-}
RT3_GATE_ENV_EXTRA=${RT3_GATE_ENV_EXTRA//,/ }   # commas allowed as separators (no quoting needed on a command line)
if [ -n "$RT3_GATE_ENV_EXTRA" ]; then   # e.g. "CMP50_TVE6=0 CMP50_TVE_UPFOLD=0" (later entries win)
  # shellcheck disable=SC2086
  r=$(python3 -B "$CODE/rt3_envcheck.py" --validate $RT3_GATE_ENV_EXTRA 2>&1) \
    || { chk G_PRE FAIL "RT3_GATE_ENV_EXTRA: $r"; exit 1; }
  merged=""
  for kv in $ENVADD $RT3_GATE_ENV_EXTRA; do   # later entries replace earlier ones with the same key
    merged="$(for x in $merged; do [ "${x%%=*}" = "${kv%%=*}" ] || printf '%s ' "$x"; done)$kv "
  done
  ENVADD=$(echo $merged)
fi
say "dev env profile $ENVPROF: [${ENVADD:-live comfyui@$N env only}] (prod4k.sh $(md5 "$PROD4K" | cut -c1-8), devcomfy.sh $(echo "$DEVC_MD5" | cut -c1-8))"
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
mkdir -p "$RAWD" && chown lmserver:lmserver "$RAWD" || { chk G_PRE FAIL "cannot create $RAWD"; exit 1; }
RAWB=$RAWD/rt3g_${TS}_$KEY
for v in $VARIANTS; do
  lenarg=()
  [ "$GLEN" -gt 0 ] && lenarg=(--len "$GLEN")
  "$PY" -B "$CODE/rt3_gate_run.py" "$v" "$KEY" "$G" "$RAWB" "${lenarg[@]}" --dry > "$G/dry_$v.log" 2>&1 \
    || { chk G_PRE FAIL "graph $v: $(tail -n 2 "$G/dry_$v.log")"; exit 1; }
  grep DRY "$G/dry_$v.log" | cut -c1-400 | sed "s/^/  /"
done
NEED=$("$PY" -c "
import json, sys
g = json.load(open(sys.argv[1]))
L = [n['inputs']['length'] for n in g.values() if n['class_type'] == 'ImageFromBatch'][0]
print((3 * L - 2) * 2560 * 1440 * 6 * int(sys.argv[2]) + (8 << 30))" "$G/graph_rt3.json" "$(echo $VARIANTS | wc -w)") \
  || { chk G_PRE FAIL "cannot size the raw masters"; exit 1; }
AVAIL=$(df -B1 --output=avail "$RAWD" | tail -n 1 | tr -d ' ')
[ "$AVAIL" -gt "$NEED" ] || { chk G_PRE FAIL "disk: $RAWD has $AVAIL B, need $NEED B (raw masters + 8 GiB)"; exit 1; }
WFR=$("$PY" -c "
import json, sys
g = json.load(open(sys.argv[1]))
print([n['inputs']['length'] for n in g.values() if n['class_type'] == 'ImageFromBatch'][0])" "$G/graph_rt3.json") \
  || { chk G_PRE FAIL "cannot read the window length"; exit 1; }
EST=$((5 * WFR + 60))
[ "$RMAX" -ge "$EST" ] \
  || { chk G_PRE FAIL "render cap ${RMAX}s < estimate ${EST}s (5 s x $WFR window frames + 60 s): raise RT3_GATE_RENDER_MAX (or the window)"; exit 1; }
"$PY" - "$G/meta.json" "$N" "$KEY" "$LIMIT" "$GLEN" "$HASH" "$RAWB" "$TS" "$DEV" "$MODE" "$CODE" "$MAXMIN" \
    "$RMAX" "$TNEED" "$INWIN" "$ENVPROF" "$ENVADD" "$PROD4K" "$OPS/devcomfy.sh" <<'EOF'
import hashlib, json, os, sys
o, n, key, limit, glen, hsh, rawb, ts, dev, mode, code, maxmin, rmax, tneed, inwin, envprof, envadd, prod4k, devc = sys.argv[1:]
md = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
files = ["rt3_core.py", "rt3_nodes.py", "rt3_blend_block.py", "rt3_patch.py", "rt3_gate_init.py", "rt3_gate_run.py",
         "rt3_bw.py", "rt3_verdict.py", "rt3_master_cmp.py", "rt3_envcheck.py", "devcomfy_rt3.sh"]
json.dump({"card": int(n), "shot": key, "mode": mode, "maxmin": int(maxmin), "limit": int(limit), "len": int(glen),
           "render_max": int(rmax), "budget_need": int(tneed), "in_window": inwin == "1",
           "env_profile": envprof, "env_add": envadd.split(), "prod4k_md5": md(prod4k), "devcomfy_md5": md(devc),
           "hash": hsh == "1", "raw_base": rawb, "ts": ts, "dev": dev,
           "code_md5": {f: md(os.path.join(code, f)) for f in files},
           "dev_vae_md5_before": md(os.path.join(dev, "comfy/ldm/seedvr/vae.py")),
           "prod_vae_md5": md("/opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py"),
           "sr4k_md5": md("/home/lmserver/mf1207/sr4k.py"), "cmp50_video_md5": md("/data/studio-video/bin/cmp50_video.py"),
           "port": 8190}, open(o, "w"), indent=1)
EOF
chk G_PRE PASS "files, plan, master, graphs ($VARIANTS) built; raw masters in $RAWD ($((NEED >> 30)) GiB needed, $((AVAIL >> 30)) GiB free); budget ${LIMIT}s >= need ${TNEED}s, render cap ${RMAX}s >= estimate ${EST}s ($WFR frames); env $ENVPROF"

# ---------------------------------------------------------------- 1 sync + install
if [ "$PRE" != 1 ] && [ "$SYNC" = 1 ]; then
  devc sync
  grep -q "SYNC OK" "$G/devcomfy.log" || { chk G_SYNC FAIL "devcomfy.sh sync failed (see $G/devcomfy.log)"; exit 1; }
  chk G_SYNC PASS "dev tree = prod (devcomfy rsync dry-run: 0 differences); vae.py $(md5 "$VAE")"
fi
install_dev || { chk G_INSTALL FAIL "install into $DEV failed (see $G/patch.log)"; exit 1; }
chk G_INSTALL PASS "vae.py $(md5 "$G/devbak/vae.py") -> $(md5 "$VAE"), package cmp50_rt3_gate"
mkdir -p "$(dirname "$INCOPY")" && cp "/data/ep01/wan/$KEY/master.mov" "$INCOPY" || { chk G_INPUT FAIL "cannot copy the master"; exit 1; }
if [ "$PRE" = 1 ]; then
  restore_dev
  RC=0
  grep -q $'\tFAIL\t' "$CHK" && RC=1
  FINAL=1
  say "RT3_GATE_PREFLIGHT $([ $RC = 0 ] && echo PASS || echo FAIL) dir=$G"
  exit $RC
fi

# ---------------------------------------------------------------- 2 RT4 bandwidth (card N, before the dev start)
timeout 120 "$PY" -B "$CODE/rt3_bw.py" "$G/bw.json" "$CODE" > "$G/bw.log" 2>&1
say "bandwidth rc=$?: $(tail -n 1 "$G/bw.log" | cut -c1-300)"

# ---------------------------------------------------------------- 3 renders
PREV=0
AFTER=$NVAR
for v in $VARIANTS; do
  AFTER=$((AFTER - 1))
  if [ "$PREV" != 0 ]; then
    chk G_RENDER FAIL "previous render rc=$PREV: $v render skipped"
    break
  fi
  devc "$N" start || { chk G_DEV FAIL "dev start failed (see $G/devcomfy.log)"; exit 1; }
  DEVUP=1
  DPID=$(grep -o 'DEVCOMFY UP pid=[0-9]*' "$G/devcomfy.log" | tail -n 1 | cut -d= -f2)
  if [ -n "$ENVADD" ]; then
    # shellcheck disable=SC2086
    ENVR=$(python3 -B "$CODE/rt3_envcheck.py" --pid "${DPID:-0}" $ENVADD 2>&1)
    case "$ENVR" in
      "ENVCHECK PASS"*) chk "G_ENV_$v" PASS "dev pid $DPID started with prod pass $ENVPROF env: ${ENVR#ENVCHECK PASS }" ;;
      *) chk "G_ENV_$v" FAIL "dev pid ${DPID:-?} env is not prod pass $ENVPROF: $ENVR"; exit 1 ;;
    esac
  fi
  miss=$(registered) || { chk G_DEV FAIL "dev ComfyUI does not know $miss (custom node import failed? see the dev log)"; exit 1; }
  render "$v" "$AFTER"
  PREV=$?
  devc "$N" stop
  DEVUP=0
done

# ---------------------------------------------------------------- 4 restore + verdict
cleanup
"$PY" -B "$CODE/rt3_verdict.py" "$G" "$RAWB" "$MODE" > "$G/verdict.log" 2>&1
VRC=$?
cat "$G/verdict.log"
RC=$VRC
grep -q $'\tFAIL\t' "$CHK" && RC=1
chown -R lmserver:lmserver "$G" 2>/dev/null
LAST=$(tail -n 1 "$G/verdict.log")
if [ "$RC" != 0 ] && [ "$VRC" = 0 ]; then
  LAST="RT3_GATE FAIL (gate step failed: $(grep $'\tFAIL\t' "$CHK" | cut -f1 | tr '\n' ' ')) ${LAST#RT3_GATE PASS }"
fi
say "raw masters kept for the post step: $(ls "${RAWB}"_* 2>/dev/null | tr '\n' ' ')"
say "next, OUTSIDE the window: $RT3/rt3_gate_post.sh $G"
say "elapsed $(( $(date +%s) - T0 ))s"
FINAL=1
echo "$LAST"
exit $RC
