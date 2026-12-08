# s2_d1lib.sh - shared part of s2_deploy.sh / s2_rollback.sh (D1 of S1+S2, PERF-PROGRAM-2026-12-08). Sourced, not run.
# Every path and command is overridable for the mock test; mock values on the LIVE flag dir are refused.
D1_FLAGDIR=${S2D_FLAGDIR:-/data/ep01}
D1_LIVE=/data/ep01
D1_M=${S2D_M:-/home/lmserver/mf1207}
D1_COMFY=${S2D_COMFY:-/opt/ai/ComfyUI}
D1_STAGE=${S2D_STAGE:-/data/ep01/ops4k/S2/stage}
D1_RBROOT=${S2D_RBROOT:-/data/ep01/ops4k}
D1_SYSTEMCTL=${S2D_SYSTEMCTL:-systemctl}
D1_PORT_BASE=${S2D_PORT_BASE:-8188}
D1_PROD_UNIT=${S2D_PROD_UNIT:-ep01-prod4k}
D1_PROD_LOG=${S2D_PROD_LOG:-/data/ep01/prod4k.log}
D1_VFSET=${S2D_VFSET:-python3 $D1_M/vfset.py}
D1_VERIFY=${S2D_VERIFY:-/data/ep01/ops4k/S1/verify_masters.py}
D1_SR4K_ROOT=${S2D_SR4K_ROOT:-/data/ep01/sr4k}
D1_IDLE_TO=${S2D_IDLE_TIMEOUT:-1500}
D1_STATS_TO=${S2D_STATS_TIMEOUT:-300}
D1_FIRST_TO=${S2D_FIRST_TIMEOUT:-1800}
D1_VERIFY_WAIT=${S2D_VERIFY_WAIT:-900}
D1_MOCK=${S2D_MOCK:-0}
D1_ENVKEYS='^(SEEDVR2_[A-Z_]*|CMP50_[A-Z_]*|TVE_[A-Z_]*|CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF|LD_LIBRARY_PATH)='

d1_say() { echo "$(date -u +%FT%TZ) [${D1_TAG:-d1}] $*"; }
d1_mock_guard() {
  if [ "$D1_MOCK" = 1 ] && [ "$(readlink -f "$D1_FLAGDIR")" = "$D1_LIVE" ]; then
    d1_say "REFUSE: S2D_MOCK=1 on the live flag dir $D1_LIVE"
    exit 4
  fi
  if [ "$D1_MOCK" != 1 ] && [ "$(readlink -f "$D1_FLAGDIR")" != "$D1_LIVE" ]; then
    d1_say "REFUSE: flag dir $D1_FLAGDIR is not the live one: mock runs must set S2D_MOCK=1"
    exit 4
  fi
}
d1_md5() { if [ -e "$1" ]; then md5sum "$1" | cut -c1-32; else echo absent; fi; }
d1_dst() { local p=$1; p=${p//@M@/$D1_M}; p=${p//@COMFY@/$D1_COMFY}; echo "$p"; }
d1_pid() { $D1_SYSTEMCTL show -p MainPID --value "comfyui@$1" 2>/dev/null; }
d1_env() {  # PID -> the env lines that must survive a restart (sorted)
  [ -r "/proc/$1/environ" ] || { echo "<no /proc/$1/environ>"; return; }
  tr '\0' '\n' < "/proc/$1/environ" | grep -E "$D1_ENVKEYS" | sort
}
d1_url() { echo "http://127.0.0.1:$((D1_PORT_BASE + $1))"; }
d1_stats() { curl -sf -m 3 "$(d1_url "$1")/system_stats" > /dev/null 2>&1; }
d1_registered() { curl -sf -m 10 "$(d1_url "$1")/object_info/Cmp50ProResRaw" 2>/dev/null | grep -q '"Cmp50ProResRaw"'; }
d1_wait_stats() {  # N timeout
  local t0
  t0=$(date +%s)
  while ! d1_stats "$1"; do
    [ $(($(date +%s) - t0)) -ge "$2" ] && return 1
    sleep 2
  done
  d1_say "comfyui@$1 answers /system_stats after $(($(date +%s) - t0))s"
}
d1_prod_active() { $D1_SYSTEMCTL is-active --quiet "$D1_PROD_UNIT"; }
d1_sr4k_running() {  # N -> pids of python sr4k.py N ... (no pgrep -f: ERR-282)
  local d a
  for d in /proc/[0-9]*; do
    a=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    case "$a" in *"sr4k.py $1 "*) echo "${d#/proc/}" ;; esac
  done
}
d1_pause() {  # N -> sets D1_PAUSED_N, waits for a fresh idle flag
  local n=$1 p=$D1_FLAGDIR/prod4k.pause.g$1 i=$D1_FLAGDIR/prod4k.idle.g$1 t0 tp
  if ! d1_prod_active; then
    d1_say "$D1_PROD_UNIT inactive: no pause needed for g$n"
    [ -z "$(d1_sr4k_running "$n")" ] || { d1_say "but sr4k.py $n is running: $(d1_sr4k_running "$n")"; return 1; }
    return 0
  fi
  [ -e "$p" ] && { d1_say "pause flag $p already set by someone else"; return 1; }
  [ -d "$D1_FLAGDIR/gpuwin.lock.g$n" ] && { d1_say "a gpuwin window holds card $n"; return 1; }
  touch "$p"
  eval "D1_PAUSED_$n=1"
  tp=$(stat -c %Y "$p")
  t0=$(date +%s)
  d1_say "g$n pause set; waiting for a fresh idle flag (<= ${D1_IDLE_TO}s, the running shot finishes first)"
  while :; do
    if [ -e "$i" ] && [ "$(stat -c %Y "$i")" -ge "$tp" ]; then break; fi
    if [ $(($(date +%s) - t0)) -ge "$D1_IDLE_TO" ]; then
      d1_say "no idle flag for g$n within ${D1_IDLE_TO}s"
      return 1
    fi
    sleep 5
  done
  d1_say "g$n idle after $(($(date +%s) - t0))s"
}
d1_unpause() {
  local v
  eval "v=\${D1_PAUSED_$1:-0}"
  if [ "$v" = 1 ]; then
    rm -f "$D1_FLAGDIR/prod4k.pause.g$1"
    eval "D1_PAUSED_$1=0"
    d1_say "g$1 unpaused"
  fi
}
d1_put() {  # SRC DST REF -> atomic replace with REF's owner and mode; md5 verified
  local src=$1 dst=$2 ref=$3 tmp
  tmp="$(dirname "$dst")/.$(basename "$dst").s2d.$$"
  cp "$src" "$tmp" && chown --reference="$ref" "$tmp" && chmod --reference="$ref" "$tmp" && mv -f "$tmp" "$dst" || {
    rm -f "$tmp"
    return 1
  }
  [ "$(d1_md5 "$dst")" = "$(d1_md5 "$src")" ]
}
d1_restart() {  # N: restart comfyui@N, wait for it, compare env with the one before, record node registration
  local n=$1 old new eo en
  old=$(d1_pid "$n")
  eo=$(d1_env "$old")
  d1_say "restart comfyui@$n (old pid $old)"
  $D1_SYSTEMCTL restart "comfyui@$n" || { d1_say "systemctl restart comfyui@$n failed"; return 1; }
  d1_wait_stats "$n" "$D1_STATS_TO" || { d1_say "comfyui@$n does not answer within ${D1_STATS_TO}s"; return 1; }
  new=$(d1_pid "$n")
  en=$(d1_env "$new")
  if [ "$new" = "$old" ] || [ -z "$new" ] || [ "$new" = 0 ]; then
    d1_say "comfyui@$n MainPID did not change ($old -> $new)"
    return 1
  fi
  if [ "$eo" != "$en" ]; then
    d1_say "env differs after restart: before [$(echo "$eo" | tr '\n' ' ')] after [$(echo "$en" | tr '\n' ' ')]"
    return 1
  fi
  d1_say "comfyui@$n pid $old -> $new, env equal: $(echo "$en" | grep -vE '^LD_LIBRARY_PATH' | tr '\n' ' ')"
}
d1_vf() {  # apply VFSET_ARGS if given (affects BOTH cards), always print the read-back
  if [ -n "${VFSET_ARGS:-}" ]; then
    d1_say "vfset $VFSET_ARGS (both cards)"
    $D1_VFSET $VFSET_ARGS || { d1_say "vfset FAILED"; return 1; }
  else
    d1_say "vfset not applied (VFSET_SKIP=1); read-back only"
  fi
  $D1_VFSET get 2>&1 | sed 's/^/  vf: /'
  return 0
}
d1_vf_preflight() {
  if [ -z "${VFSET_ARGS:-}" ] && [ "${VFSET_SKIP:-0}" != 1 ]; then
    d1_say "REFUSE: set VFSET_ARGS (the CURRENT prod setting, e.g. '1970 200 200 0' as prod4k.sh restart(); vfset sets BOTH"
    d1_say "        cards) or VFSET_SKIP=1 (a comfyui restart does not reset NVML clocks/offsets)"
    return 1
  fi
}
d1_switch() {  # FILE VALUE|absent -> atomic write / remove
  if [ "$2" = absent ]; then
    rm -f "$1"
  else
    printf '%s\n' "$2" > "$1.s2d.$$" && mv -f "$1.s2d.$$" "$1"
  fi
}
d1_switch_val() { if [ -e "$1" ]; then tr -d ' \n' < "$1"; else echo absent; fi; }
