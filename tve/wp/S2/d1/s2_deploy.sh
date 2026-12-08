#!/bin/bash
# s2_deploy.sh N [--async] [--tail4n1] [--no-watch] [--bg]   - D1 of S1+S2 for card N (PERF-PROGRAM-2026-12-08). Root.
# Prepared by the S1+S2 executor; run ONLY by the main agent after the GPU gate (s2_gate.sh) passed.
#
# Files (staged in /data/ep01/ops4k/S2/stage, MANIFEST.tsv = name, staged file, destination, old md5, new md5):
#   sr4k.py          -> /home/lmserver/mf1207/sr4k.py                       (used by BOTH workers from their next shot)
#   prores_async.py  -> /opt/ai/ComfyUI/custom_nodes/cmp50_turing/          (new file; loaded at comfyui start)
#   __init__.py      -> /opt/ai/ComfyUI/custom_nodes/cmp50_turing/          (+ guarded registration block)
# Behaviour stays the old one until a switch is set: M/sr4k_master.gN (sync default) and M/sr4k_tail (4 default).
#
# Order: preflight (md5 old|new of every target, staged md5, compile + stdlib import of the node, V/F decision)
#   -> pause gN + wait for a fresh idle flag (the running shot finishes; skipped when ep01-prod4k is inactive)
#   -> backup to /data/ep01/ops4k/rollback_<TS>_s2/ (+ MANIFEST, switch values) -> atomic replace (tmp + mv, owner and
#   mode of the old file) -> restart comfyui@N -> /system_stats -> env of the new process == env before (SEEDVR2_*,
#   CMP50_*, TVE_*, CUDA_VISIBLE_DEVICES, PYTORCH_CUDA_ALLOC_CONF, LD_LIBRARY_PATH) -> Cmp50ProResRaw registered
#   -> vfset (VFSET_ARGS, both cards) or VFSET_SKIP=1 -> switches (--async: sr4k_master.gN=async, --tail4n1: sr4k_tail=4n1
#   for BOTH cards) -> unpause -> watch the first rendered shot of gN in prod4k.log and run verify_masters on it.
# Any failure after the pause: files restored from the backup, comfyui@N restarted again if it was, pause removed.
# The other card keeps its running ComfyUI (old code in memory; its shots stay sync until its own D1 + switch).
# Exit: 0 ok | 2 usage | 4 refused (state, V/F decision, mock guard) | 5 no idle | 6 failed and restored | 7 first shot bad
#
# Rollback: s2_rollback.sh <the rollback dir printed at the end>.
# Env: VFSET_ARGS / VFSET_SKIP, S2D_* (mock test only: s2_d1_mock.py), S2D_VERIFY_ARGS (extra verify_masters args).
set -u
HERE=$(dirname "$(readlink -f "$0")")
# shellcheck source=s2_d1lib.sh
. "$HERE/s2_d1lib.sh"
D1_TAG=d1-deploy
N=${1:-}
case "$N" in 0|1) ;; *) echo "usage: s2_deploy.sh N(0|1) [--async] [--tail4n1] [--no-watch] [--bg]" >&2; exit 2 ;; esac
shift
ASYNC=0; TAIL=0; WATCH=1; BG=0
for a in "$@"; do
  case "$a" in
    --async) ASYNC=1 ;;
    --tail4n1) TAIL=1 ;;
    --no-watch) WATCH=0 ;;
    --bg) BG=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
d1_mock_guard
[ "$(id -u)" = 0 ] || { d1_say "REFUSE: must run as root"; exit 4; }
TS=$(date -u +%Y%m%dT%H%M%SZ)
if [ "$BG" = 1 ]; then
  [ "$D1_MOCK" = 1 ] && { d1_say "REFUSE: --bg in mock mode"; exit 2; }
  OUT=/data/ep01/ops4k/S2/d1_deploy_g${N}_$TS.log
  args=("$N")
  [ "$ASYNC" = 1 ] && args+=(--async)
  [ "$TAIL" = 1 ] && args+=(--tail4n1)
  [ "$WATCH" = 0 ] && args+=(--no-watch)
  systemd-run --quiet --collect --unit="s2-d1-g$N-$TS" -p StandardOutput=append:"$OUT" -p StandardError=append:"$OUT" \
    ${VFSET_ARGS:+-E VFSET_ARGS="$VFSET_ARGS"} ${VFSET_SKIP:+-E VFSET_SKIP="$VFSET_SKIP"} \
    ${S2D_VERIFY_ARGS:+-E S2D_VERIFY_ARGS="$S2D_VERIFY_ARGS"} "$HERE/s2_deploy.sh" "${args[@]}" || exit 4
  echo "started unit s2-d1-g$N-$TS, log $OUT (last line DEPLOY_S2_OK / DEPLOY_S2_FAIL)"
  exit 0
fi
MAN=$D1_STAGE/MANIFEST.tsv
RB=$D1_RBROOT/rollback_${TS}_s2
d1_say "S2 deploy card $N (async=$ASYNC tail4n1=$TAIL watch=$WATCH) stage $D1_STAGE mock=$D1_MOCK"

# ------------------------------------------------------------------ preflight (nothing changed yet)
d1_vf_preflight || exit 4
[ -f "$MAN" ] || { d1_say "REFUSE: no $MAN"; exit 4; }
NAMES=(); DSTS=(); OLDS=(); NEWS=(); STAGED=(); TODO=0
while IFS=$'\t' read -r name staged dst old new; do
  case "$name" in ''|'#'*) continue ;; esac
  dst=$(d1_dst "$dst")
  cur=$(d1_md5 "$dst")
  st=$(d1_md5 "$D1_STAGE/$staged")
  [ "$st" = "$new" ] || { d1_say "REFUSE: staged $staged md5 $st != manifest $new"; exit 4; }
  if [ "$cur" = "$new" ]; then
    d1_say "$name: already deployed ($cur)"
  elif [ "$cur" = "$old" ]; then
    d1_say "$name: $cur -> $new  ($dst)"
    TODO=$((TODO + 1))
  else
    d1_say "REFUSE: $dst md5 $cur is neither the reviewed base $old nor the new $new (changed by someone: re-merge, review)"
    exit 4
  fi
  NAMES+=("$name"); DSTS+=("$dst"); OLDS+=("$cur"); NEWS+=("$new"); STAGED+=("$D1_STAGE/$staged")
done < "$MAN"
[ "${#NAMES[@]}" -ge 3 ] || { d1_say "REFUSE: manifest has ${#NAMES[@]} files, expected 3"; exit 4; }
python3 -B -c "import sys
for p in sys.argv[1:]:
    compile(open(p, encoding='utf-8').read(), p, 'exec')" "${STAGED[@]}" || { d1_say "REFUSE: staged files do not compile"; exit 4; }
python3 -B -c "import importlib.util as u, sys
s = u.spec_from_file_location('pa', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)
assert 'numpy' not in sys.modules and 'torch' not in sys.modules, 'node module imports more than stdlib'
print('node module', m.VERSION, 'imports with python3 (stdlib only)')" "$D1_STAGE/prores_async.py" || { d1_say "REFUSE: node import"; exit 4; }
[ -f "$D1_VERIFY" ] || { d1_say "REFUSE: no $D1_VERIFY"; exit 4; }
OLDPID=$(d1_pid "$N")
d1_stats "$N" || { d1_say "REFUSE: comfyui@$N does not answer now"; exit 4; }
SW_MASTER=$D1_M/sr4k_master.g$N
SW_TAIL=$D1_M/sr4k_tail
d1_say "switches now: sr4k_master.g0=$(d1_switch_val "$D1_M/sr4k_master.g0") sr4k_master.g1=$(d1_switch_val "$D1_M/sr4k_master.g1") sr4k_tail=$(d1_switch_val "$SW_TAIL"); comfyui@$N pid $OLDPID; files to replace: $TODO"

# ------------------------------------------------------------------ pause
REPLACED=0
RESTARTED=0
fail() {
  local i
  d1_say "FAIL: $1"
  if [ "$REPLACED" = 1 ]; then
    d1_say "restoring the files from $RB"
    for i in "${!NAMES[@]}"; do
      if [ "${OLDS[$i]}" = absent ]; then
        rm -f "${DSTS[$i]}"
      elif [ "$(d1_md5 "${DSTS[$i]}")" != "${OLDS[$i]}" ]; then
        d1_put "$RB/${NAMES[$i]}" "${DSTS[$i]}" "$RB/${NAMES[$i]}" || d1_say "RESTORE FAILED for ${DSTS[$i]} (backup $RB/${NAMES[$i]})"
      fi
      d1_say "  ${NAMES[$i]}: $(d1_md5 "${DSTS[$i]}") (want ${OLDS[$i]})"
    done
    [ -f "$RB/switches.tsv" ] && while IFS=$'\t' read -r f v; do d1_switch "$f" "$v"; done < "$RB/switches.tsv"
  fi
  if [ "$RESTARTED" = 1 ]; then
    d1_restart "$N" || d1_say "restart after restore FAILED: comfyui@$N needs a look (pause kept)"
    d1_stats "$N" && d1_unpause "$N"
  else
    d1_unpause "$N"
  fi
  echo "DEPLOY_S2_FAIL $1"
  exit 6
}
trap 'fail "signal"' TERM INT HUP
d1_pause "$N" || { d1_unpause "$N"; echo "DEPLOY_S2_FAIL no idle"; exit 5; }

# ------------------------------------------------------------------ backup + replace
mkdir -p "$RB" || fail "mkdir $RB"
: > "$RB/MANIFEST.tsv"
for i in "${!NAMES[@]}"; do
  if [ "${OLDS[$i]}" != absent ]; then
    cp -p "${DSTS[$i]}" "$RB/${NAMES[$i]}" || fail "backup ${DSTS[$i]}"
    [ "$(d1_md5 "$RB/${NAMES[$i]}")" = "${OLDS[$i]}" ] || fail "backup md5 ${NAMES[$i]}"
  fi
  printf '%s\t%s\t%s\t%s\n' "${NAMES[$i]}" "${DSTS[$i]}" "${OLDS[$i]}" "${NEWS[$i]}" >> "$RB/MANIFEST.tsv"
done
{
  printf '%s\t%s\n' "$D1_M/sr4k_master.g0" "$(d1_switch_val "$D1_M/sr4k_master.g0")"
  printf '%s\t%s\n' "$D1_M/sr4k_master.g1" "$(d1_switch_val "$D1_M/sr4k_master.g1")"
  printf '%s\t%s\n' "$SW_TAIL" "$(d1_switch_val "$SW_TAIL")"
} > "$RB/switches.tsv"
printf 'card=%s ts=%s comfy=%s m=%s\n' "$N" "$TS" "$D1_COMFY" "$D1_M" > "$RB/deploy.txt"
d1_say "backup in $RB"
REPLACED=1
for i in "${!NAMES[@]}"; do
  [ "${OLDS[$i]}" = "${NEWS[$i]}" ] && continue
  ref=${DSTS[$i]}
  [ -e "$ref" ] || ref=$(dirname "${DSTS[$i]}")/__init__.py
  d1_put "${STAGED[$i]}" "${DSTS[$i]}" "$ref" || fail "replace ${DSTS[$i]}"
  d1_say "replaced ${DSTS[$i]} -> $(d1_md5 "${DSTS[$i]}") $(stat -c '%U:%G %a' "${DSTS[$i]}")"
done

# ------------------------------------------------------------------ restart + checks
T_RS=$(date +%s)
RESTARTED=1
d1_restart "$N" || fail "restart / env check of comfyui@$N"
d1_registered "$N" || fail "comfyui@$N has no Cmp50ProResRaw after the restart"
d1_say "comfyui@$N registers Cmp50ProResRaw"
if [ "$D1_MOCK" != 1 ]; then
  BAD=$(journalctl -u "comfyui@$N" --since "@$T_RS" --no-pager 2>/dev/null | grep -c 'S2 node Cmp50ProResRaw not registered')
  [ "${BAD:-0}" = 0 ] || fail "journal of comfyui@$N: S2 node not registered"
fi
d1_vf || fail "vfset"
[ "$ASYNC" = 1 ] && { d1_switch "$SW_MASTER" async; d1_say "switch $SW_MASTER = $(d1_switch_val "$SW_MASTER")"; }
[ "$TAIL" = 1 ] && { d1_switch "$SW_TAIL" 4n1; d1_say "switch $SW_TAIL = $(d1_switch_val "$SW_TAIL") (both cards)"; }
trap - TERM INT HUP
MARK=$(wc -l < "$D1_PROD_LOG" 2>/dev/null || echo 0)
d1_unpause "$N"
d1_say "ROLLBACK (root): $HERE/s2_rollback.sh $RB"

# ------------------------------------------------------------------ first shot
if [ "$WATCH" = 0 ] || ! d1_prod_active; then
  d1_say "no watch (--no-watch or $D1_PROD_UNIT inactive)"
  echo "DEPLOY_S2_OK card $N, rollback dir $RB"
  exit 0
fi
t0=$(date +%s)
LINE=""
while [ $(($(date +%s) - t0)) -lt "$D1_FIRST_TO" ]; do
  LINE=$(tail -n +"$((MARK + 1))" "$D1_PROD_LOG" 2>/dev/null | grep -E " g$N [0-9]+ (ok SR4K|FAILED)" | head -n 1)
  [ -n "$LINE" ] && break
  sleep 10
done
[ -n "$LINE" ] || { d1_say "no rendered shot of g$N within ${D1_FIRST_TO}s"; echo "DEPLOY_S2_FAIL first shot timeout (files stay deployed; rollback: $RB)"; exit 7; }
d1_say "first shot: $LINE"
SHOT=$(echo "$LINE" | grep -oE " g$N [0-9]+ " | awk '{print $2}')
case "$LINE" in *FAILED*) echo "DEPLOY_S2_FAIL first shot $SHOT failed (files stay deployed; rollback: $RB)"; exit 7 ;; esac
# shellcheck disable=SC2086
python3 -B "$D1_VERIFY" --shots "$SHOT" --no-global --root "$D1_SR4K_ROOT" --comfy-root "$D1_COMFY" --wait "$D1_VERIFY_WAIT" \
  ${S2D_VERIFY_ARGS:-} 2>&1 | sed 's/^/  verify: /'
VRC=${PIPESTATUS[0]}
if [ "$VRC" = 0 ]; then
  echo "DEPLOY_S2_OK card $N, first shot $SHOT verified, rollback dir $RB"
  exit 0
fi
echo "DEPLOY_S2_FAIL first shot $SHOT did not verify (files stay deployed; rollback: $RB)"
exit 7
