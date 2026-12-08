#!/bin/bash
# s2_rollback.sh RBDIR [--force]   - rollback of s2_deploy.sh (D1 of S1+S2). Root. Run only by the main agent.
# RBDIR = /data/ep01/ops4k/rollback_<TS>_s2 printed by s2_deploy.sh (MANIFEST.tsv: name, destination, md5 before,
# md5 installed; switches.tsv: switch file, value before or "absent"; backups of the files that existed).
# Order: preflight (every destination still has the md5 the deploy installed, else refuse unless --force; V/F decision)
#   -> pause BOTH cards and wait for fresh idle flags (sr4k.py is shared) -> wait until no sr4kfin-* finalizer unit is
#   active (<= 900 s: the old sr4k.py does not know finalize.json and would render such a shot again)
#   -> restore the files (atomic; a file that did not exist before is removed) and the switch values
#   -> restart comfyui@0 and comfyui@1, env equal to before, Cmp50ProResRaw NOT registered any more
#   -> vfset (VFSET_ARGS) or VFSET_SKIP=1 -> unpause both -> list shots with ENCODE_FAILED / finalize.json and raw dumps
#   left in /dev/shm/cmp50sr (nothing deleted: those shots are rendered again by the old sr4k.py only once their
#   S2 files are removed by hand, see the printed list).
# Exit: 0 ok | 2 usage | 4 refused | 5 no idle | 6 failed (state printed, pauses kept where a card is not healthy)
set -u
HERE=$(dirname "$(readlink -f "$0")")
# shellcheck source=s2_d1lib.sh
. "$HERE/s2_d1lib.sh"
D1_TAG=d1-rollback
RB=${1:-}
FORCE=0
[ "${2:-}" = --force ] && FORCE=1
[ -n "$RB" ] && [ -f "$RB/MANIFEST.tsv" ] && [ -f "$RB/switches.tsv" ] || { echo "usage: s2_rollback.sh RBDIR [--force]" >&2; exit 2; }
d1_mock_guard
[ "$(id -u)" = 0 ] || { d1_say "REFUSE: must run as root"; exit 4; }
d1_vf_preflight || exit 4
FIN_TO=${S2D_FIN_TIMEOUT:-900}
d1_say "rollback from $RB ($(cat "$RB/deploy.txt" 2>/dev/null))"
NAMES=(); DSTS=(); BEFORE=(); INST=()
while IFS=$'\t' read -r name dst before inst; do
  [ -n "$name" ] || continue
  cur=$(d1_md5 "$dst")
  if [ "$cur" != "$inst" ] && [ "$cur" != "$before" ]; then
    if [ "$FORCE" = 1 ]; then
      d1_say "WARNING: $dst md5 $cur is neither installed $inst nor before $before (--force: restoring anyway)"
    else
      d1_say "REFUSE: $dst md5 $cur is neither what the deploy installed ($inst) nor the old $before: changed since"
      exit 4
    fi
  fi
  if [ "$before" != absent ] && [ "$(d1_md5 "$RB/$name")" != "$before" ]; then
    d1_say "REFUSE: backup $RB/$name md5 $(d1_md5 "$RB/$name") != $before"
    exit 4
  fi
  NAMES+=("$name"); DSTS+=("$dst"); BEFORE+=("$before"); INST+=("$inst")
  d1_say "$name: $cur -> $before ($dst)"
done < "$RB/MANIFEST.tsv"
for n in 0 1; do d1_stats "$n" || d1_say "note: comfyui@$n does not answer now"; done

bad() {
  d1_say "FAIL: $1"
  echo "ROLLBACK_S2_FAIL $1"
  exit 6
}
for n in 0 1; do
  d1_pause "$n" || { d1_unpause 0; d1_unpause 1; echo "ROLLBACK_S2_FAIL no idle on g$n"; exit 5; }
done
t0=$(date +%s)
while :; do
  U=$($D1_SYSTEMCTL list-units --plain --no-legend --state=active,activating 'sr4kfin-*' 2>/dev/null | awk '{print $1}' | tr '\n' ' ')
  [ -z "${U// /}" ] && break
  if [ $(($(date +%s) - t0)) -ge "$FIN_TO" ]; then
    d1_unpause 0; d1_unpause 1
    echo "ROLLBACK_S2_FAIL finalizers still active after ${FIN_TO}s: $U (nothing restored, pauses removed)"
    exit 6
  fi
  sleep 5
done
d1_say "no active finalizer unit (waited $(($(date +%s) - t0))s)"
for i in "${!NAMES[@]}"; do
  if [ "${BEFORE[$i]}" = absent ]; then
    rm -f "${DSTS[$i]}" || bad "remove ${DSTS[$i]}"
  elif [ "$(d1_md5 "${DSTS[$i]}")" != "${BEFORE[$i]}" ]; then
    d1_put "$RB/${NAMES[$i]}" "${DSTS[$i]}" "$RB/${NAMES[$i]}" || bad "restore ${DSTS[$i]}"
  fi
  d1_say "restored ${NAMES[$i]}: $(d1_md5 "${DSTS[$i]}")"
  [ "$(d1_md5 "${DSTS[$i]}")" = "${BEFORE[$i]}" ] || bad "md5 after restore of ${DSTS[$i]}"
done
while IFS=$'\t' read -r f v; do
  [ -n "$f" ] || continue
  d1_switch "$f" "$v"
  d1_say "switch $f = $(d1_switch_val "$f")"
done < "$RB/switches.tsv"
for n in 0 1; do
  d1_restart "$n" || bad "restart / env of comfyui@$n (pauses kept: g0 ${D1_PAUSED_0:-0}, g1 ${D1_PAUSED_1:-0})"
  if d1_registered "$n"; then bad "comfyui@$n still registers Cmp50ProResRaw after the restore"; fi
  d1_say "comfyui@$n: Cmp50ProResRaw not registered (old code)"
done
d1_vf || bad "vfset"
d1_unpause 0
d1_unpause 1
LEFT=$(for d in "$D1_SR4K_ROOT"/*/; do
  for x in ENCODE_FAILED finalize.json; do [ -e "$d$x" ] && echo "$(basename "$d"):$x"; done
done | tr '\n' ' ')
RAW=$(ls /dev/shm/cmp50sr 2>/dev/null | tr '\n' ' ')
d1_say "shots with S2 files left: [${LEFT}] - they have no win.json, so the old sr4k.py renders them again; the files are harmless"
d1_say "raw dumps left in /dev/shm/cmp50sr: [${RAW}]"
echo "ROLLBACK_S2_OK"
