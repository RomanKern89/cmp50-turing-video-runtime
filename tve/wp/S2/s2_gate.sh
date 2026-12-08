#!/bin/bash
# s2_gate.sh N - GPU gate of S2 (ProRes master outside the graph) + S1.2 (4n+1 tail), PERF-PROGRAM-2026-12-08.
# Runs INSIDE a gpuwin.sh window for card N (root), launched only by the main agent:
#     /home/lmserver/mf1207/ops4k/gpuwin.sh --bg N 12 S2 -- /data/ep01/ops4k/S2/s2_gate.sh N
# Uses the dev ComfyUI (:8190, devcomfy.sh) on card N; the prod tree, prod units, flags and V/F are not touched.
#
# Steps (shot 040, window = S1.2 "old" window: plan start b-20, head 4, tail 4):
#   0 install the S2 node into the DEV tree (custom_nodes/cmp50_turing: prores_async.py + guarded registration block),
#     backup first; restored at the end (trap) and checked by md5. Passive ws listener on :8190 (per-node times).
#   1 A  = stock SaveVideo (SR4K_MASTER=sync)                 dev fresh
#   2 dev restart (ComfyUI node cache, ERR-143829)
#   3 C  = new node + finalizer unit (SR4K_MASTER=async)      dev fresh
#   4 dev restart RIGHT AFTER sr4k.py returned, while C's finalizer encodes (state of the unit before/after recorded)
#   5 C2 = async again, started at once: runs next to C's finalizer ("second shot not slower than 5 %")
#   6 N  = S1.2 new window (SR4K_TAIL=4n1), async             (only if the time left allows; no restart needed)
#   7 dev stop, listener stop, dev tree restored -> s2_verdict.py (waits for the finalizers, compares, PASS/FAIL)
# Every render gets `timeout` = time left - 60 s, so the gate always reaches the stop/restore before the window limit.
#
# Env: S2_GATE_LIMIT (675 s of command time; window MAXMIN 12 = 720 s), S2_GATE_SHOT (040), S2_GATE_SKIP_C2=1,
#      S2_GATE_SKIP_N=1, S2_GATE_DEV (dev tree, /opt/ai/ComfyUI-dev),
#      S2_GATE_PREFLIGHT=1: CPU-only self check (files, imports, plan, install+restore on S2_GATE_DEV, which must then be a
#      mock tree, not the real dev tree); no ComfyUI started, no GPU used.
# Output: /data/ep01/ops4k/S2/gate_<TS>/ (logs, renders, verdict.log); last line "S2_GATE PASS|FAIL ..." (from verdict).
#      S2_GATE_DRY=1: whole script without GPU/ComfyUI to the last line on the mock tree S2_GATE_DEV: fake devcomfy
#      (s2_fake_devc.sh), fake sr4k (s2_fake_sr4k.py: prod master symlinked, sleep unit as "finalizer"), real verdict.
# The script runs from a snapshot copy (run/), so replacing s2_gate.sh while a gate runs cannot change it (bash reads
# its script while executing: an in-place upload during the 19:34Z window gave "syntax error" at a shifted offset).
set -u
if [ "${S2_GATE_SNAP:-}" != 1 ]; then
  mkdir -p /data/ep01/ops4k/S2/run || exit 1
  SNAP=/data/ep01/ops4k/S2/run/s2_gate.$(date -u +%Y%m%dT%H%M%SZ).$$.sh
  cp "$0" "$SNAP" || exit 1
  exec env S2_GATE_SNAP=1 S2_GATE_SRC="$0" bash "$SNAP" "$@"
fi
N=${1:-}
case "$N" in 0|1) ;; *) echo "usage: s2_gate.sh N(0|1)" >&2; exit 2 ;; esac
S2=/data/ep01/ops4k/S2
S1=/data/ep01/ops4k/S1
M=/home/lmserver/mf1207
OPS=$M/ops4k
REALDEV=/opt/ai/ComfyUI-dev
DEV=${S2_GATE_DEV:-$REALDEV}
CT=$DEV/custom_nodes/cmp50_turing
NODE_SRC=$S2/node/prores_async.py
BLOCK=$S2/node/s2_init_block.txt
SR4K=$S1/sr4k.py
VERDICT=$S2/s2_verdict.py
PROF_PY=$S2/passive_prof.py   # copy of P0 ops4k/passive_prof.py (read-only ws listener)
VENV=/data/ai-venv-cu130/bin/python
MODE=${S2_GATE_MODE:-short}   # short (default, user 19:25Z): ONE async render of a short finished prod shot, decoded
                              # frames must equal the PROD master bit for bit; full: A/C/C2/N as described above
case "$MODE" in short) DEFLIM=600 ;; full) DEFLIM=675 ;; *) echo "S2_GATE_MODE short|full" >&2; exit 2 ;; esac
SHOT=${S2_GATE_SHOT:-}
LIMIT=${S2_GATE_LIMIT:-$DEFLIM}
PRE=${S2_GATE_PREFLIGHT:-0}
DRY=${S2_GATE_DRY:-0}
DEVC_SH=$OPS/devcomfy.sh
if [ "$DRY" = 1 ]; then
  if [ "$(readlink -f "$DEV")" = "$(readlink -f "$REALDEV")" ]; then
    echo "S2_GATE_DRY=1 needs S2_GATE_DEV = a mock tree, not $REALDEV" >&2
    exit 2
  fi
  DEVC_SH=$S2/s2_fake_devc.sh
  SR4K_RUN=$S2/s2_fake_sr4k.py
fi
SR4K_RUN=${SR4K_RUN:-$SR4K}
PORT=8190
TS=$(date -u +%Y%m%dT%H%M%SZ)
G=$S2/gate_$TS
[ "$PRE" = 1 ] && G=$S2/preflight_$TS
[ "$DRY" = 1 ] && G=$S2/drygate_$TS
T0=$(date +%s)
DEVUP=0
PROF=""
INSTALLED=0
RESTORED=0
mkdir -p "$G/devbak" || exit 1
CHK=$G/gate_checks.tsv
: > "$CHK"
: > "$G/renders.tsv"

say() { echo "$(date -u +%T) [s2gate] $*"; }
chk() {  # name PASS|FAIL detail
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$CHK"
  say "CHECK $1 $2 $3"
}
left() { echo $((LIMIT - ($(date +%s) - T0))); }
md5() { [ -e "$1" ] && md5sum "$1" | cut -c1-32 || echo absent; }
devc() {
  "$DEVC_SH" "$N" "$1" >> "$G/devcomfy.log" 2>&1
  local rc=$?
  tail -n 1 "$G/devcomfy.log" | sed "s/^/  devcomfy $1: /"
  return $rc
}
registered() {
  if [ "$DRY" = 1 ]; then grep -q '_s2_register' "$CT/__init__.py" && [ -f "$CT/prores_async.py" ]; return; fi
  curl -sf -m 10 "http://127.0.0.1:$PORT/object_info/Cmp50ProResRaw" 2>/dev/null | grep -q '"Cmp50ProResRaw"'; }
ustate() { [ -n "${1:-}" ] && systemctl show -p ActiveState --value "$1" 2>/dev/null || echo none; }

install_node() {
  local f
  for f in __init__.py prores_async.py; do
    if [ -e "$CT/$f" ]; then cp -p "$CT/$f" "$G/devbak/$f" || return 1; fi
  done
  printf '__init__.py %s\nprores_async.py %s\npycache %s\n' "$(md5 "$CT/__init__.py")" "$(md5 "$CT/prores_async.py")" \
    "$(ls "$CT/__pycache__"/prores_async.* 2>/dev/null | tr '\n' ' ')" > "$G/devbak/before.txt"
  INSTALLED=1
  cp "$NODE_SRC" "$CT/prores_async.py.s2tmp" && chmod --reference="$CT/__init__.py" "$CT/prores_async.py.s2tmp" \
    && chown --reference="$CT/__init__.py" "$CT/prores_async.py.s2tmp" && mv -f "$CT/prores_async.py.s2tmp" "$CT/prores_async.py" \
    || return 1
  if ! grep -q '_s2_register' "$CT/__init__.py"; then
    cat "$CT/__init__.py" "$BLOCK" > "$CT/__init__.py.s2tmp" && chmod --reference="$CT/__init__.py" "$CT/__init__.py.s2tmp" \
      && chown --reference="$CT/__init__.py" "$CT/__init__.py.s2tmp" && mv -f "$CT/__init__.py.s2tmp" "$CT/__init__.py" \
      || return 1
  fi
  "$VENV" -B -c "import sys
for p in sys.argv[1:]:
    compile(open(p, encoding='utf-8').read(), p, 'exec')" "$CT/__init__.py" "$CT/prores_async.py" || return 1
  say "dev node installed: __init__.py $(md5 "$CT/__init__.py") (base $(md5 "$G/devbak/__init__.py")), prores_async.py $(md5 "$CT/prores_async.py")"
  return 0
}

restore_node() {
  [ "$INSTALLED" = 1 ] && [ "$RESTORED" = 0 ] || return 0
  RESTORED=1
  local ok=1 bi bp
  if [ -e "$G/devbak/__init__.py" ]; then
    cp -p "$G/devbak/__init__.py" "$CT/__init__.py.s2tmp" && mv -f "$CT/__init__.py.s2tmp" "$CT/__init__.py" || ok=0
  fi
  if [ -e "$G/devbak/prores_async.py" ]; then
    cp -p "$G/devbak/prores_async.py" "$CT/prores_async.py.s2tmp" && mv -f "$CT/prores_async.py.s2tmp" "$CT/prores_async.py" || ok=0
  else
    rm -f "$CT/prores_async.py" "$CT/prores_async.py.s2tmp"
    grep -q 'pycache  *$' "$G/devbak/before.txt" && rm -f "$CT/__pycache__"/prores_async.*
  fi
  bi=$(awk '$1 == "__init__.py" {print $2}' "$G/devbak/before.txt")
  bp=$(awk '$1 == "prores_async.py" {print $2}' "$G/devbak/before.txt")
  if [ "$ok" = 1 ] && [ "$(md5 "$CT/__init__.py")" = "$bi" ] && [ "$(md5 "$CT/prores_async.py")" = "$bp" ]; then
    chk G_RESTORE PASS "dev tree back to its files: __init__.py $bi, prores_async.py $bp"
  else
    chk G_RESTORE FAIL "dev tree NOT restored: __init__.py $(md5 "$CT/__init__.py") (want $bi), prores_async.py $(md5 "$CT/prores_async.py") (want $bp); backup in $G/devbak"
  fi
}

cleanup_gpu() {
  if [ "$DEVUP" = 1 ]; then
    devc stop
    DEVUP=0
  fi
  if [ -n "$PROF" ]; then
    kill "$PROF" 2>/dev/null
    PROF=""
  fi
}
cleanup() {
  cleanup_gpu
  restore_node
}
trap cleanup EXIT
trap 'say "signal: cleaning up"; exit 11' TERM INT HUP

render() {  # tag master tail
  local tag=$1 master=$2 tail=$3 budget t0 t1 rc
  budget=$(($(left) - 60))
  if [ "$budget" -lt 90 ]; then
    say "render $tag skipped: ${budget}s left for it"
    echo -e "$tag\tskipped\t0\t0" >> "$G/renders.tsv"
    return 99
  fi
  say "render $tag: SR4K_MASTER=$master SR4K_TAIL=$tail SR4K_PLAN_A=$PA (timeout ${budget}s)"
  t0=$(date +%s.%N)
  # shellcheck disable=SC2086
  env SR4K_ROOT="$G/$tag" ${PA:+SR4K_PLAN_A=$PA} SR4K_TAIL="$tail" SR4K_MASTER="$master" SR4K_COMFY_ROOT="$DEV" \
    SR4K_CHUNK="$CHUNK" timeout "$budget" python3 -B "$SR4K_RUN" 2 7b 1024 "$SHOT" > "$G/$tag.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  curl -s -m 10 "http://127.0.0.1:$PORT/history" > "$G/hist_$tag.json" 2>/dev/null
  echo -e "$tag\t$rc\t$t0\t$t1" >> "$G/renders.tsv"
  grep -E '^(SR4K|SKIP|CHUNKS)' "$G/$tag.log" | cut -c1-300 | sed "s/^/  $tag: /"
  say "render $tag rc=$rc in $(python3 -c "print(round($t1 - $t0, 1))")s"
  return $rc
}

say "S2 gate start card=$N CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-}] wid=${GPUWIN_WID:-?} limit=${LIMIT}s dir=$G"
# ---------------------------------------------------------------- preflight (CPU)
[ "$(id -u)" = 0 ] || { chk G_PRE FAIL "must run as root"; exit 1; }
say "script $(md5 "$0") (snapshot of ${S2_GATE_SRC:-?}) dry=$DRY"
for f in "$NODE_SRC" "$BLOCK" "$SR4K" "$SR4K_RUN" "$VERDICT" "$DEVC_SH" "$CT/__init__.py"; do
  [ -f "$f" ] || { chk G_PRE FAIL "missing $f"; exit 1; }
done
python3 -B -c "import importlib.util as u, sys
s = u.spec_from_file_location('pa', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
print(m.VERSION)" "$NODE_SRC" > "$G/pre_import.txt" 2>&1 || { chk G_PRE FAIL "python3 cannot import the node module: $(tail -n 2 "$G/pre_import.txt")"; exit 1; }
CHUNK=$(cat "$M/prod4k_chunk.txt" 2>/dev/null || echo auto)
CHUNK=${CHUNK:-auto}
if [ -z "$SHOT" ]; then
  if [ "$MODE" = short ]; then
    read -r SHOT PL PSRC < <(python3 -B "$S2/s2_pick.py" "$SR4K" "$CHUNK" 2>"$G/pick.err")
    [[ "$SHOT" =~ ^[0-9]{3}$ ]] || { chk G_PRE FAIL "no short finished prod shot to compare with ($(tail -n 1 "$G/pick.err"))"; exit 1; }
    say "short gate shot $SHOT: prod window [$PSRC), $PL source frames"
  else
    SHOT=040
  fi
fi
read -r PA_A PA_B < <(python3 -c "import json, sys
a, b = json.load(open('/data/ep01/edit_plan.json'))[sys.argv[1]]; print(a, b)" "$SHOT") || { chk G_PRE FAIL "no plan for $SHOT"; exit 1; }
PA=$((PA_B - 20))
[ "$PA" -lt "$PA_A" ] && PA=$PA_A
PAM=$PA
[ "$MODE" = short ] && { PA=""; PAM=$PA_A; }
python3 - "$G/meta.json" "$N" "$SHOT" "$PA_A" "$PA_B" "$PAM" "$CHUNK" "$LIMIT" "$NODE_SRC" "$SR4K" "$TS" "$DEV" "$MODE" <<'EOF'
import json, sys, hashlib
o, n, shot, a, b, pa, chunk, limit, node, sr4k, ts, dev, mode = sys.argv[1:]
md = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
json.dump({"card": int(n), "shot": shot, "plan": [int(a), int(b)], "plan_a": int(pa), "chunk": chunk, "limit": int(limit),
           "node": node, "node_md5": md(node), "sr4k": sr4k, "sr4k_md5": md(sr4k), "ts": ts, "dev": dev, "mode": mode,
           "prod_root": "/data/ep01/sr4k", "raw_dir": "/dev/shm/cmp50sr", "port": 8190}, open(o, "w"), indent=1)
EOF
say "plan $SHOT [$PA_A,$PA_B) -> gate plan start $PA; SR4K_CHUNK=$CHUNK; node $(md5 "$NODE_SRC") sr4k $(md5 "$SR4K") verdict $(md5 "$VERDICT")"
chk G_PRE PASS "files present, python3 imports node $(cat "$G/pre_import.txt") (no numpy/torch), plan [$PA_A,$PA_B) start $PA"

if [ "$PRE" = 1 ]; then
  if [ "$(readlink -f "$DEV")" = "$(readlink -f "$REALDEV")" ]; then
    chk G_PREFLIGHT FAIL "S2_GATE_PREFLIGHT=1 needs S2_GATE_DEV = a mock tree, not $REALDEV"
    exit 1
  fi
  install_node || { chk G_INSTALL FAIL "install into $CT failed"; exit 1; }
  chk G_INSTALL PASS "mock install: __init__.py $(md5 "$CT/__init__.py"), prores_async.py $(md5 "$CT/prores_async.py")"
  restore_node
  say "PREFLIGHT done (no ComfyUI, no GPU)"
  exit 0
fi

[ "${GPUWIN_CARD:-}" = "$N" ] || { chk G_PRE FAIL "not inside a gpuwin window for card $N (GPUWIN_CARD='${GPUWIN_CARD:-}')"; exit 1; }
# ---------------------------------------------------------------- 0 install + listener + dev start
install_node || { chk G_INSTALL FAIL "install into the dev tree failed"; exit 1; }
chk G_INSTALL PASS "dev tree: __init__.py $(md5 "$CT/__init__.py"), prores_async.py $(md5 "$CT/prores_async.py")"
if [ -f "$PROF_PY" ]; then
  CUDA_VISIBLE_DEVICES= nice -n 10 "$VENV" -B "$PROF_PY" listen --out "$G/prof" --ports $PORT --no-samplers \
    --duration $((LIMIT + 60)) > "$G/prof.log" 2>&1 &
  PROF=$!
  say "ws listener pid $PROF (per-node times)"
else
  say "no $PROF_PY: per-node times will be missing"
fi
devc start && DEVUP=1 || { chk G_DEV FAIL "dev ComfyUI did not start (see $G/devcomfy.log)"; exit 1; }
if registered; then chk G_NODE PASS "dev :$PORT has Cmp50ProResRaw"; else chk G_NODE FAIL "dev :$PORT lacks Cmp50ProResRaw"; exit 1; fi

if [ "$MODE" = short ]; then   # ---------------- short: C only (async), compared with the prod master by the verdict
  RA=skip
  render C async 4
  if [ $? = 0 ]; then
    U=$(grep -oE 'finalizer sr4kfin-[A-Za-z0-9_.-]+' "$G/C.log" | tail -n 1 | awk '{print $2}')
    S_BEFORE=$(ustate "$U")
    devc stop; DEVUP=0
    S_STOPPED=$(ustate "$U")
    devc start && DEVUP=1
    SRC=$?
    S_AFTER=$(ustate "$U")
    printf 'unit=%s before_stop=%s after_stop=%s after_start=%s start_rc=%s\n' "$U" "$S_BEFORE" "$S_STOPPED" "$S_AFTER" "$SRC" \
      | tee "$G/restart.txt" | sed 's/^/  restart: /'
  fi
else
# ---------------------------------------------------------------- 1 A (stock SaveVideo)
render A sync 4
RA=$?
fi
TA=$(awk -F'\t' '$1 == "A" {printf "%d", $4 - $3}' "$G/renders.tsv")
# ---------------------------------------------------------------- 2 restart, 3 C (async)
if [ "$RA" = 0 ]; then
  devc stop; DEVUP=0
  devc start && DEVUP=1 || { chk G_DEV FAIL "dev restart before C failed"; exit 1; }
  registered || { chk G_NODE FAIL "dev :$PORT lacks Cmp50ProResRaw after restart"; exit 1; }
  render C async 4
  RC_=$?
  if [ "$RC_" = 0 ]; then
    # ------------------------------------------------------------ 4 restart right after the graph returned
    U=$(grep -oE 'finalizer sr4kfin-[A-Za-z0-9_.-]+' "$G/C.log" | tail -n 1 | awk '{print $2}')
    S_BEFORE=$(ustate "$U")
    devc stop; DEVUP=0
    S_STOPPED=$(ustate "$U")
    devc start && DEVUP=1
    SRC=$?
    S_AFTER=$(ustate "$U")
    printf 'unit=%s before_stop=%s after_stop=%s after_start=%s start_rc=%s\n' "$U" "$S_BEFORE" "$S_STOPPED" "$S_AFTER" "$SRC" \
      | tee "$G/restart.txt" | sed 's/^/  restart: /'
    [ "$SRC" = 0 ] || { chk G_DEV FAIL "dev restart after C failed"; exit 1; }
    # ------------------------------------------------------------ 5 C2 at once (next to C's finalizer)
    if [ "${S2_GATE_SKIP_C2:-0}" != 1 ] && [ "$(left)" -gt $((TA + 150)) ]; then
      render C2 async 4
    else
      say "C2 skipped: $(left)s left, A took ${TA}s"
      echo -e "C2\tskipped\t0\t0" >> "$G/renders.tsv"
    fi
    # ------------------------------------------------------------ 6 N (S1.2 new window)
    if [ "${S2_GATE_SKIP_N:-0}" != 1 ] && [ "$(left)" -gt $((TA + 120)) ]; then
      render N async 4n1
    else
      say "N (S1.2) skipped: $(left)s left, A took ${TA}s"
      echo -e "N\tskipped\t0\t0" >> "$G/renders.tsv"
    fi
  fi
fi
# ---------------------------------------------------------------- 7 stop, restore, verdict
cleanup_gpu
WAIT=$(($(left) - 20))
[ "$WAIT" -lt 30 ] && WAIT=30
say "GPU part done after $(($(date +%s) - T0))s; verdict (finalizer wait <= ${WAIT}s)"
# the dev tree is restored only AFTER the verdict: the finalizers of C/C2/N run the node file of the dev tree
CUDA_VISIBLE_DEVICES= nice -n 5 "$VENV" -B "$VERDICT" "$G" --wait-max "$WAIT" > "$G/verdict.log" 2>&1
VRC=$?
cat "$G/verdict.log"
restore_node
if [ "$VRC" = 0 ] && grep -q "^G_RESTORE.PASS" "$CHK"; then FIN=PASS; else FIN=FAIL; fi
say "S2 gate end after $(($(date +%s) - T0))s verdict_rc=$VRC restore=$(grep -c "^G_RESTORE.PASS" "$CHK") dir=$G"
echo "S2_GATE_FINAL $FIN (verdict rc $VRC; dev tree restore $(grep -q "^G_RESTORE.PASS" "$CHK" && echo PASS || echo FAIL); dir $G)"
[ "$FIN" = PASS ]
