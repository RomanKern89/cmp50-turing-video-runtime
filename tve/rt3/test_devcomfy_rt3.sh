#!/bin/bash
# RT3: CPU mock test of code/devcomfy_rt3.sh (DEVCOMFY_ENV_ADD) + code/rt3_envcheck.py, as the gate uses them.
# Root (lm.py scmd). No GPU, no ComfyUI: a fake main.py (http /system_stats only) in a mock dev tree, port 8199, own pid
# dir, and a fake nvidia-smi first on PATH (the script never queries the real driver). The prod comfyui@1 process is only
# READ (/proc/PID/cmdline, environ) - exactly what devcomfy.sh does. Last line: RT3_DEVC_TEST PASS|FAIL.
set -u
R=/data/ep01/ops4k/RT3
C=$R/code
T=$R/tests
W=$T/work_devc
P=8199
PROD4K=/home/lmserver/mf1207/prod4k.sh
ORIG=/home/lmserver/mf1207/ops4k/devcomfy.sh
NF=0
ok() { echo "PASS $*"; }
bad() { echo "FAIL $*"; NF=$((NF + 1)); }
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 2; }
curl -sf -m 2 "http://127.0.0.1:$P/system_stats" > /dev/null 2>&1 && { echo "port $P busy, not testing"; exit 2; }
rm -rf "$W"
mkdir -p "$W/dev" "$W/gw" "$W/bin" || exit 2
ln -s /opt/ai/ComfyUI/models "$W/dev/models"
ln -s /opt/ai/ComfyUI/input "$W/dev/input"
cp "$T/fake_main.py" "$W/dev/main.py"
printf '#!/bin/sh\nexit 0\n' > "$W/bin/nvidia-smi"
chmod +x "$W/bin/nvidia-smi"
LOG=$W/devc.log
dc() {  # script, then args; env: ADD
  env PATH="$W/bin:$PATH" GPUWIN_DIR="$W/gw" DEVCOMFY_DIR="$W/dev" DEVCOMFY_PORT=$P DEVCOMFY_ALLOW_NO_WINDOW=1 \
    DEVCOMFY_START_TIMEOUT=30 DEVCOMFY_ENV_ADD="${ADD:-}" bash "$@" >> "$LOG" 2>&1
}
devpid() { grep -o 'DEVCOMFY UP pid=[0-9]*' "$LOG" | tail -n 1 | cut -d= -f2; }
nothing_left() {
  local d
  for d in /proc/[0-9]*; do [ "$(readlink "$d/cwd" 2>/dev/null)" = "$W/dev" ] && return 1; done
  ! curl -sf -m 2 "http://127.0.0.1:$P/system_stats" > /dev/null 2>&1
}

echo "== 0 sources"
m=$(md5sum "$ORIG" | cut -c1-32)
[ "$m" = fea37771d88d3f8adec55ed177930619 ] && ok "devcomfy.sh is still fea37771 (the copy's base)" || bad "devcomfy.sh changed: $m"
nd=$(diff "$ORIG" "$C/devcomfy_rt3.sh" | grep -c '^[<>]')
echo "INFO diff devcomfy.sh -> devcomfy_rt3.sh: $nd changed lines; removed lines:"
diff "$ORIG" "$C/devcomfy_rt3.sh" | grep '^<' | cut -c1-160
pid1=$(systemctl show -p MainPID --value comfyui@1)
echo "INFO prod comfyui@1 pid $pid1 env: $(tr '\0' '\n' < /proc/$pid1/environ | grep -E '^(SEEDVR2_|CMP50_)' | tr '\n' ' ')"

echo "== 1 env profile from prod4k.sh"
CENV=$(python3 -B "$C/rt3_envcheck.py" --prod4k "$PROD4K")
[ "$CENV" = "SEEDVR2_RESIDENT=1 SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904 CMP50_TVE=1" ] \
  && ok "pass C = [$CENV]" || bad "pass C parsed as [$CENV]"
BENV=$(python3 -B "$C/rt3_envcheck.py" --prod4k "$PROD4K" --pass B)
[ "$BENV" = "SEEDVR2_RESIDENT=1 CMP50_TVE=1" ] && ok "pass B = [$BENV]" || bad "pass B parsed as [$BENV]"
python3 -B "$C/rt3_envcheck.py" --prod4k "$PROD4K" --pass X > /dev/null 2>&1 \
  && bad "negative control: missing pass X accepted" || ok "negative control: missing pass X refused"
printf 'C_ENV="Environment=CMP50_TVE=1\nEnvironment=PATH=/tmp"\n' > "$W/bad_prod4k.sh"
python3 -B "$C/rt3_envcheck.py" --prod4k "$W/bad_prod4k.sh" > /dev/null 2>&1 \
  && bad "negative control: PATH in C_ENV accepted" || ok "negative control: PATH in C_ENV refused"

echo "== 2 start with pass C (what the gate does), envcheck, stop"
: > "$LOG"
ADD=$CENV dc "$C/devcomfy_rt3.sh" 1 start
rc=$?
d=$(devpid)
if [ "$rc" = 0 ] && [ -n "$d" ] && grep -q "env equal to prod comfyui@1 (pid $pid1) + DEVCOMFY_ENV_ADD \[$CENV\]" "$LOG"; then
  ok "start rc 0, pid $d, devcomfy start check: env = prod + ADD"
else
  bad "start rc $rc pid '${d:-}'"; tail -n 8 "$LOG"
fi
if [ -n "$d" ]; then
  # shellcheck disable=SC2086
  r=$(python3 -B "$C/rt3_envcheck.py" --pid "$d" $CENV)
  case "$r" in "ENVCHECK PASS"*) ok "gate G_ENV check: $r" ;; *) bad "gate G_ENV check: $r" ;; esac
  r=$(python3 -B "$C/rt3_envcheck.py" --pid "$d" CMP50_TVE=0)
  case "$r" in "ENVCHECK FAIL"*) ok "negative control: CMP50_TVE=0 expectation -> $r" ;; *) bad "negative control passed: $r" ;; esac
  for k in CUDA_VISIBLE_DEVICES PYTORCH_CUDA_ALLOC_CONF LD_LIBRARY_PATH PATH; do
    pv=$(tr '\0' '\n' < /proc/$pid1/environ | sed -n "s/^$k=//p")
    dv=$(tr '\0' '\n' < /proc/$d/environ | sed -n "s/^$k=//p")
    [ "$pv" = "$dv" ] && ok "dev $k = prod ($dv)" || bad "dev $k='$dv' prod '$pv'"
  done
  tr '\0' '\n' < /proc/$pid1/cmdline > "$W/p.args"
  tr '\0' '\n' < /proc/$d/cmdline > "$W/d.args"
  nd=$(diff "$W/p.args" "$W/d.args" | grep -c '^>')
  [ "$nd" = 2 ] && ok "dev argv = prod argv except --port/--output-directory ($(diff "$W/p.args" "$W/d.args" | grep '^>' | tr '\n' ' '))" \
    || bad "dev argv differs from prod in $nd places"
fi
dc "$C/devcomfy_rt3.sh" 1 stop
grep -q "DEVCOMFY DOWN card=1" "$LOG" && nothing_left && ok "stop: down, no process in the mock tree, port closed" || bad "stop"

echo "== 3 negative control: a dev env that is NOT pass C (CMP50_TVE=0, SEEDVR2_RESIDENT=0) -> gate G_ENV FAIL"
# (the live comfyui@1 env itself cannot serve as the negative case: since 03:25Z its drop-ins already carry pass C)
: > "$LOG"
ADD="CMP50_TVE=0 SEEDVR2_RESIDENT=0" dc "$C/devcomfy_rt3.sh" 1 start
d=$(devpid)
if [ -n "$d" ]; then
  # shellcheck disable=SC2086
  r=$(python3 -B "$C/rt3_envcheck.py" --pid "$d" $CENV)
  case "$r" in "ENVCHECK FAIL"*) ok "non-pass-C dev env is caught: $r" ;; *) bad "non-pass-C dev env passed: $r" ;; esac
else
  bad "start failed"; tail -n 5 "$LOG"
fi
dc "$C/devcomfy_rt3.sh" 1 stop
nothing_left && ok "stopped" || bad "not stopped"
echo "INFO plain live env (ADD empty) would be: $(tr '\0' '\n' < /proc/$pid1/environ | grep -E '^(SEEDVR2_|CMP50_)' | sort | tr '\n' ' ')"

echo "== 3b repeated key: the last value wins, devcomfy start check and G_ENV agree"
: > "$LOG"
ADD="$CENV CMP50_TVE6=0 CMP50_TVE6=1" dc "$C/devcomfy_rt3.sh" 1 start
d=$(devpid)
if [ -n "$d" ]; then
  # shellcheck disable=SC2086
  r=$(python3 -B "$C/rt3_envcheck.py" --pid "$d" $CENV CMP50_TVE6=1)
  case "$r" in "ENVCHECK PASS"*) ok "repeated key: $r" ;; *) bad "repeated key: $r" ;; esac
  n6=$(tr '\0' '\n' < /proc/$d/environ | grep -c '^CMP50_TVE6=')
  [ "$n6" = 1 ] && ok "CMP50_TVE6 set once in the dev env" || bad "CMP50_TVE6 appears $n6 times"
else
  bad "start failed"; tail -n 5 "$LOG"
fi
dc "$C/devcomfy_rt3.sh" 1 stop
nothing_left && ok "stopped" || bad "not stopped"

echo "== 4 negative control: refused DEVCOMFY_ENV_ADD"
for a in "PATH=/tmp" "CMP50_TVE=1;id" "LD_PRELOAD=/x.so" "cmp50_tve=1"; do
  : > "$LOG"
  ADD=$a dc "$C/devcomfy_rt3.sh" 1 start
  rc=$?
  if [ "$rc" != 0 ] && grep -q "DEVCOMFY_ENV_ADD: .* refused" "$LOG" && nothing_left; then
    ok "ADD '$a' refused, nothing started"
  else
    bad "ADD '$a': rc $rc"; tail -n 3 "$LOG"
  fi
done

echo "== 5 negative control: mutant copy that drops the ADD append -> start check must fail and stop"
grep -v 'for k in $ADDKEYS; do ENVS+=' "$C/devcomfy_rt3.sh" > "$W/devc_mutant.sh"
nl=$(( $(wc -l < "$C/devcomfy_rt3.sh") - $(wc -l < "$W/devc_mutant.sh") ))
[ "$nl" = 1 ] && ok "mutant: 1 line removed" || bad "mutant removed $nl lines"
: > "$LOG"
ADD=$CENV dc "$W/devc_mutant.sh" 1 start
rc=$?
if [ "$rc" != 0 ] && grep -q "env differs from prod comfyui@1 + DEVCOMFY_ENV_ADD" "$LOG" && nothing_left; then
  ok "mutant start refused by its own env check ($(grep -o 'env differs.*' "$LOG" | cut -c1-150)), nothing left"
else
  bad "mutant start rc $rc"; tail -n 5 "$LOG"
fi

echo "== 6 cleanup"
nothing_left && ok "no mock process, port $P closed" || bad "leftovers"
rm -rf "$W"
[ "$NF" = 0 ] && echo "RT3_DEVC_TEST PASS" || echo "RT3_DEVC_TEST FAIL ($NF)"
