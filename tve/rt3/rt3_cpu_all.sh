#!/bin/bash
# RT3: every CPU gate in sequence (one at a time, 4 threads, nice 19).
# Run as root via lm.py scmd. Prints one line per gate; last line RT3_CPU_ALL PASS|FAIL.
set -u
R=/data/ep01/ops4k/RT3
T=$R/tests
RUN="bash $T/rt3_cpu_run.sh"
FAIL=""
last_log() { ls -t $R/logs/"$1"_*.log | head -n 1; }
one() {   # name, then the runner arguments
  local n=$1; shift
  $RUN "$@" > /dev/null
  local L; L=$(last_log "$n")
  local r; r=$(grep -E '^RESULT' "$L" | tail -n 1)
  echo "$n | $(basename "$L") | PASS lines $(grep -c '^PASS' "$L") FAIL lines $(grep -c '^FAIL' "$L") | $r"
  case "$r" in "RESULT PASS"*) ;; *) FAIL="$FAIL $n";; esac
}
one test_lanczos_cpu test_lanczos_cpu.py $R/code /data/ep01/wan/040/master.mov 6
one test_tail_cpu test_tail_cpu.py /opt/ai/ComfyUI $R/code
one test_gate_cpu test_gate_cpu.py $R/code $T/work_gate 040
one test_master_cpu test_master_cpu.py $R/code $T/work_master
one test_post_cpu test_post_cpu.py
# (the gate preflight runs separately as lmserver: lm.py cmd "RT3_GATE_PREFLIGHT=1 bash $R/rt3_gate.sh 1 040 15")
chown -R lmserver:lmserver $R/logs 2>/dev/null
if [ -z "$FAIL" ]; then echo "RT3_CPU_ALL PASS"; else echo "RT3_CPU_ALL FAIL:$FAIL"; fi
