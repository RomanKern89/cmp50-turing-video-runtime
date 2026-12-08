G=/data/ep01/ops4k/S2/gate_20261208T193424Z
ls -la --time-style=full-iso $G | head; cat $G/gate_checks.tsv; grep -h 'mode\|"ts"' $G/meta.json
stat -c '%y %n' /data/ep01/ops4k/S2/s2_gate.sh
grep -n 's2_gate\|syntax\|S2_GATE' /data/ep01/gpuwin/S2_20261208T193158Z.log | head -20
bash -n /data/ep01/ops4k/S2/s2_gate.sh && echo BASHN_OK
