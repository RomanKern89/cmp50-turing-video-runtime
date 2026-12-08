#!/bin/bash
# CPU-only checks of k1v1_gate.sh on the server (no GPU): normal dry run + two negative controls
K=/data/ep01/ops4k/K1
chmod 755 $K/k1v1_gate.sh
ls -la $K/k1v1_gate.sh
echo "=== DRY normal"
K1V1_DRY=1 nice -n 19 $K/k1v1_gate.sh > $K/gatedry_normal.out 2>&1; echo "rc=$?"
grep -E "^(STEP|K1V1|  [A-Z0-9]{2,4} )" $K/gatedry_normal.out
echo "=== NEG md5: v4 dir = v3 tree (/home/lmserver/tve)"
K1V1_DRY=1 K1V1_T4=/home/lmserver/tve nice -n 19 $K/k1v1_gate.sh > $K/gatedry_negmd5.out 2>&1; echo "rc=$?"
grep -E "refuse|K1V1_GATE" $K/gatedry_negmd5.out
echo "=== NEG clock: limit 60 s"
K1V1_DRY=1 K1V1_LIMIT=60 nice -n 19 $K/k1v1_gate.sh > $K/gatedry_negclock.out 2>&1; echo "rc=$?"
grep -E "^(STEP|K1V1_GATE)" $K/gatedry_negclock.out
echo "=== NEG card: no CUDA_VISIBLE_DEVICES, not dry"
env -u CUDA_VISIBLE_DEVICES $K/k1v1_gate.sh > $K/gatedry_negcard.out 2>&1; echo "rc=$?"
grep -E "refuse|K1V1_GATE" $K/gatedry_negcard.out
ls -d $K/gate_* 2>&1
echo GATEDRY_DONE
