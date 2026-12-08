#!/bin/bash
# RT8: make the gate executable and prove its refusal branch (no GPU is touched: it exits before python).
D=/data/ep01/ops4k/RT8
chmod 755 $D/rt8_gate.sh
ls -l $D/rt8_gate.sh $D/rt8_bench.py $D/rt8_peak.cubin
md5sum $D/rt8_gate.sh $D/rt8_bench.py $D/rt8_peak.cubin
env CUDA_VISIBLE_DEVICES= $D/rt8_gate.sh > $D/dry/gate_neg1.log 2>&1; echo "NEG empty CVD rc=$? (expect 10)"; tail -n 1 $D/dry/gate_neg1.log
env -u CUDA_VISIBLE_DEVICES $D/rt8_gate.sh > $D/dry/gate_neg2.log 2>&1; echo "NEG unset CVD rc=$? (expect 10)"; tail -n 1 $D/dry/gate_neg2.log
env CUDA_VISIBLE_DEVICES=0,1 $D/rt8_gate.sh > $D/dry/gate_neg3.log 2>&1; echo "NEG two cards rc=$? (expect 10)"; tail -n 1 $D/dry/gate_neg3.log
rmdir $D/run_* 2>/dev/null; ls -d $D/run_* 2>/dev/null | sed 's/^/LEFT: /'
chown -R lmserver:lmserver $D
echo GATECHK_DONE
