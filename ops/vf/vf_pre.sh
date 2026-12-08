#!/bin/bash
V=/home/lmserver/mf1207/ops4k/vf
chmod 755 $V/vf_win.sh $V/vfcard.py $V/vfcmp.py
md5sum $V/*
python3 -m py_compile $V/vfcard.py $V/vfcmp.py && bash -n $V/vf_win.sh && echo SRV_SYNTAX_OK
U0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader | tr -d ' ')
U1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader | tr -d ' ')
python3 $V/vfcard.py get $U0; python3 $V/vfcard.py get $U1
echo "-- neg: out of limits (must REFUSE, rc 2)"; python3 $V/vfcard.py set $U1 2200 240; echo rc=$?
echo "-- neg: bogus uuid (must fail)"; python3 $V/vfcard.py get GPU-00000000-0000-0000-0000-000000000000; echo rc=$?
python3 $V/vfcard.py get $U1
echo "-- comparator positive (008 vs 008)"; /usr/bin/time -f "%e s" python3 $V/vfcmp.py /data/ep01/sr4k/008/sr.mov /data/ep01/sr4k/008/sr.mov POS; echo rc=$?
echo "-- comparator negative (008 vs 005)"; python3 $V/vfcmp.py /data/ep01/sr4k/008/sr.mov /data/ep01/sr4k/005/sr.mov NEG; echo rc=$?
cat /data/ep01/sr4k/008/win.json; echo; cat /data/ep01/sr4k/005/win.json; echo
echo DONE_MARK
