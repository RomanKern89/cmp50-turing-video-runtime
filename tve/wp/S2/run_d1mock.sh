#!/bin/bash
# D1 mock test (root, CPU only); executable bits for the staged scripts
chmod 755 /data/ep01/ops4k/S2/d1/s2_deploy.sh /data/ep01/ops4k/S2/d1/s2_rollback.sh /data/ep01/ops4k/S2/s2_gate.sh
cd /data/ep01/ops4k/S2 || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
md5sum stage/* d1/* /data/ep01/ops4k/S1/verify_masters.py | sed 's/^/md5 /'
timeout 800 nice -n 19 python3 -B d1/s2_d1_mock.py /data/ep01/ops4k/S2/d1mock > d1mock.log 2>&1
echo "rc=$?" >> d1mock.log
cut -c1-420 d1mock.log
