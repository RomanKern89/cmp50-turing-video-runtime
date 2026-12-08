#!/bin/bash
python3 /data/ep01/ops4k/S1/check_cv_import.py /data/ep01/ops4k/S1/cmp50_video.s11.py a1 s11 </dev/null; echo "rc=$?"
python3 /data/ep01/ops4k/S1/check_cv_import.py /data/ep01/ops4k/rollback_20261208T174823Z/cmp50_video.py a2 base </dev/null; echo "rc=$?"
echo "neg (base as s11 must fail):"
python3 /data/ep01/ops4k/S1/check_cv_import.py /data/ep01/ops4k/rollback_20261208T174823Z/cmp50_video.py a3 s11 </dev/null; echo "rc=$?"
