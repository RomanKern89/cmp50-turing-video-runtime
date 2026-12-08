#!/bin/bash
python3 /home/lmserver/mf1207/ops4k/vf/vf_perm.py 2010 240
echo "-- neg: refuse 2100/300"; python3 /home/lmserver/mf1207/ops4k/vf/vf_perm.py 2100 300; echo rc=$?
md5sum /etc/cmp50/gpu-vf.env /usr/local/sbin/cmp50-gpu-vf
echo DONE_MARK
