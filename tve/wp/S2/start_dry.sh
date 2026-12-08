#!/bin/bash
cd /data/ep01/ops4k/S2 && nohup bash s2_dry_all.sh > /data/ep01/ops4k/S2/dry_all.log 2>&1 < /dev/null &
echo started $!
