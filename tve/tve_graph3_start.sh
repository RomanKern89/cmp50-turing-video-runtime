#!/bin/bash
chmod +x /home/lmserver/tve/tve_graph3.sh /home/lmserver/tve/tve_install4.sh
systemctl reset-failed ep01-tvegraph3 2>/dev/null
systemd-run --unit=ep01-tvegraph3 --collect /home/lmserver/tve/tve_graph3.sh
sleep 3; systemctl is-active ep01-tvegraph3; cat /data/ep01/tve_graph3.log; tail -n 3 /home/lmserver/tve/session2.log
