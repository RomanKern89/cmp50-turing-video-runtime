#!/bin/bash
chmod +x /home/lmserver/tve/tve_session2.sh
systemctl reset-failed tve-session2 2>/dev/null
systemd-run --unit=tve-session2 --collect /home/lmserver/tve/tve_session2.sh
sleep 3; systemctl is-active tve-session2; cat /home/lmserver/tve/session2.log 2>/dev/null; tail -n 6 /data/ep01/tve_graph.log
