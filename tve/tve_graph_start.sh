#!/bin/bash
chmod +x /home/lmserver/tve/tve_graph.sh
systemctl reset-failed ep01-tvegraph 2>/dev/null
systemd-run --unit=ep01-tvegraph --collect /home/lmserver/tve/tve_graph.sh
sleep 5; systemctl is-active ep01-tvegraph; cat /data/ep01/tve_graph.log
