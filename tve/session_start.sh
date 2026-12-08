#!/bin/bash
chmod +x /home/lmserver/tve/tve_session.sh
systemctl reset-failed tve-session 2>/dev/null
systemd-run --unit=tve-session --collect /home/lmserver/tve/tve_session.sh
sleep 3; systemctl is-active tve-session; cat /home/lmserver/tve/session.log
