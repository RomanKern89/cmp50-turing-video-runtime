#!/bin/bash
# P0: read progress_state code + hook (read-only)
C=/opt/ai/ComfyUI
echo "--- progress.py 1-240"
sed -n '1,240p' $C/comfy_execution/progress.py
echo "--- main.py 385-405, 455-492"
sed -n '385,405p;455,492p' $C/main.py
echo "--- server.py 337-380, 1480-1530"
sed -n '337,380p;1480,1530p' $C/server.py
echo "--- execution.py 495-510, 735-835"
sed -n '495,510p;735,835p' $C/execution.py
