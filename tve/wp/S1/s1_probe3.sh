#!/bin/bash
cd /opt/ai/ComfyUI
git log -1 --format='%H %cd' 2>/dev/null
grep -n "def prompt_worker" -A 80 main.py | head -120
echo "=== get_flags/set_flag"
grep -rn "def get_flags\|def set_flag\|def task_done\|def get_current_queue\|def get_history\|def put\b\|def get(self" execution.py | head
echo "=== server routes"
grep -n "routes.post(\"/free\")\|routes.get(\"/queue\")\|routes.get(\"/history/{prompt_id}\")\|routes.post(\"/prompt\")" server.py
echo "=== RESIDENT"
grep -rln "SEEDVR2_RESIDENT" --include=*.py . 2>/dev/null | head
grep -rn "class SeedVR2Preprocess" --include=*.py . 2>/dev/null | head
systemctl show ep01-prod4k -p Environment -p ActiveEnterTimestamp 2>&1
