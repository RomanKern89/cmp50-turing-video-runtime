#!/bin/bash
# P0: ProgressRegistry + where start/finish_progress are called (read-only)
C=/opt/ai/ComfyUI
sed -n '238,345p' $C/comfy_execution/progress.py
echo "--- execution.py start/finish_progress"
grep -n "start_progress\|finish_progress\|def execute(\|return (ExecutionResult\|cached = await\|if cached is not None" $C/execution.py | head -n 30
echo "--- execution.py 440-470"
sed -n '440,470p' $C/execution.py
echo "--- execution.py 575-600"
sed -n '575,600p' $C/execution.py
