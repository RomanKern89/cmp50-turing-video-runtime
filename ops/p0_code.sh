#!/bin/bash
# P0: read ComfyUI event code paths (read-only)
C=/opt/ai/ComfyUI
echo "--- server.py send_json / websocket_handler / send_sync"
grep -n "def send_json\|def send_sync\|def websocket_handler\|sid is None\|sockets = \|self.sockets\[\|clientId\|def publish_loop\|def send(\b\|async def send(" $C/server.py | head -n 40
echo "--- execution.py client_id / send_sync / add_message"
grep -n "client_id\|send_sync\|def add_message\|broadcast" $C/execution.py | head -n 60
echo "--- main.py hook / progress"
grep -n "send_sync\|def hook\|client_id\|progress" $C/main.py | head -n 30
echo "--- comfy_execution/progress.py"
grep -n "send_sync\|client_id\|def _send\|progress_state" $C/comfy_execution/progress.py 2>/dev/null | head -n 30
echo "--- comfy_api / latest util logging"
ls $C/comfy_execution/
echo "--- proc owners"
ps -o user=,pid=,etime=,cmd= -p $(pgrep -d, -f 'main.py --listen') | cut -c1-160
echo "--- system python aiohttp"
python3 -c "import aiohttp,sys; print('sys aiohttp', aiohttp.__version__, sys.version.split()[0])" 2>&1 | tail -n 1
ls -ld /data/ai-venv-cu130 /data/ai-venv-cu130/bin /data/ai-venv-cu130/bin/python
readlink -f /data/ai-venv-cu130/bin/python
