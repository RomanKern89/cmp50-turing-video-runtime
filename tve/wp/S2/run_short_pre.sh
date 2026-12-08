#!/bin/bash
D=/data/ep01/ops4k/S2/mockshort/dev
rm -rf "$D"; mkdir -p "$D/custom_nodes/cmp50_turing"
cp /opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing/__init__.py "$D/custom_nodes/cmp50_turing/"
M0=$(md5sum < "$D/custom_nodes/cmp50_turing/__init__.py")
cd /data/ep01/ops4k/S2
S2_GATE_PREFLIGHT=1 S2_GATE_DEV=$D timeout 120 bash s2_gate.sh 0; echo "rc=$?"
M1=$(md5sum < "$D/custom_nodes/cmp50_turing/__init__.py")
[ "$M0" = "$M1" ] && [ ! -e "$D/custom_nodes/cmp50_turing/prores_async.py" ] && echo "RESTORED_OK" || echo "RESTORE_BAD"
P=$(ls -dt /data/ep01/ops4k/S2/preflight_* | head -1); cat "$P/gate_checks.tsv"; python3 -c "import json;print(json.load(open('$P/meta.json')))"
echo "--- refusal outside a window (real dev, no GPUWIN_CARD):"
timeout 60 bash s2_gate.sh 0 2>&1 | tail -n 2; echo "rc=$?"
