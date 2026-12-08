#!/bin/bash
# RT8 read-only: what "N MB Staged" means under dynamic VRAM and how DiT weights reach the GPU during a forward.
C=/opt/ai/ComfyUI
echo "== where the Staged line is printed"
grep -rn "Staged" $C/comfy/*.py 2>/dev/null | head -5
F=$(grep -rln "prepared for dynamic VRAM loading" $C/comfy/*.py 2>/dev/null | head -1)
echo "== file: $F"
L=$(grep -n "prepared for dynamic VRAM loading" "$F" | head -1 | cut -d: -f1)
[ -n "$L" ] && sed -n "$((L-90)),$((L+5))p" "$F"
echo "== comfy_aimdo package"
P=$(/usr/bin/python3 - <<'EOF'
import glob
c = glob.glob('/data/ai-venv-cu130/lib/python3.12/site-packages/comfy_aimdo*')
print(' '.join(c))
EOF
)
echo "$P"
for d in $P; do [ -d "$d" ] && ls -la "$d" | head -30; done
echo "== vbar / aimdo usage in comfy"
grep -rn "aimdo\|vbar" $C/comfy/model_management.py $C/comfy/model_patcher.py $C/comfy/ops.py 2>/dev/null | head -60
echo "== memory per card now (read-only)"
nvidia-smi --query-gpu=index,memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader
echo R6_DONE
