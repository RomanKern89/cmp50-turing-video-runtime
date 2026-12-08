#!/bin/bash
# W0 recon 2 (read-only): /free semantics, RESIDENT caches, TVE module path, user dir, absolute paths in tree.
C=/opt/ai/ComfyUI
echo "=== vae.py 405-440"; sed -n '405,440p' $C/comfy/ldm/seedvr/vae.py
echo "=== vae.py TVE loader paths"; grep -nE '_TVE_|\.so|cubin|load_module|ctypes|os\.path\.(dirname|join)|/opt/ai|/data/' $C/comfy/ldm/seedvr/vae.py | cut -c1-200 | head -n 40
echo "=== server.py /free"; grep -n -A 14 'routes.post("/free")' $C/server.py
echo "=== main.py prompt_worker flags"; grep -n -E 'get_flags|unload_models|free_memory|e.reset|soft_empty_cache|timeout = ' $C/main.py
echo "=== user dir"; ls -laR $C/user | head -n 30
echo "=== temp dir"; ls -la $C/temp | head -n 10
echo "=== main.py temp cleanup"; grep -n -E 'cleanup_temp|temp_dir|rmtree' $C/main.py | head -n 20
echo "=== absolute /opt/ai/ComfyUI refs in py"; grep -rln --include=*.py '/opt/ai/ComfyUI' $C/comfy $C/comfy_extras $C/custom_nodes $C/*.py 2>/dev/null | head -n 20
echo "=== custom_nodes listing"; ls -la $C/custom_nodes $C/custom_nodes/cmp50_turing $C/custom_nodes/cmp50_studio
echo "=== cmp50_turing refs to paths"; grep -rnE '/data/|/opt/|\.so|cubin' $C/custom_nodes/cmp50_turing $C/custom_nodes/cmp50_studio 2>/dev/null | cut -c1-200 | head -n 30
echo "=== .git size"; du -sh $C/.git
echo "=== input/cmp50v sample"; ls -la $C/input/cmp50v | tail -n 5
echo "=== studio-cards head"; sed -n '1,80p' /usr/local/sbin/studio-cards
echo "=== gpu now"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== prod4k.log tail"; tail -n 6 /data/ep01/prod4k.log
echo "RECON2_END"
