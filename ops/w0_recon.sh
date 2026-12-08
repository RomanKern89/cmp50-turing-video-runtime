#!/bin/bash
# W0 recon (read-only, run as root via lm.py sudo): how prod ComfyUI units are set up, env, GPU mapping, disk, logs.
# Prints only whitelisted env values (no secrets).
echo "=== date"; date -u +%FT%TZ
echo "=== systemd version"; systemctl --version | head -n 1
for n in 0 1; do
  echo "=== systemctl cat comfyui@$n"; systemctl cat comfyui@$n 2>&1
  echo "=== show comfyui@$n"; systemctl show comfyui@$n -p User -p Group -p MainPID -p WorkingDirectory -p ActiveEnterTimestamp -p ExecMainStartTimestamp -p KillMode -p Restart
  P=$(systemctl show comfyui@$n -p MainPID --value)
  echo "MainPID=$P exe=$(readlink /proc/$P/exe) user=$(stat -c %U /proc/$P)"
  echo "cmdline: $(tr '\0' ' ' < /proc/$P/cmdline)"
  echo "env keys:"; tr '\0' '\n' < /proc/$P/environ | cut -d= -f1 | tr '\n' ' '; echo
  echo "env whitelisted:"; tr '\0' '\n' < /proc/$P/environ | grep -E '^(SEEDVR2|CMP50|CUDA|PYTORCH|COMFY|HOME|PATH|LD_|PYTHON|TORCH|XDG|LANG|NVIDIA|TVE)[A-Z_]*=' | grep -v -i token
  echo "children:"; pgrep -P $P -a | cut -c1-200
done
echo "=== drop-in dirs"; ls -la /etc/systemd/system/comfyui@.service.d/ /etc/systemd/system/comfyui@0.service.d/ /etc/systemd/system/comfyui@1.service.d/ 2>&1
echo "=== nvidia-smi -L"; nvidia-smi -L
echo "=== gpu query"; nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.used,memory.total,compute_mode,utilization.gpu --format=csv,noheader
echo "=== compute apps"; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader
echo "=== ComfyUI tree top"; ls -la /opt/ai/ComfyUI | head -n 60
echo "=== du (top level, no follow)"; du -sh --apparent-size /opt/ai/ComfyUI 2>/dev/null; for d in /opt/ai/ComfyUI/*; do du -sh "$d" 2>/dev/null; done
echo "=== custom_nodes sizes"; du -sh /opt/ai/ComfyUI/custom_nodes/* 2>/dev/null | sort -h | tail -n 25
echo "=== big files in tree excl models/output/input/temp (>200M)"; find /opt/ai/ComfyUI -path /opt/ai/ComfyUI/models -prune -o -path /opt/ai/ComfyUI/output -prune -o -path /opt/ai/ComfyUI/input -prune -o -path /opt/ai/ComfyUI/temp -prune -o -type f -size +200M -print 2>/dev/null | head -n 30
echo "=== symlinks at top"; find /opt/ai/ComfyUI -maxdepth 2 -type l -printf '%p -> %l\n' 2>/dev/null | head -n 40
echo "=== extra_model_paths"; ls -la /opt/ai/ComfyUI/extra_model_paths.yaml 2>&1; grep -v '^\s*#' /opt/ai/ComfyUI/extra_model_paths.yaml 2>/dev/null | grep -v '^\s*$' | head -n 40
echo "=== df"; df -h / /opt /data /opt/ai 2>&1
echo "=== free"; free -g
echo "=== ComfyUI-dev exists?"; ls -la /opt/ai/ComfyUI-dev 2>&1 | head -n 5
echo "=== cli args (temp/input/output/base dirs)"; grep -nE 'temp-directory|input-directory|output-directory|base-directory|user-directory|database-url' /opt/ai/ComfyUI/comfy/cli_args.py
echo "=== cmp50_video.py md5 + key lines"; md5sum /data/studio-video/bin/cmp50_video.py; grep -nE 'COMFY_IN =|COMFY_OUT =|8188|def run_graph|def free_worker|time.sleep' /data/studio-video/bin/cmp50_video.py
echo "=== mf1207 md5"; md5sum /home/lmserver/mf1207/prod4k.sh /home/lmserver/mf1207/sr4k.py; cat /home/lmserver/mf1207/prod4k_chunk.txt
echo "=== ep01-prod4k unit"; systemctl show ep01-prod4k -p ActiveState -p SubState -p MainPID -p ActiveEnterTimestamp
echo "=== flags in /data/ep01"; ls -la /data/ep01/ | grep -E 'pause|idle|gpuwin|lock' ; ls -la /data/ep01/gpuwin /data/ep01/ops4k 2>&1 | head -n 20
echo "=== prod4k.log tail"; tail -n 25 /data/ep01/prod4k.log
echo "=== prod4k_g0 tail"; tail -n 12 /data/ep01/prod4k_g0.log
echo "=== prod4k_g1 tail"; tail -n 12 /data/ep01/prod4k_g1.log
echo "=== shot lists"; cat /home/lmserver/mf1207/prod4k_g0.txt; echo; cat /home/lmserver/mf1207/prod4k_g1.txt; echo
echo "=== SEEDVR2_RESIDENT usage"; grep -rn --include=*.py -E 'SEEDVR2_RESIDENT|SEEDVR2_CACHE_QUANT_BYTES|CMP50_TVE' /opt/ai/ComfyUI/comfy /opt/ai/ComfyUI/comfy_extras /opt/ai/ComfyUI/custom_nodes 2>/dev/null | cut -c1-220 | head -n 30
echo "=== studio-cards / deadman"; systemctl list-timers --all 2>/dev/null | grep -i deadman; ls -la /usr/local/sbin/studio-cards
echo "=== sudo for lmserver"; id lmserver
echo "=== needrestart conf"; cat /etc/needrestart/conf.d/90-studio-norestart.conf 2>&1 | head -n 20
echo "=== python3 / curl"; command -v python3 curl flock rsync systemd-run; python3 --version
echo "=== /data/comfy-out"; ls -la /data/comfy-out/ 2>&1
echo "=== devsr"; ls -la /data/ep01/devsr 2>&1 | head -n 5
echo "RECON_END"
