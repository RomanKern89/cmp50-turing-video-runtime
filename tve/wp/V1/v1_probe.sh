#!/bin/bash
# V1 probe (read only): where prod loads the TVE patch from, sha256 of the live vae.py, server copies of tve_patch.py.
D=/opt/ai/ComfyUI/comfy/ldm/seedvr
echo "== live seedvr dir"
ls -la $D/ 2>&1 | head -40
echo "== sha256 live vae.py / tve_rt.py / cubin"
sha256sum $D/vae.py $D/tve_rt.py $D/tve_conv.cubin
echo "== backups of vae.py"
ls -la $D/vae.py.bak* 2>&1
for f in $D/vae.py.bak*; do sha256sum "$f"; grep -c "CMP50 TVE" "$f"; done 2>/dev/null
echo "== TVE markers in live vae.py"
grep -n "CMP50 TVE\|_tve_taps(self\|_tve_buffered(buf\|def push_frames\|frame.clone(memory_format" $D/vae.py
echo "== server copies of tve_patch.py / tve.py"
for d in /home/lmserver/tve /home/lmserver/tve4 /home/lmserver/tve5; do
  if [ -d $d ]; then echo "-- $d"; ls -la $d | head -40; sha256sum $d/tve_patch.py $d/tve.py 2>/dev/null; fi
done
echo "== CMP50_TVE users in ComfyUI tree (custom_nodes + comfy), env of workers"
grep -rl "CMP50_TVE" /opt/ai/ComfyUI/custom_nodes /opt/ai/ComfyUI/comfy 2>/dev/null
grep -rl "CMP50_TVE" /etc/systemd/system 2>/dev/null
systemctl cat comfyui@0 2>/dev/null | grep -n "Environment\|ExecStart\|EnvironmentFile" | head -20
echo "== dev tree"
ls -la /opt/ai/ComfyUI-dev 2>&1 | head -5
ls -la /opt/ai/ComfyUI-dev/comfy/ldm/seedvr 2>&1 | head -20
sha256sum /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py 2>/dev/null
echo "== gpuwin and ops4k"
ls -la /data/ep01/gpuwin /data/ep01/ops4k 2>&1 | head -40
ls -la /home/lmserver/mf1207/gpuwin.sh /data/ep01/ops4k/W0 2>&1 | head -20
echo "== prod4k state"
tail -n 5 /data/ep01/prod4k.log
ls -la /data/ep01/prod4k.pause.g* /data/ep01/prod4k.idle.g* /data/ep01/gpuwin.lock.g* 2>&1
echo "== venv"
ls -la /data/ai-venv-cu130/bin/python
echo "== latents/frames of shot 040 candidates"
ls -la /data/ep01 2>&1 | head -60
echo PROBE_DONE
