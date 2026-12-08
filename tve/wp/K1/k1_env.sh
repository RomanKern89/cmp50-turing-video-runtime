#!/bin/bash
systemctl cat comfyui@0 2>&1 | grep -vE "^#" | grep -iE "Environment|ExecStart|User|WorkingDir" 
ls /etc/systemd/system/comfyui@0.service.d/ 2>&1
cat /etc/systemd/system/comfyui@0.service.d/*.conf 2>/dev/null | grep -iE "Environment" | sed -E 's/(TOKEN|KEY|PASS)[^ ]*/\1=***/g'
ls -la /data/ai-venv-cu130/bin/python* 2>&1 | head
ls -ld /data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib 2>&1
which nvcc; ls /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda-12.8/bin/cuobjdump 2>&1
nproc; free -g | head -2
