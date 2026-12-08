#!/bin/bash
set -euo pipefail
ls -ld /data/ep01/ops4k 2>/dev/null || echo "ops4k absent"
mkdir -p /data/ep01/ops4k/S1
chown lmserver:lmserver /data/ep01/ops4k/S1
ls -ld /data/ep01/ops4k /data/ep01/ops4k/S1
df -h /data/comfy-out/0 /data/ep01/sr4k | tail -n 2
ls -ld /data/studio-video/bin /data/studio-video/bin/__pycache__ 2>&1
