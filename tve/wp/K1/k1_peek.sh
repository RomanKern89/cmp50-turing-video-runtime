#!/bin/bash
cat /home/lmserver/tve/p_ab1024.log
echo ====
cat /data/ep01/ops4k/V1/stress_cpu.log | tail -5
echo ====
cat /home/lmserver/mf1207/ops4k/w0_smoke.sh
echo ====
grep -nE "usage|--bg|MAXMIN|RuntimeMaxSec|GPUWIN_|Environment|setenv|-p " /home/lmserver/mf1207/ops4k/gpuwin.sh | head -60
