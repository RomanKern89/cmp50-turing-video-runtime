#!/bin/bash
# build the v4 cubin in /home/lmserver/tve4 (CPU only: nvcc 12.8 + g++-13), print per-kernel registers/spills
cd /home/lmserver/tve4 || exit 1
/usr/local/cuda-12.8/bin/nvcc -ccbin /usr/bin/g++-13 -O3 -arch=sm_75 -cubin -Xptxas -v -lineinfo -o tve_conv.cubin tve_conv.cu 2>&1 | grep -E "Compiling|registers|spill|error|warning" | sed 's/ptxas info    : //'
echo "RC=${PIPESTATUS[0]}"
/usr/local/cuda-12.8/bin/cuobjdump -sass tve_conv.cubin | grep -E "Function|HMMA" | awk '/Function/{if(n)print name, n; name=$0; n=0} /HMMA/{n++} END{print name, n}'
ls -la tve_conv.cubin; md5sum tve_conv.cu
chown -R lmserver: /home/lmserver/tve4
