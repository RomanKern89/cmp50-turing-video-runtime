#!/bin/bash
# build tve_conv.cubin for sm_75 with nvcc 12.8; prints register/spill usage
cd /home/lmserver/tve
/usr/local/cuda-12.8/bin/nvcc -ccbin /usr/bin/g++-13 -O3 -arch=sm_75 -cubin -Xptxas -v -lineinfo -o tve_conv.cubin tve_conv.cu 2>&1
echo "BUILD_RC=$?"
ls -la tve_conv.cubin 2>/dev/null
/usr/local/cuda-12.8/bin/cuobjdump -sass tve_conv.cubin 2>/dev/null | grep -cE "HMMA" | sed 's/^/HMMA_count=/'
/usr/local/cuda-12.8/bin/cuobjdump -sass tve_conv.cubin 2>/dev/null | grep -cE "LDSM" | sed 's/^/LDSM_count=/'
/usr/local/cuda-12.8/bin/cuobjdump -sass tve_conv.cubin 2>/dev/null | grep -cE "STL|LDL" | sed 's/^/LOCALMEM_count=/'
chown -R lmserver: /home/lmserver/tve
echo BUILD_DONE
