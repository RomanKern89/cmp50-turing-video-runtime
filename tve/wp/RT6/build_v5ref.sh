#!/bin/bash
# RT6: v5 reference cubins from a read-only copy of tve_conv_v5.cu (k1v1 zone, md5 a94551f5) for the v6 bit-exactness
# checks: sm_86 (local RTX 3070 checks) and sm_75 (must equal k1v1's own build when that exists). CPU only.
set -u
S=/home/lmserver/rt6/ref_v5
cd $S || exit 1
md5sum tve_conv_v5.cu
for a in sm_75 sm_86; do
  nice -n 19 /usr/local/cuda-12.8/bin/nvcc -ccbin /usr/bin/g++-13 -O3 -arch=$a -cubin -Xptxas -v -lineinfo \
    -o v5_$a.cubin tve_conv_v5.cu > v5_$a.log 2>&1; echo "v5 $a rc=$?"
  grep -E "registers|spill" v5_$a.log | sed 's/ptxas info    : //' | head -4
done
md5sum *.cubin
ls -la /home/lmserver/tve5/ 2>&1 | head
