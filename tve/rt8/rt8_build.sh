#!/bin/bash
# RT8: compile rt8_peak.cu -> rt8_peak.cubin (sm_75) on the CPU, print ptxas usage and SASS MMA counts. No GPU use.
set -u
D=/data/ep01/ops4k/RT8
cd "$D" || { echo "no $D"; exit 1; }
NVCC=/usr/local/cuda-12.8/bin/nvcc
nice -n 19 $NVCC -ccbin /usr/bin/g++-13 -O3 -arch=sm_75 -cubin -Xptxas -v -o rt8_peak.cubin.tmp rt8_peak.cu 2>&1
RC=$?
echo "BUILD_RC=$RC"
[ $RC = 0 ] || exit 1
mv -f rt8_peak.cubin.tmp rt8_peak.cubin
/usr/local/cuda-12.8/bin/cuobjdump -sass rt8_peak.cubin > rt8_peak.sass 2>&1
echo "IMMA_in_imma_kernel=$(awk '/Function : rt8_imma_peak/{f=1} /Function : rt8_hmma_peak/{f=0} f' rt8_peak.sass | grep -c 'IMMA.8816')"
echo "HMMA_in_hmma_kernel=$(awk '/Function : rt8_hmma_peak/{f=1} /Function : rt8_imma_peak/{f=0} f' rt8_peak.sass | grep -c 'HMMA.1688')"
echo "LOCALMEM=$(grep -cE 'STL|LDL' rt8_peak.sass)"
md5sum rt8_peak.cu rt8_peak.cubin
echo BUILD_DONE
