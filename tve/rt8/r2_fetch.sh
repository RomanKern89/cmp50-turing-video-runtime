#!/bin/bash
# RT8: copy read-only sources for local reading into /tmp/rt8src (tar), prior bench logs. No GPU.
C=/opt/ai/ComfyUI
SP=/data/ai-venv-cu130/lib/python3.12/site-packages
D=/tmp/rt8src
rm -rf $D; mkdir -p $D/comfy $D/ck $D/seedvr2 $D/logs
cp $C/comfy/quant_ops.py $C/comfy/ops.py $C/comfy/utils.py $C/comfy/model_detection.py $C/comfy/model_management.py $D/comfy/
cp -r $SP/comfy_kitchen/*.py $SP/comfy_kitchen/tensor $SP/comfy_kitchen/backends/cuda/__init__.py $D/ck/ 2>/dev/null
cp $SP/comfy_kitchen/backends/cuda/__init__.py $D/ck/cuda_init.py
cp $SP/comfy_kitchen/backends/eager/quantization.py $D/ck/eager_quantization.py
cp $SP/comfy_kitchen/backends/eager/__init__.py $D/ck/eager_init.py
cp $SP/comfy_kitchen/backends/triton/quantization.py $D/ck/triton_quantization.py
cp $SP/comfy_kitchen/backends/triton/__init__.py $D/ck/triton_init.py
# seedvr2 model code location
ls -d $C/comfy/ldm/seedvr* $C/comfy_extras/*seedvr* $C/custom_nodes/*eed* 2>/dev/null
for p in $C/comfy/ldm/seedvr2 $C/comfy/ldm/seedvr; do [ -d $p ] && cp -r $p $D/seedvr2/; done
cp /home/lmserver/vid1206/bench_k*.log /home/lmserver/vid1206/bench_vae.log $D/logs/ 2>/dev/null
# symbols of the cuda .so (int8 kernels)
nm -D --defined-only $SP/comfy_kitchen/backends/cuda/_C.abi3.so 2>/dev/null | grep -i "int8\|imma\|cutlass\|gemm" | head -40 > $D/logs/so_syms.txt
strings $SP/comfy_kitchen/backends/cuda/_C.abi3.so | grep -i "sm75\|sm_75\|imma\|int8_gemm\|int8_linear\|cublasLt\|cutlass" | sort -u | head -80 > $D/logs/so_strings.txt
cuobjdump --list-elf $SP/comfy_kitchen/backends/cuda/_C.abi3.so 2>/dev/null | head -40 > $D/logs/so_elf.txt || /usr/local/cuda-12.8/bin/cuobjdump --list-elf $SP/comfy_kitchen/backends/cuda/_C.abi3.so 2>/dev/null | head -40 > $D/logs/so_elf.txt
/usr/local/cuda-12.8/bin/cuobjdump --list-elf $SP/comfy_kitchen/backends/cuda/_C.abi3.so 2>&1 | head -60 > $D/logs/so_elf.txt
ls -la $SP/comfy_kitchen/backends/cuda/_C.abi3.so
tar czf /tmp/rt8src.tgz -C /tmp rt8src
ls -la /tmp/rt8src.tgz
echo FETCH_DONE
