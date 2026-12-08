#!/bin/bash
# Build TVE v5 (CPU only: nvcc 12.8 + g++-13, the build4.sh flags) and the gate-only cubins; print registers / spills
# per kernel and write SASS dumps for sass_k1.py. Never touches /home/lmserver/tve4 (v4 = reference and rollback)
# or the ComfyUI trees. Run as lmserver, nice 19 (the EP01 run owns the CPU).
#   /home/lmserver/tve5/tve_conv_v5.cubin   production v5: tve5_* (K-2 table) + tve5c_* (channels_last filter), K-1 order
#   /home/lmserver/tve5/tve_ladder.cubin    ablation ladder R0-R5 (speed only, after the EP01 run)
#   /data/ep01/ops4k/K1/cubin/              gate-only: v4_rebuild (reproducibility of the v4 binary),
#                                           v5_order0 (-DTVE_MMA_ORDER=0: tve5c_* = v4 itself, tve5_* = K-2 only),
#                                           v5_kswap (-DTVE_MMA_ORDER=2: k 8-15 before k 0-7, NEGATIVE CONTROL)
set -u
S=/home/lmserver/tve5
G=/data/ep01/ops4k/K1
NVCC=/usr/local/cuda-12.8/bin/nvcc
OBJ=/usr/local/cuda-12.8/bin/cuobjdump
FLAGS="-ccbin /usr/bin/g++-13 -O3 -arch=sm_75 -cubin -Xptxas -v -lineinfo"
mkdir -p $G/cubin $G/sass
fail=0

build() {  # build DIR OUT SRC [defines...]: compile in DIR (relative source name, as build4.sh), log next to OUT
  local dir=$1 out=$2 src=$3
  shift 3
  (cd "$dir" && nice -n 19 $NVCC $FLAGS "$@" -o "$out" "$src") > "$out.log" 2>&1
  local rc=$?
  echo "BUILD $(basename "$out") rc=$rc defines: $*"
  grep -E "Compiling|registers|spill|error|warning" "$out.log" | sed 's/ptxas info    : //'
  [ $rc -eq 0 ] || fail=1
  $OBJ -sass "$out" > "$G/sass/$(basename "$out" .cubin).sass" 2>&1
}

build $S $S/tve_conv_v5.cubin tve_conv_v5.cu
build /home/lmserver/tve4 $G/cubin/v4_rebuild.cubin tve_conv.cu
build $S $G/cubin/v5_order0.cubin tve_conv_v5.cu -DTVE_MMA_ORDER=0
build $S $G/cubin/v5_kswap.cubin tve_conv_v5.cu -DTVE_MMA_ORDER=2
build $S $S/tve_ladder.cubin tve_ladder.cu
$OBJ -sass /home/lmserver/tve4/tve_conv.cubin > $G/sass/v4_installed.sass 2>&1
cp -p $S/tve_conv_v5.cubin $G/cubin/v5.cubin

echo "== kernels per cubin"
for f in $S/tve_conv_v5.cubin $G/cubin/*.cubin $S/tve_ladder.cubin; do
  echo "$(basename $f): $($OBJ -symbols $f | grep -oE '(tve5c?|tve|ladder)_[a-z0-9_]+' | sort -u | tr '\n' ' ')"
done
echo "== v4 rebuild vs installed v4 cubin (same toolchain and flags -> same bytes expected)"
md5sum /home/lmserver/tve4/tve_conv.cubin $G/cubin/v4_rebuild.cubin /opt/ai/ComfyUI/comfy/ldm/seedvr/tve_conv.cubin
cmp -s /home/lmserver/tve4/tve_conv.cubin $G/cubin/v4_rebuild.cubin && echo "V4_REBUILD_IDENTICAL" || echo "V4_REBUILD_DIFFERS"
echo "== md5"
md5sum $S/tve_conv_v5.cu $S/tve_ladder.cu $S/tve.py $S/tve_bench5.py $S/build5.sh $S/*.cubin $G/cubin/*.cubin 2>&1
[ $fail -eq 0 ] && echo "BUILD5_OK" || echo "BUILD5_FAIL"
