#!/bin/bash
# RT6: build TVE v6 (CPU only: nvcc 12.8 + g++-13, the build4.sh/build5.sh flags), as lmserver, nice 19.
#   /home/lmserver/rt6/tve_conv_v6.cubin         sm_75 (CMP 50HX): tve6h_conv3x3[_e] (halo tile), tve6u_up2x (fold)
#   /home/lmserver/rt6/tve_conv_v6_sm86.cubin    sm_86, same source: local RTX 3070 correctness checks only
#   /data/ep01/ops4k/RT6/sass/                   SASS dumps + resource usage
# Prints registers / spills / smem per kernel. Touches nothing outside /home/lmserver/rt6 and /data/ep01/ops4k/RT6.
set -u
S=/home/lmserver/rt6
G=/data/ep01/ops4k/RT6
NVCC=/usr/local/cuda-12.8/bin/nvcc
OBJ=/usr/local/cuda-12.8/bin/cuobjdump
mkdir -p $G/sass
fail=0
build() {  # build OUT ARCH
  local out=$1 arch=$2
  (cd $S && nice -n 19 $NVCC -ccbin /usr/bin/g++-13 -O3 -arch=$arch -cubin -Xptxas -v -lineinfo -o "$out" tve_conv_v6.cu) \
    > "$out.log" 2>&1
  local rc=$?
  echo "BUILD $(basename "$out") arch=$arch rc=$rc"
  grep -E "Compiling|registers|spill|error|warning|smem" "$out.log" | sed 's/ptxas info    : //'
  [ $rc -eq 0 ] || fail=1
  [ $rc -eq 0 ] && $OBJ -sass "$out" > "$G/sass/$(basename "$out" .cubin).sass" 2>&1
  [ $rc -eq 0 ] && $OBJ -res-usage "$out" > "$G/sass/$(basename "$out" .cubin).res" 2>&1
}
build $S/tve_conv_v6.cubin sm_75
build $S/tve_conv_v6_sm86.cubin sm_86
echo "== kernels"
$OBJ -symbols $S/tve_conv_v6.cubin 2>/dev/null | grep -oE 'tve6[a-z]_[a-z0-9_]+' | sort -u | tr '\n' ' '; echo
echo "== SASS op counts per kernel (sm_75): HMMA LDSM LDG STS BAR"
python3 - "$G/sass/tve_conv_v6.sass" <<'PY'
import re, sys
cur, cnt = None, {}
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"Function : (\S+)", line)
    if m:
        cur = m.group(1); cnt[cur] = {k: 0 for k in ("HMMA", "LDSM", "LDG", "STS", "BAR", "LDL", "STL")}
        continue
    if cur:
        for k in cnt[cur]:
            if re.search(r"\b" + k + r"\b", line):
                cnt[cur][k] += 1
for k, v in cnt.items():
    print(k, v)
PY
md5sum $S/tve_conv_v6.cu $S/*.cubin
[ $fail -eq 0 ] && echo "BUILD6_OK" || echo "BUILD6_FAIL"
