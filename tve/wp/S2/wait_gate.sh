L=/data/ep01/gpuwin/S2_20261208T193816Z.log
for i in $(seq 1 100); do
  grep -q 'S2_GATE_FINAL' $L 2>/dev/null && break
  sleep 5
done
sleep 3
date -u +%T
sed -n '/devcomfy stop/,$p' $L | cut -c1-260
