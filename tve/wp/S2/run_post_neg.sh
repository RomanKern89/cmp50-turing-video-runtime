T=/data/ep01/ops4k/S2/postneg; rm -rf $T; mkdir -p $T/005
cp /data/ep01/ops4k/S2/gate_20261208T193933Z/C/005/win.json $T/005/
echo "test" > $T/005/ENCODE_FAILED
cd /data/ep01/ops4k/S2 && S2POST_ROOT=$T nice -n 19 python3 -B s2_postcheck.py --since 2026-12-08T19:00:00Z 2>&1 | grep -E '^shot|VERIFY|SHOT|S2_POST' | cut -c1-260
rm -rf $T
