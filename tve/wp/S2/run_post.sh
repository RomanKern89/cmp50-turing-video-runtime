cd /data/ep01/ops4k/S2 && mv -f s2_postcheck.py.new s2_postcheck.py && md5sum s2_postcheck.py
echo "=== TEST: gate dir as root (async path)"
S2POST_ROOT=/data/ep01/ops4k/S2/gate_20261208T193933Z/C nice -n 19 python3 -B s2_postcheck.py --since 2026-12-08T19:00:00Z 2>&1 | cut -c1-260
echo "=== REAL (now)"
nice -n 19 python3 -B s2_postcheck.py 2>&1 | cut -c1-260
