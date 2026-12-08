#!/bin/bash
# W0: move uploaded *.new into place (atomic mv; previous version kept as *.bak-<UTC>), chmod 755, md5, bash -n.
cd /home/lmserver/mf1207/ops4k || exit 1
T=$(date -u +%Y%m%dT%H%M%SZ)
for f in gpuwin.sh devcomfy.sh w0_smoke.sh w0_controls.sh w0_mockworker.py; do
  [ -f "$f.new" ] || continue
  [ -f "$f" ] && cp -p "$f" "$f.bak-$T"
  chmod 755 "$f.new"
  mv -f "$f.new" "$f"
done
md5sum gpuwin.sh devcomfy.sh w0_smoke.sh w0_controls.sh w0_mockworker.py
for f in gpuwin.sh devcomfy.sh w0_smoke.sh w0_controls.sh; do bash -n "$f" && echo "$f: bash -n ok"; done
python3 -m py_compile w0_mockworker.py && echo "w0_mockworker.py: py_compile ok"
rm -rf __pycache__
ls -la
echo "bash $(bash --version | head -n 1)"
