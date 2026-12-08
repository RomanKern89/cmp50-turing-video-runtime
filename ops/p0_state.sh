#!/bin/bash
# P0 read-only: state of the collectors and the raw dirs.
echo "now $(date -u +%FT%TZ)"
for u in p0-prof p0-prof2 p0-dmon p0-dmon2; do
  echo "$u: $(systemctl is-active $u 2>/dev/null) $(systemctl show -p ActiveEnterTimestamp -p RuntimeMaxUSec --value $u 2>/dev/null | tr '\n' ' ')"
done
cd /data/ep01/ops4k/P0 || exit 1
ls -la
for d in raw_174053 raw2_175208; do
  echo "== $d"; ls -la $d | head -n 30
  ls $d/history 2>/dev/null | wc -l
  tail -n 3 $d.log 2>/dev/null
done
echo "== gpu.jsonl first line raw2"
head -c 1500 raw2_175208/gpu.jsonl 2>/dev/null; echo
echo "== events first lines raw2"
ls raw2_175208/
f=$(ls raw2_175208/*.jsonl 2>/dev/null | head -n 1); echo "$f"; head -n 3 "$f" | cut -c1-600
echo "== dmon files"
ls -la dmon_* 2>/dev/null; for f in dmon_*; do echo "$f"; head -n 4 "$f"; tail -n 2 "$f"; done
