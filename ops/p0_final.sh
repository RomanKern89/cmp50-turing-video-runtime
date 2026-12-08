#!/bin/bash
# P0 final (as lmserver, read-only): collectors must be finished; then analysis of both raw dirs, cross-check,
# and the window/budget facts for the report.
P=/data/ep01/ops4k/P0
echo "now $(date -u +%FT%TZ)"
for u in p0-prof p0-prof2 p0-dmon p0-dmon2; do echo "$u: $(systemctl is-active $u 2>/dev/null)"; done
tail -n 3 $P/raw_174053.log; tail -n 3 $P/raw2_175208.log
echo "history files: v1 $(ls $P/raw_174053/history | wc -l), v2 $(ls $P/raw2_175208/history | wc -l)"
echo "dmon2 lines: $(wc -l < $P/dmon2_175208.txt), last: $(tail -n 1 $P/dmon2_175208.txt)"
bash /data/ep01/ops4k/P0/p0_analyze.sh
echo "=== XCHECK"
nice -n 19 python3 $P/p0_xcheck.py $P/an_raw_174053/p0_result_main.json $P/an_raw2_175208/p0_result_main.json \
  > $P/xcheck_final.txt 2>&1; echo "xcheck rc=$?"
head -n 5 $P/xcheck_final.txt
echo "=== budget.tsv and windows"
cat /data/ep01/gpuwin/budget.tsv
grep -h "GPUWIN CLOSE" /data/ep01/gpuwin/*.log 2>/dev/null | grep -v mock | tail -n 5
grep -E "paused|resumed" /data/ep01/prod4k.log
md5sum $P/p0_analyze.py $P/p0_xcheck.py $P/passive_prof.py $P/passive_prof_v1.py
echo P0-FINAL-END
