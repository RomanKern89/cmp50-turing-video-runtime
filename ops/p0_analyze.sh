#!/bin/bash
# P0 (as lmserver, read-only): for every raw dir (raw_ = listener v1, raw2_ = v2 with throttle fields) export the
# comfyui journals, run the analysis + its negative controls (wrong id->type mapping); check the free-port control.
# v2 (2026-12-08 ~18:30Z): the journal export starts at min(first ws event - 900 s, 'pass C start' - 60 s), so the
# first shots after the worker restart (7B disk load) are in the journal section.
P=/data/ep01/ops4k/P0
python3 --version
PC=$(grep 'pass C start' /data/ep01/prod4k.log | tail -n 1 | cut -c1-8)
PCT=$(date -u -d "2026-12-08 $PC" +%s 2>/dev/null)
echo "pass C start $PC = @$PCT"
for R in $(ls -d $P/raw_* $P/raw2_* 2>/dev/null | grep -v '\.log$' | sort); do
  W=$P/an_$(basename $R)
  mkdir -p $W
  T0=$(head -n 1 $R/ws_events.jsonl | python3 -c "import sys,json; print(int(json.loads(sys.stdin.readline())['t']) - 900)")
  if [ -n "$PCT" ] && [ "$((PCT - 60))" -lt "$T0" ]; then T0=$((PCT - 60)); fi
  for g in 0 1; do
    journalctl -a -u comfyui@$g -o json --since "@$T0" --no-pager > $W/journal_g$g.json
  done
  echo "== $R: journal g0 $(wc -l < $W/journal_g0.json), g1 $(wc -l < $W/journal_g1.json) entries since @$T0"
  nice -n 19 python3 $P/p0_analyze.py $R --work $W --tag main > $W/out_main.txt 2>&1; echo "main rc=$?"
  nice -n 19 python3 $P/p0_analyze.py $R --work $W --tag neg_swap --swap VAEEncodeTiled,VAEDecodeTiled > $W/out_neg_swap.txt 2>&1
  echo "neg_swap rc=$?"
  nice -n 19 python3 $P/p0_analyze.py $R --work $W --tag neg_drop --drop VAEDecodeTiled > $W/out_neg_drop.txt 2>&1
  echo "neg_drop rc=$?"
  for t in main neg_swap neg_drop; do echo "[$t] $(grep '^GATES' $W/out_$t.txt) $(grep -c Traceback $W/out_$t.txt) tracebacks"; done
  grep -E "^- G1|^- G2|^- complete shots" $W/out_neg_swap.txt $W/out_neg_drop.txt | cut -c1-260
done
echo "--- free-port listener control"
N=$(ls -d $P/neg_* | grep -v '\.log$' | sort | tail -n 1)
echo "NEG dir $N"; tail -n 2 $N.log
python3 - "$N" <<'EOF'
import json, sys, collections
c = collections.Counter(json.loads(l)["type"] for l in open(sys.argv[1] + "/ws_events.jsonl"))
print(dict(c))
EOF
