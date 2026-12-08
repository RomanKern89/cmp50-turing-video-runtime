#!/bin/bash
# P0: peek at a raw dir (read-only). Usage via env-less: edits D below or picks the newest fact_/raw_ dir.
D=$(ls -dt /data/ep01/ops4k/P0/fact_* /data/ep01/ops4k/P0/raw_* /data/ep01/ops4k/P0/neg_* 2>/dev/null | grep -v '\.log$' | head -n 1)
echo "DIR=$D"
systemctl is-active p0-fact p0-prof p0-neg 2>/dev/null
cat $D.log 2>/dev/null | tail -n 8
ls -la $D $D/history 2>/dev/null
echo "--- event types (port type count)"
python3 - "$D" <<'EOF'
import json, sys, collections
d = sys.argv[1]
c = collections.Counter()
pids = collections.defaultdict(set)
first = last = None
for line in open(d + "/ws_events.jsonl"):
    e = json.loads(line)
    c[(e.get("port"), e["type"])] += 1
    dd = e.get("data")
    if isinstance(dd, dict) and dd.get("prompt_id"):
        pids[e.get("port")].add(dd["prompt_id"])
    first = first or e["t"]; last = e["t"]
for k, v in sorted(c.items(), key=str):
    print(k, v)
print("prompts", {k: sorted(v) for k, v in pids.items()})
print("span s", round(last - first, 1) if first else None)
EOF
echo "--- last progress_state per port"
for p in 8188 8189; do grep "\"port\":$p,\"type\":\"progress_state\"" $D/ws_events.jsonl | tail -n 1 | cut -c1-700; done
echo "--- gpu/cpu/proc lines"
wc -l $D/gpu.jsonl $D/cpu.jsonl $D/proc_events.jsonl 2>/dev/null
tail -n 2 $D/gpu.jsonl; tail -n 2 $D/cpu.jsonl; head -n 6 $D/proc_events.jsonl | cut -c1-300
grep -c '"ok":false' $D/gpu.jsonl
