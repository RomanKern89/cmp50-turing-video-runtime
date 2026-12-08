#!/bin/bash
# W0 read-only post-window check: prod4k.log around the window, next g1 shot, window logs, budget, Xid, comfyui@1 journal.
TS=20261208T175535Z
echo "=== now $(date -u +%FT%TZ)"
echo "=== prod4k.log lines 17:40-18:20"
awk '$1>="17:40:00" && $1<="18:20:00"' /data/ep01/prod4k.log
echo "=== prod4k.log all g1 lines (last 15)"
grep -E '^[0-9:]+ g1 ' /data/ep01/prod4k.log | tail -n 15
echo "=== window log"
cat /data/ep01/gpuwin/W0_$TS.log
echo "=== ctl out"
cat /data/ep01/gpuwin/ctl_W0_$TS.out
echo "=== budget.tsv"
cat /data/ep01/gpuwin/budget.tsv
echo "=== devcomfy log (head/tail)"
L=$(ls /data/ep01/gpuwin/devcomfy_g1_*.log 2>/dev/null | head -n 1)
echo "file: $L"
head -n 5 "$L"; echo ...; tail -n 25 "$L"
echo "=== flags now"
ls -la /data/ep01/ | grep -E 'pause|idle|lock' || echo "(no pause/idle/lock flags)"
echo "=== journalctl -k since 17:50 Xid/NVRM"
journalctl -k --since "2026-12-08 17:50:00" --no-pager 2>/dev/null | grep -ciE 'xid' ; journalctl -k --since "2026-12-08 17:50:00" --no-pager 2>/dev/null | grep -iE 'xid|nvrm' | tail -n 5
echo "=== comfyui@1 journal 17:55-18:05"
journalctl -u comfyui@1 --since "2026-12-08 17:55:00" --until "2026-12-08 18:06:00" --no-pager -o short-iso 2>/dev/null | tail -n 60
echo "=== prod4k_g1.log tail"
tail -n 30 /data/ep01/prod4k_g1.log
echo "=== win.json of 013 014 015 016"
for s in 013 014 015 016; do f=$(ls /data/ep01/sr4k/$s/win.json 2>/dev/null); [ -n "$f" ] && { echo "$s: $(cat $f)"; }; done
echo "=== md5 of window scripts"
md5sum /home/lmserver/mf1207/ops4k/*.sh /home/lmserver/mf1207/ops4k/*.py 2>/dev/null
echo END-W0-AFTER
