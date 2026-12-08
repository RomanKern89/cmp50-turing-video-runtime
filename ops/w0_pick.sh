#!/bin/bash
# W0 read-only: per card, current shot (last CHUNKS line of prod4k_gN.log), its start (last 'gN ... ok' in prod4k.log,
# else pass start), window frames, and the expected end by the run model (13 s + 4.4 s per window frame).
now=$(date -u +%s)
today=$(date -u +%F)
echo "now $(date -u +%T)"
for n in 0 1; do
  cur=$(grep -E '^CHUNKS ' /data/ep01/prod4k_g$n.log | tail -n 1)
  shot=$(echo "$cur" | awk '{print $2}')
  frames=$(echo "$cur" | awk '{print $4}')
  done_line=$(grep -E " g$n [0-9]{3} (ok|FAILED)" /data/ep01/prod4k.log | tail -n 1)
  st=$(echo "$done_line" | awk '{print $1}')
  [ -n "$st" ] || st=$(grep 'pass C start' /data/ep01/prod4k.log | tail -n 1 | awk '{print $1}')
  s_ep=$(date -u -d "$today $st" +%s)
  exp_end=$((s_ep + 13 + frames * 44 / 10))
  echo "g$n: current shot $shot, window $frames frames, started $st, expected end $(date -u -d "@$exp_end" +%T) (in $((exp_end - now)) s); last done: $done_line"
  grep -E "^SR4K $shot |ComfyUI error|Traceback" /data/ep01/prod4k_g$n.log | tail -n 2
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
free -g | head -n 2
systemctl is-active ep01-prod4k
ls -la /data/ep01 | grep -E 'prod4k\.(pause|idle)|gpuwin\.lock' || echo "no live pause/idle/lock"
