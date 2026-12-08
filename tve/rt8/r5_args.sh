#!/bin/bash
# RT8 read-only: prod ComfyUI command line / env and the SeedVR2 attention backend selection.
for u in $(systemctl list-units --all --plain --no-legend 'comfyui@*' 2>/dev/null | awk '{print $1}'); do
  echo "== unit $u"
  systemctl show "$u" -p ExecStart -p Environment -p ActiveState --no-pager 2>/dev/null | sed 's/password=[^ ]*/password=***/Ig'
done
echo "== running main.py processes"
ps -eo pid,args | grep "[m]ain.py" | cut -c1-400
echo "== seedvr attention backend selection"
grep -n "sage\|flash\|optimized_attention\|attention_pytorch\|scaled_dot_product\|def attention\|backend" /opt/ai/ComfyUI/comfy/ldm/seedvr/attention.py | head -40
echo "== cli args related to attention / fast"
grep -n "use-sage\|use-flash\|pytorch-cross\|split-cross\|quad-cross\|\"--fast\"\|PerformanceFeature\|fp16_accumulation\|dynamic" /opt/ai/ComfyUI/comfy/cli_args.py | head -30
