cd /data/ep01/sr4k
for k in *; do [ -f $k/win.json ] && python3 -c "import json,sys;w=json.load(open(sys.argv[1]));s=w['src'];print(s[1]-s[0], sys.argv[2], w.get('seconds'), w.get('graph_seconds'), w.get('chunks',{}).get('latent_sizes'))" $k/win.json $k; done | sort -n | head -8
ls /data/ep01/sr4k/008
grep -h ' 008 \| 003 \| 042 ' /data/ep01/prod4k*.log 2>/dev/null | tail -5
