# -*- coding: utf-8 -*-
"""Read-only: for every shot of /data/ep01/edit_plan.json - master frame count (ffprobe count_packets, the same call
as sr4k.py) and mtime; plus every finished /data/ep01/sr4k/NNN/win.json. Output JSON to argv[1]."""
import glob
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
plan = json.load(open("/data/ep01/edit_plan.json", encoding="utf-8"))
out = {"masters": {}, "wins": {}}
for key in sorted(plan):
    m = "/data/ep01/wan/%s/master.mov" % key
    if not os.path.exists(m):
        out["masters"][key] = None
        continue
    nb = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets",
                                      "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", m]).strip())
    out["masters"][key] = {"nb": nb, "mtime": os.path.getmtime(m)}
for d in sorted(glob.glob("/data/ep01/sr4k/[0-9][0-9][0-9]")):
    w = os.path.join(d, "win.json")
    if os.path.exists(w) and os.path.exists(os.path.join(d, "sr.mov")):
        out["wins"][os.path.basename(d)] = json.load(open(w))
json.dump(out, open(sys.argv[1], "w"), indent=0)
print("masters %d (missing %d), finished wins %d" % (len(out["masters"]),
                                                     sum(1 for v in out["masters"].values() if v is None),
                                                     len(out["wins"])))
