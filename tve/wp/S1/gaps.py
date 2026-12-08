# -*- coding: utf-8 -*-
"""Per finished 4K shot: gap between the end of the ComfyUI master write (sr.mov mtime, kept by the rename in sr4k.py)
and the end of sr4k.py (win.json mtime). With the 3 s poll the gap is ~0-3 s, with 0.5 s ~0-0.5 s (S1.1 consequence).
usage: python3 gaps.py [ROOT] [SINCE_EPOCH]"""
import glob
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root = sys.argv[1] if len(sys.argv) > 1 else "/data/ep01/sr4k"
since = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
rows = []
for d in sorted(glob.glob(os.path.join(root, "[0-9][0-9][0-9]"))):
    m, w = os.path.join(d, "sr.mov"), os.path.join(d, "win.json")
    if not (os.path.exists(m) and os.path.exists(w)):
        continue
    tm, tw = os.path.getmtime(m), os.path.getmtime(w)
    if tw < since:
        continue
    win = json.load(open(w))
    rows.append((tw, os.path.basename(d), tw - tm, win.get("seconds"), win["src"][1] - win["src"][0]))
for tw, key, gap, sec, n in sorted(rows):
    print("%s %s gap %.3f s  shot %s s  %d frames" % (time.strftime("%H:%M:%S", time.gmtime(tw)), key, gap, sec, n))
if rows:
    g = [r[2] for r in rows]
    print("N=%d gap mean %.3f max %.3f min %.3f" % (len(g), sum(g) / len(g), max(g), min(g)))
