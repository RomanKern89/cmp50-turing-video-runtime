# -*- coding: utf-8 -*-
"""s2_pick.py SR4K CHUNK [MIN_L MAX_L] - pick the shortest finished PROD shot that the candidate sr4k.py would render
with exactly the same window (sync prod master = stock SaveVideo), for the short S2 gate. Read-only. Prints
"SHOT L src" or exits 1. Conditions: sr.mov + win.json, no S2 files, model 7b, chunk == CHUNK, tail absent or "4",
master_mtime == mtime of /data/ep01/wan/NNN/master.mov, candidate window(a, b, nb, "4") == win src, MIN_L <= L <= MAX_L."""
import importlib.util
import json
import os
import sys

sr4k, chunk = sys.argv[1], sys.argv[2]
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (40, 60)
spec = importlib.util.spec_from_file_location("sr4k_c", sr4k)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
plan = json.load(open("/data/ep01/edit_plan.json", encoding="utf-8"))
root = "/data/ep01/sr4k"
best = None
for key in sorted(os.listdir(root)):
    d = os.path.join(root, key)
    wj, mov, wan = d + "/win.json", d + "/sr.mov", "/data/ep01/wan/%s/master.mov" % key
    if key not in plan or not (os.path.exists(wj) and os.path.exists(mov) and os.path.exists(wan)):
        continue
    if any(os.path.exists(os.path.join(d, x)) for x in ("finalize.json", "finalize.lock", "ENCODE_FAILED")):
        continue
    try:
        w = json.load(open(wj))
    except ValueError:
        continue
    if w.get("model") != "7b" or w.get("chunk", "auto") != chunk or w.get("tail", "4") != "4":
        continue
    if w.get("master_mtime") != os.path.getmtime(wan):
        continue
    s0, s1 = w["src"]
    L = s1 - s0
    if not lo <= L <= hi or (best and L >= best[1]):
        continue
    nb = m.probe(wan)[0]
    a, b = plan[key]
    if tuple(m.window(a, b, nb, "4")) != (s0, s1):
        continue
    best = (key, L, [s0, s1])
if not best:
    print("NO_SHOT")
    sys.exit(1)
print(best[0], best[1], "%d,%d" % tuple(best[2]))
