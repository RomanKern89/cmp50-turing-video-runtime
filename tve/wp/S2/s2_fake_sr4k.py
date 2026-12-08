# -*- coding: utf-8 -*-
"""s2_fake_sr4k.py GPU MODEL TILE SHOT - stand-in for sr4k.py in s2_gate.sh S2_GATE_DRY=1 (no ComfyUI, no GPU).
Writes SR4K_ROOT/SHOT/{win.json, sr.mov -> symlink to the PROD master (read-only)}; for SR4K_MASTER=async starts a
harmless transient unit (sleep 15) named sr4kfin-dry<SHOT>-g<GPU>-<ms> and prints the same "finalizer" line as sr4k.py."""
import json
import os
import subprocess
import sys
import time

gpu, shot = int(sys.argv[1]), sys.argv[4]
root, master = os.environ["SR4K_ROOT"], os.environ.get("SR4K_MASTER", "sync")
prod = "/data/ep01/sr4k/%s" % shot
d = os.path.join(root, shot)
os.makedirs(d, exist_ok=True)
t0 = time.time()
w = json.load(open(prod + "/win.json"))
w.update({"master": master, "tail": os.environ.get("SR4K_TAIL", "4"), "graph_seconds": 0.1, "dry": True})
if os.path.lexists(d + "/sr.mov"):
    os.remove(d + "/sr.mov")
os.symlink(prod + "/sr.mov", d + "/sr.mov")
if master == "async":
    unit = "sr4kfin-dry%s-g%d-%d" % (shot, gpu, int(t0 * 1000))
    r = subprocess.run(["systemd-run", "--unit", unit, "--collect", "--quiet", "/bin/sleep", "15"],
                       capture_output=True, text=True, timeout=30)
    print("SR4K_FINALIZE %s finalizer %s rc %d %s" % (shot, unit, r.returncode, r.stderr.strip()[:200]), flush=True)
json.dump(w, open(d + "/win.json", "w"))
print("SR4K %s %s tile=%s src[%d,%d) %d frames in %.1fs (DRY, master %s)" % (
    shot, sys.argv[2], sys.argv[3], w["src"][0], w["src"][1], w["src"][1] - w["src"][0], time.time() - t0, master),
    flush=True)
