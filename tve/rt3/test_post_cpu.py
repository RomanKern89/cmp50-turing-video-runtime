"""CPU self-test of rt3_gate_post.sh (plumbing; the real positive case needs a GPU render).

usage: test_post_cpu.py   (as root via rt3_cpu_run.sh; uses /data/ep01/ops4k/RT3/gate_selftest_* and raw/rt3g_selftest_*)
1. gate window/chunk == prod 040 win.json, raw = 3 synthetic frames 64x36 -> RT3_POST FAIL (not the prod content), rc 1,
   raws removed
2. gate window != prod window -> RT3_POST SKIP, rc 0, master_rt3.json verdict SKIP with the reason
3. --keep -> raws stay
4. a dir outside the RT3 root is refused (rc 2)
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

RT3 = "/data/ep01/ops4k/RT3"
POST = os.path.join(RT3, "rt3_gate_post.sh")
FAILS = []


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m, flush=True)
    if not c:
        FAILS.append(m)


win = json.load(open("/data/ep01/sr4k/040/win.json"))


def setup(tag, window):
    g = os.path.join(RT3, "gate_selftest_%s_%d" % (tag, int(time.time())))
    os.makedirs(g)
    rb = os.path.join(RT3, "raw", "rt3g_selftest_%s_040" % tag)
    a = (np.arange(3 * 36 * 64 * 3, dtype=np.uint32) * 977 % 65536).astype("<u2")
    a.tofile(rb + "_rt3.rgb48")
    json.dump({"raw": rb + "_rt3.rgb48", "frames": 3, "height": 36, "width": 64, "channels": 3, "dtype": "uint16le",
               "frame_bytes": 36 * 64 * 6, "bytes": 3 * 36 * 64 * 6, "fps": 60.0, "metadata": None}, open(rb + "_rt3.json", "w"))
    json.dump({"shot": "040", "window": window, "raw_base": rb,
               "chunk": {"chunk": win.get("chunk"), "frames_per_chunk": win["chunks"]["frames_per_chunk"],
                         "overlap": win["chunks"]["overlap"]}}, open(os.path.join(g, "run_rt3.json"), "w"))
    return g, rb


def post(g, *extra):
    r = subprocess.run(["bash", POST, g] + list(extra), capture_output=True, text=True, timeout=900)
    last = (r.stdout.strip().splitlines() or [""])[-1]
    print("    " + last[:300])
    return r.returncode, last


DEF_REF = "/data/ep01/sr4k/040/sr.mov"
RT6_REF = "/data/ep01/sr4k_rt6ab/g0/040/sr.mov"
g, rb = setup("fail", list(win["src"]))
rc, last = post(g)
m = json.load(open(os.path.join(g, "master_rt3.json")))
ok(rc == 1 and last.startswith("RT3_POST FAIL") and m.get("verdict") == "FAIL" and m.get("packets_ref") == 202,
   "synthetic raw vs prod 040 master -> FAIL (rc %d, packets %s/%s)" % (rc, m.get("packets_enc"), m.get("packets_ref")))
ok(("ref=%s " % DEF_REF) in last and m.get("ref") == DEF_REF, "default reference used and printed: %s" % m.get("ref"))
ok(not os.path.exists(rb + "_rt3.rgb48") and not os.path.exists(rb + "_rt3.json"), "raws removed after the post step")
shutil.rmtree(g)
if os.path.exists(RT6_REF):
    for how, extra, env in (("--ref", ("--ref", RT6_REF), None), ("RT3_POST_REF", (), RT6_REF)):
        g, rb = setup("ref", list(win["src"]))
        if env:
            os.environ["RT3_POST_REF"] = env
        rc, last = post(g, *extra)
        os.environ.pop("RT3_POST_REF", None)
        m = json.load(open(os.path.join(g, "master_rt3.json")))
        ok(m.get("ref") == RT6_REF and ("ref=%s " % RT6_REF) in last and m.get("md5_ref") is not None,
           "%s: RT6 reference used and printed (packets_ref %s, md5_ref %s)" % (how, m.get("packets_ref"), m.get("md5_ref")))
        shutil.rmtree(g)
        for f in (rb + "_rt3.rgb48", rb + "_rt3.json"):
            if os.path.exists(f):
                os.remove(f)
else:
    ok(False, "RT6 reference %s missing" % RT6_REF)
g, rb = setup("noref", list(win["src"]))
rc, last = post(g, "--ref", "/data/ep01/sr4k_rt6ab/g0/999/sr.mov")
ok(rc == 2, "a missing reference is refused before any encode (rc %d)" % rc)
shutil.rmtree(g)
for f in (rb + "_rt3.rgb48", rb + "_rt3.json"):
    if os.path.exists(f):
        os.remove(f)
g, rb = setup("skip", [win["src"][0], win["src"][1] - 1])
rc, last = post(g, "--keep")
m = json.load(open(os.path.join(g, "master_rt3.json")))
ok(rc == 0 and last.startswith("RT3_POST SKIP") and m.get("verdict") == "SKIP" and "window" in m.get("why", ""),
   "window differs from the prod master -> SKIP, not PASS (%s)" % m.get("why"))
ok(os.path.exists(rb + "_rt3.rgb48"), "--keep leaves the raw")
for f in (rb + "_rt3.rgb48", rb + "_rt3.json"):
    os.remove(f)
shutil.rmtree(g)
os.makedirs("/tmp/rt3_not_gate", exist_ok=True)
rc, last = post("/tmp/rt3_not_gate")
ok(rc == 2, "a directory outside %s/gate_* is refused (rc %d)" % (RT3, rc))
shutil.rmtree("/tmp/rt3_not_gate")
print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
