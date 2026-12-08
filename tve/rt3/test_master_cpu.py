"""CPU self-test of rt3_master_cmp.py (encode a raw master like SaveVideo, compare packets with a reference).

usage: test_master_cpu.py CODE_DIR WORK_DIR [COMFY_ROOT] [PROD_MOV]
1. (u + 0.5) / 65535 -> SaveVideo quantization gives back every u16 (65536 values)
2. synthetic raw (6 frames 256x144, smooth gradients + noise) -> encode-only -> ref.mov; the same raw compared with
   ref.mov -> PASS (the encode is deterministic, all packets equal)
3. negative controls: one sample +64 (4 12-bit steps) in frame 2 -> FAIL, first differing packet 2; frames 1 and 3
   swapped -> FAIL; a reference with one frame less -> FAIL
4. information: one sample +1 (below one 12-bit step) -> reported, may or may not reach the packets
5. geometry vs the prod master (PROD_MOV, default /data/ep01/sr4k/040/sr.mov): a 3-frame 2560x1440 raw encoded here has
   the same codec / profile / pix_fmt / time base / rate as the prod file
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CODE, WORK = sys.argv[1], sys.argv[2]
ROOT = sys.argv[3] if len(sys.argv) > 3 else "/opt/ai/ComfyUI"
PROD = sys.argv[4] if len(sys.argv) > 4 else "/data/ep01/sr4k/040/sr.mov"
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, CODE)
import rt3_master_cmp as M  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def make_raw(name, n, h, w, mutate=None, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    fr = []
    for i in range(n):
        base = np.stack([(xx / w + 0.1 * i) % 1.0, yy / h, ((xx + yy) / (w + h) + 0.05 * i) % 1.0], -1)
        u = np.clip(base * 60000 + rng.normal(0, 300, base.shape), 0, 65535).astype(np.uint16)
        fr.append(u)
    a = np.stack(fr)
    if mutate:
        mutate(a)
    raw = os.path.join(WORK, name + ".rgb48")
    a.astype("<u2").tofile(raw)
    side = {"raw": raw, "frames": n, "height": h, "width": w, "channels": 3, "dtype": "uint16le", "frame_bytes": h * w * 6,
            "bytes": n * h * w * 6, "fps": 60.0, "metadata": None}
    sj = os.path.join(WORK, name + ".json")
    json.dump(side, open(sj, "w"))
    return sj


def cmp(raw_json, ref, tag, extra=()):
    out = os.path.join(WORK, "cmp_%s.json" % tag)
    r = subprocess.run([sys.executable, "-B", os.path.join(CODE, "rt3_master_cmp.py"), "--raw", raw_json, "--ref", ref,
                        "--out", out, "--root", ROOT] + list(extra), capture_output=True, text=True, timeout=600)
    res = json.load(open(out)) if os.path.exists(out) else {}
    print("    " + (r.stdout.strip().splitlines() or ["(no output) " + r.stderr[-400:]])[-1][:300])
    return r.returncode, res


ok(M.roundtrip_ok(), "u16 -> (u + 0.5)/65535 -> SaveVideo quantization -> u16 for all 65536 values")
good = make_raw("good", 6, 144, 256)
rc, res = cmp(good, "/nonexistent", "enc", ["--encode-only", "--keep"])
ref = res.get("encoded")
ok(rc == 0 and ref and os.path.exists(ref), "encode-only wrote the reference %s (%s bytes, %s s)" % (
    ref, res.get("encoded_bytes"), res.get("encode_s")))
os.replace(ref, os.path.join(WORK, "ref.mov"))
ref = os.path.join(WORK, "ref.mov")
rc, res = cmp(good, ref, "same")
ok(rc == 0 and res.get("verdict") == "PASS" and res.get("packets_equal") == 6,
   "same raw re-encoded == reference, 6/6 packets (deterministic encode) %s" % res.get("geo_enc"))


def plus(v, frame=2):
    def m(a):
        a[frame, 70, 130, 1] = min(65535, int(a[frame, 70, 130, 1]) + v)
    return m


rc, res = cmp(make_raw("p64", 6, 144, 256, plus(64)), ref, "p64")
ok(rc == 1 and res.get("verdict") == "FAIL" and res.get("first_differing") == [2],
   "negative control: one sample +64 in frame 2 -> FAIL at packet 2 (%s, %s)" % (res.get("first_differing"), res.get("diff_first")))


def swap(a):
    a[[1, 3]] = a[[3, 1]]


rc, res = cmp(make_raw("swap", 6, 144, 256, swap), ref, "swap")
ok(rc == 1 and res.get("first_differing") == [1, 3], "negative control: frames 1 and 3 swapped -> FAIL at %s"
   % res.get("first_differing"))
rc, res = cmp(make_raw("short", 5, 144, 256), ref, "short")
ok(rc == 1 and res.get("verdict") == "FAIL", "negative control: 5 frames vs 6-frame reference -> FAIL (packets %s/%s)"
   % (res.get("packets_enc"), res.get("packets_ref")))
rc, res = cmp(make_raw("p1", 6, 144, 256, plus(1)), ref, "p1")
print("INFO one sample +1 (below a 12-bit step): verdict %s, first differing %s" % (res.get("verdict"), res.get("first_differing")))
if os.path.exists(PROD):
    big = make_raw("big", 3, 1440, 2560)
    rc, res = cmp(big, PROD, "geo")
    gp, ge = res.get("geo_ref"), res.get("geo_enc")
    ok(gp is not None and gp == ge, "geometry of a 2560x1440 encode == prod master %s: %s vs %s" % (PROD, ge, gp))
else:
    ok(False, "prod master %s not found" % PROD)
for f in os.listdir(WORK):
    if f.endswith((".rgb48", ".mov")):
        os.remove(os.path.join(WORK, f))
print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
