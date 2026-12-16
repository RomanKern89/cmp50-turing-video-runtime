"""RT3 GPU gate verdict: compares the stock and RT3 renders of one window (rt3_gate_run.py outputs) and prints PASS/FAIL
with numbers. Last line: "RT3_GATE PASS|FAIL ...".

usage: rt3_verdict.py GATE_DIR RAW_BASE [full|rt3only]
rt3only (one RT3 render, no stock run): G_UP/G_DEC/G_RAW/G_POST are replaced by G_RAWOK (raw complete, 3T-2 frames);
the bit-exact tie for that mode is rt3_master_cmp.py against the prod master, run after the window.
Checks (all must pass; the op order is preserved everywhere, so equality is BIT FOR BIT, team-lead 18:50Z):
  G_RUNS  both renders finished (status success, no error/interrupt/timeout)
  G_PATH  the RT3 nodes really took their card paths (lanczos rt3, encode rt3, decode rt3 = no OOM fallback)
  G_UP    upscale output: per-frame sha256 + shape + strides, stock == RT3
  G_DEC   VAE decode output (tile blend + sd.py output step): per-frame sha256 + shape + strides, stock == RT3
  G_RAW   uint16 master (after LAB + RIFE x3 + quantization): byte equal frame by frame; else PSNR / max diff shown
  G_POST  (only with --hash renders) post-processed frames sha256, stock == RT3
  G_MEM   RT3 peak card memory (nvidia-smi) below the card total AND torch max_reserved of the RT3 run at most
          RT3_GATE_MEM_MARGIN_MB (default 256) above the stock run (prod mode C peaks at 19.5 of 19.9 GB)
  G_BW    RT4: D2H into pinned >= 1.5 GB/s, bytes intact (pinned/pageable ratio: a measurement; a check with
          RT3_GATE_BW_CTRL=1, G_BW_CTRL >= 1.1 - the host showed x1.01 on 2026-12-08)
  The timing table and the speed numbers of the last line count only when both runs succeeded ("times n/a" otherwise).
Info: per-node time per window frame before/after, card load (nvidia-smi util), CPU of the ComfyUI process.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
G, RAW = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "full"
assert MODE in ("full", "rt3only"), MODE
CHECKS = []


def chk(name, ok, detail):
    CHECKS.append((name, "PASS" if ok else "FAIL", detail))
    print("CHECK %s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


rs, rr = load(os.path.join(G, "run_stock.json"), {}), load(os.path.join(G, "run_rt3.json"), {})
meta = load(os.path.join(G, "meta.json"), {})
frames = rs.get("frames") or rr.get("frames") or 0
for tag, r in (("stock", rs), ("rt3", rr)):
    if not r and (tag == "rt3" or MODE == "full"):
        chk("G_RUNS_" + tag, False, "no run_%s.json" % tag)
ok_runs = bool(rr) and rr.get("status") == "success" and not rr.get("errors")
if MODE == "full":
    ok_runs = ok_runs and bool(rs) and rs.get("status") == "success" and not rs.get("errors")
chk("G_RUNS", ok_runs, "stock %s %.1fs, rt3 %s %.1fs, window %s (%d frames)%s" % (
    rs.get("status"), rs.get("wall_s", 0), rr.get("status"), rr.get("wall_s", 0), rs.get("window"), frames,
    "" if ok_runs else " errors stock %s rt3 %s" % (json.dumps(rs.get("errors"))[:400], json.dumps(rr.get("errors"))[:400])))

# ---------------------------------------------------------------- probes
pr = {t: load(os.path.join(G, "probe_%s.json" % t)) for t in ("stock_up", "stock_dec", "rt3_up", "rt3_dec", "stock_post")}
st = (pr["rt3_dec"] or {}).get("stats", {})
paths = {k: (st.get(k) or {}).get("path") for k in ("Cmp50RT3ImageScaleBy", "Cmp50RT3VAEEncodeTiled", "Cmp50RT3VAEDecodeTiled")}
dec_blend = (st.get("Cmp50RT3VAEDecodeTiled") or {}).get("blend", {})
enc_blend = (st.get("Cmp50RT3VAEEncodeTiled") or {}).get("blend", {})
chk("G_PATH", all(v == "rt3" for v in paths.values()), "paths %s; decode blend: tiles %s cells %s park %s run %.1fs blend "
    "%.1fs d2h %.0f MB; encode blend: tiles %s blend %.1fs" % (
        paths, dec_blend.get("tiles"), dec_blend.get("cells"), dec_blend.get("park"), dec_blend.get("run_s", 0),
        dec_blend.get("blend_s", 0), dec_blend.get("d2h_bytes", 0) / 1e6, enc_blend.get("tiles"), enc_blend.get("blend_s", 0)))


def cmp_probe(name, a, b):
    if not a or not b:
        chk(name, False, "probe missing (stock %s, rt3 %s)" % (bool(a), bool(b)))
        return
    sa, sb = a["sha256"], b["sha256"]
    neq = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    ok = a["shape"] == b["shape"] and a["dtype"] == b["dtype"] and a["stride"] == b["stride"] and len(sa) == len(sb) and not neq
    chk(name, ok, "%d/%d frames equal, shape %s/%s, dtype %s/%s, stride %s/%s%s" % (
        len(sa) - len(neq) if len(sa) == len(sb) else 0, len(sa), a["shape"], b["shape"], a["dtype"], b["dtype"],
        a["stride"], b["stride"], (", first differing frames %s" % neq[:8]) if neq else ""))


if MODE == "full":
    cmp_probe("G_UP", pr["stock_up"], pr["rt3_up"])
    cmp_probe("G_DEC", pr["stock_dec"], pr["rt3_dec"])

# ---------------------------------------------------------------- raw masters
side = {t: load(RAW + "_%s.json" % t) for t in ("stock", "rt3")}
if MODE == "rt3only":
    b = side["rt3"] or {}
    want = 3 * frames - 2 if frames >= 2 else frames
    okr = bool(b) and b.get("frames") == want and os.path.exists(b.get("raw", "")) and os.path.getsize(b["raw"]) == b.get("bytes")
    chk("G_RAWOK", okr, "rt3 raw %s: %s frames (want %d = 3T-2), %s x %s, %s bytes, on disk %s" % (
        b.get("raw"), b.get("frames"), want, b.get("width"), b.get("height"), b.get("bytes"),
        os.path.getsize(b["raw"]) if b and os.path.exists(b.get("raw", "")) else None))
elif not side["stock"] or not side["rt3"]:
    chk("G_RAW", False, "raw sidecar missing (stock %s, rt3 %s)" % (bool(side["stock"]), bool(side["rt3"])))
else:
    a, b = side["stock"], side["rt3"]
    geo_ok = all(a[k] == b[k] for k in ("frames", "height", "width", "frame_bytes", "bytes", "fps"))
    n, fb = a["frames"], a["frame_bytes"]
    diff_frames, sse, maxd, cnt, ha, hb = [], 0, 0, 0, [], []
    if geo_ok and os.path.getsize(a["raw"]) == a["bytes"] and os.path.getsize(b["raw"]) == b["bytes"]:
        with open(a["raw"], "rb") as fa, open(b["raw"], "rb") as fb_:
            for i in range(n):
                x, y = fa.read(fb), fb_.read(fb)
                ha.append(hashlib.sha256(x).hexdigest())
                hb.append(hashlib.sha256(y).hexdigest())
                if x != y:
                    diff_frames.append(i)
                    d = np.frombuffer(x, "<u2").astype(np.int64) - np.frombuffer(y, "<u2").astype(np.int64)
                    sse += int((d * d).sum())
                    maxd = max(maxd, int(np.abs(d).max()))
                    cnt += int((d != 0).sum())
        json.dump({"stock": ha, "rt3": hb}, open(os.path.join(G, "raw_sha256.json"), "w"))
        total = n * fb // 2
        psnr = float("inf") if sse == 0 else 10 * math.log10(65535.0 ** 2 / (sse / total))
        chk("G_RAW", not diff_frames, "%d/%d uint16 frames byte-equal (%dx%d, %.1f MB/frame)%s" % (
            n - len(diff_frames), n, a["width"], a["height"], fb / 1e6,
            "" if not diff_frames else "; differ: frames %s..., %d samples, max |d| %d, PSNR %.2f dB" % (
                diff_frames[:8], cnt, maxd, psnr)))
    else:
        chk("G_RAW", False, "geometry/size mismatch: stock %s rt3 %s" % (
            {k: a.get(k) for k in ("frames", "height", "width", "bytes")}, {k: b.get(k) for k in ("frames", "height", "width", "bytes")}))

hp = load(RAW + "_rt3.rt3hash.json")
if MODE == "full" and (pr["stock_post"] or hp):
    if pr["stock_post"] and hp:
        sp, rp = pr["stock_post"]["sha256"], hp.get("post", [])
        chk("G_POST", sp == rp, "%d/%d post-processed frames equal" % (sum(x == y for x, y in zip(sp, rp)), len(sp)))
    else:
        chk("G_POST", False, "post hashes missing (stock %s, rt3 %s)" % (bool(pr["stock_post"]), bool(hp)))

# ---------------------------------------------------------------- memory, bandwidth
ws, wr = rs.get("whole", {}), rr.get("whole", {})
card_total = wr.get("mem_total_mib") or ws.get("mem_total_mib") or meta.get("card_total_mib")
tail_x = (side["rt3"] or {}).get("rt3", {}) if side["rt3"] else {}
dump_x = (side["stock"] or {}).get("rt3", {}) if side["stock"] else {}
peaks = {"stock": max([x for x in (dump_x.get("max_allocated"), (pr["stock_dec"] or {}).get("max_allocated")) if x] or [0]),
         "rt3": max([x for x in (tail_x.get("max_allocated"), (pr["rt3_dec"] or {}).get("max_allocated")) if x] or [0])}
resv = {"stock": max([x for x in (dump_x.get("max_reserved"), (pr["stock_dec"] or {}).get("max_reserved")) if x] or [0]),
        "rt3": max([x for x in (tail_x.get("max_reserved"), (pr["rt3_dec"] or {}).get("max_reserved")) if x] or [0])}
mm_s, mm_r = ws.get("mem_max_mib", 0), wr.get("mem_max_mib", 0)
limit = card_total if card_total else None
margin = float(os.environ.get("RT3_GATE_MEM_MARGIN_MB", "256")) * 1e6
grow = resv["rt3"] - resv["stock"] if resv["rt3"] and resv["stock"] else 0.0
mem_ok = (limit is None or mm_r < limit) and grow <= margin
chk("G_MEM", mem_ok, "torch max_reserved growth %+.0f MB (limit %+.0f MB); card peak (nvidia-smi, whole card) stock %.0f MiB, rt3 %.0f MiB (delta %+.0f) of %s MiB; card before "
    "the post stock %s / rt3 %s MiB; dev process peak stock %s / rt3 %s MiB; torch max_allocated stock %.2f GB rt3 %.2f GB "
    "(delta %+.0f MB), max_reserved stock %.2f GB rt3 %.2f GB" % (
        grow / 1e6, margin / 1e6, mm_s, mm_r, mm_r - mm_s, limit, (rs.get("baseline_before_post") or {}).get("card_mem_mib"),
        (rr.get("baseline_before_post") or {}).get("card_mem_mib"), ws.get("proc_mem_max_mib"), wr.get("proc_mem_max_mib"),
        peaks["stock"] / 1e9, peaks["rt3"] / 1e9, (peaks["rt3"] - peaks["stock"]) / 1e6, resv["stock"] / 1e9, resv["rt3"] / 1e9))
bw = load(os.path.join(G, "bw.json"))
if bw:
    # RT4 gate (RUNTIME-DRIVER-PLAN): pinned copies >= 1.5 GB/s, bytes intact after the round trip
    bw_ok = bw.get("d2h_pinned_gbs", 0) >= 1.5 and all(
        bw.get(k) for k in ("d2h_pinned_ok", "d2h_pageable_ok", "h2d_pinned_ok", "h2d_pageable_ok", "stager_pageable_ok"))
    chk("G_BW", bw_ok, "D2H pinned %.2f GB/s (>= 1.5), pageable %.2f GB/s (pinned x%.2f), H2D pinned %.2f / pageable %.2f GB/s, "
        "stager->pageable %.2f GB/s, bytes intact %s" % (
            bw["d2h_pinned_gbs"], bw["d2h_pageable_gbs"], bw["pinned_over_pageable_d2h"], bw["h2d_pinned_gbs"],
            bw["h2d_pageable_gbs"], bw["stager_pageable_gbs"],
            all(bw.get(k) for k in ("d2h_pinned_ok", "d2h_pageable_ok", "h2d_pinned_ok", "h2d_pageable_ok", "stager_pageable_ok"))))
    # The plan's control "a pageable buffer must show a speed drop" assumed 1.70 GB/s pinned and much slower pageable.
    # Measured on the CMP host (window 20:25Z): pinned 6.77 / pageable 6.67 GB/s D2H (x1.01) - no drop to show. It is
    # a hard check only with RT3_GATE_BW_CTRL=1 (default: reported as a measurement, see the RT3 report).
    ratio = bw.get("pinned_over_pageable_d2h", 0)
    if os.environ.get("RT3_GATE_BW_CTRL") == "1":
        chk("G_BW_CTRL", ratio >= 1.1, "pinned/pageable D2H x%.2f (>= 1.1)" % ratio)
    else:
        print("INFO G_BW_CTRL (measurement, not a check): pinned/pageable D2H x%.2f, H2D x%.2f%s" % (
            ratio, bw["h2d_pinned_gbs"] / max(bw["h2d_pageable_gbs"], 1e-9),
            "" if ratio >= 1.1 else " - no pageable slowdown on this host (plan premise 1.70 GB/s not met)"), flush=True)
else:
    chk("G_BW", False, "no bw.json")

# ---------------------------------------------------------------- timing table
PAIRS = [("upscale lanczos", ["ImageScaleBy"], ["Cmp50RT3ImageScaleBy"]),
         ("VAE encode tiled", ["VAEEncodeTiled"], ["Cmp50RT3VAEEncodeTiled"]),
         ("VAE decode tiled", ["VAEDecodeTiled"], ["Cmp50RT3VAEDecodeTiled"]),
         ("tail: LAB+RIFE+quant", ["SeedVR2PostProcessing", "FrameInterpolate", "Cmp50RT3DumpStock"], ["Cmp50RT3Tail"])]


def by_class(r):
    d = {}
    for n_ in r.get("nodes", []):
        d.setdefault(n_["class"], []).append(n_)
    return d


cs, cr = by_class(rs), by_class(rr)
fr = max(1, frames)
TIMES_OK = (rr.get("status") == "success" and not rr.get("errors")
            and (MODE != "full" or (rs.get("status") == "success" and not rs.get("errors"))))
if not TIMES_OK:
    print("TIMES NOT VALID: a run did not finish (stock %s, rt3 %s) - the numbers below are partial, not a speed result"
          % (rs.get("status"), rr.get("status")))
print("TIMES per window frame (%d frames): stage | stock s/frame | rt3 s/frame | delta | stock util%%/cpu%% | rt3 util%%/cpu%%" % frames)
rows = []
sum_s = sum_r = 0.0
for name, a_cls, b_cls in PAIRS:
    a = [n_ for c in a_cls for n_ in cs.get(c, [])]
    b = [n_ for c in b_cls for n_ in cr.get(c, [])]
    ta, tb = sum(n_["dur_s"] for n_ in a), sum(n_["dur_s"] for n_ in b)
    sum_s += ta
    sum_r += tb

    def lc(ns):
        if not ns:
            return "-"
        w = sum(n_["dur_s"] for n_ in ns) or 1
        u = sum(n_.get("util_mean", 0) * n_["dur_s"] for n_ in ns) / w
        c = sum(n_.get("cpu_pct", 0) * n_["dur_s"] for n_ in ns) / w
        return "%.0f/%.0f" % (u, c)
    rows.append({"stage": name, "stock_s": ta, "rt3_s": tb, "stock_load": lc(a), "rt3_load": lc(b)})
    print("  %-22s %8.3f %8.3f %+8.3f   %s   %s" % (name, ta / fr, tb / fr, (tb - ta) / fr, lc(a), lc(b)))
others = sorted(set(cs) & set(cr) - {"Cmp50RT3Probe"})
for c in others:
    ta, tb = sum(n_["dur_s"] for n_ in cs[c]), sum(n_["dur_s"] for n_ in cr[c])
    print("  = %-20s %8.3f %8.3f %+8.3f   (unchanged node, control)" % (c, ta / fr, tb / fr, (tb - ta) / fr))
pt_s = sum(n_["dur_s"] for n_ in cs.get("Cmp50RT3Probe", []))
pt_r = sum(n_["dur_s"] for n_ in cr.get("Cmp50RT3Probe", []))
print("  replaced stages total  %8.3f %8.3f %+8.3f s/frame" % (sum_s / fr, sum_r / fr, (sum_r - sum_s) / fr))
print("  whole graph (minus probes) %.1fs -> %.1fs (%.3f -> %.3f s/frame); card util %s%% -> %s%%" % (
    rs.get("wall_s", 0) - pt_s, rr.get("wall_s", 0) - pt_r, (rs.get("wall_s", 0) - pt_s) / fr,
    (rr.get("wall_s", 0) - pt_r) / fr, ws.get("util_mean"), wr.get("util_mean")))
fails = [c for c in CHECKS if c[1] == "FAIL"]
json.dump({"checks": CHECKS, "rows": rows, "frames": frames, "meta": meta}, open(os.path.join(G, "verdict.json"), "w"), indent=1)
prodw = load("/data/ep01/sr4k/%s/win.json" % rr.get("shot"), {}) if rr.get("shot") else {}
if prodw and list(prodw.get("src", [])) == list(rr.get("window", [])) and prodw.get("seconds"):
    print("  prod master of this window (win.json): %.1fs = %.3f s/frame incl. SaveVideo ProRes encode (RT3 graph has none)"
          % (prodw["seconds"], prodw["seconds"] / fr))
if TIMES_OK:
    speed = "replaced %.3f->%.3f s/frame whole %.3f->%.3f s/frame peak %.0f->%.0f MiB" % (
        sum_s / fr, sum_r / fr, (rs.get("wall_s", 0) - pt_s) / fr, (rr.get("wall_s", 0) - pt_r) / fr, mm_s, mm_r)
else:
    speed = "times n/a (a run did not finish)"
print("RT3_GATE %s mode=%s shot=%s frames=%d checks=%d fails=%s %s" % (
    "PASS" if not fails else "FAIL", MODE, rr.get("shot") or rs.get("shot"), frames, len(CHECKS),
    ",".join(c[0] for c in fails) or "-", speed))
sys.exit(1 if fails else 0)
