# -*- coding: utf-8 -*-
"""s2_postcheck.py [--since 2026-12-08T19:46:22Z] - read-only check after the first async shots of D1 (S1+S2).
Prints: worker RSS (comfyui@0/1; every run appends a sample to postcheck_rss.tsv -> trend), /dev/shm/cmp50sr, sr4kfin-*
units (active / failed), shots with ENCODE_FAILED / finalize.json / sr.mov.part, every async shot since the deploy
(graph s, s/source frame, encode, dump) against sync shots of the same window length (median), verify_masters on the
async shots, FAILED lines of prod4k.log since the deploy. Last line: S2_POST OK | WARN <reasons>.
--since default: time stamp of the newest /data/ep01/ops4k/rollback_<TS>_s2 (the deploy). Writes only postcheck_rss.tsv."""
import argparse
import calendar
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.environ.get("S2POST_ROOT", "/data/ep01/sr4k")  # override: test only
RAW, S2 = "/dev/shm/cmp50sr", "/data/ep01/ops4k/S2"
VERIFY = "/data/ep01/ops4k/S1/verify_masters.py"
warn = []


def sh(cmd, t=60):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=t).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return "ERR %s" % e


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


ap = argparse.ArgumentParser()
ap.add_argument("--since", default="")
a = ap.parse_args()
if a.since:
    since = calendar.timegm(time.strptime(a.since, "%Y-%m-%dT%H:%M:%SZ"))
else:
    rb = sorted(glob.glob("/data/ep01/ops4k/rollback_*_s2"))
    m = re.search(r"rollback_(\d{8}T\d{6}Z)_s2$", rb[-1]) if rb else None
    since = calendar.timegm(time.strptime(m.group(1), "%Y%m%dT%H%M%SZ")) if m else time.time() - 3600
now = time.time()
print("S2 postcheck %s, since %s (%.0f min)" % (iso(now), iso(since), (now - since) / 60))

# 1 workers
for n in (0, 1):
    kv = dict(x.split("=", 1) for x in sh(["systemctl", "show", "comfyui@%d" % n, "-p", "MainPID", "-p",
                                             "ActiveEnterTimestamp", "-p", "MemoryCurrent"]).splitlines() if "=" in x)
    pid, st = kv.get("MainPID", "0"), {}
    try:
        for ln in open("/proc/%s/status" % pid):
            k, _, v = ln.partition(":")
            if k in ("VmRSS", "VmHWM"):
                st[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    mc = kv.get("MemoryCurrent", "")
    mc = "%d MiB" % (int(mc) // 2 ** 20) if mc.isdigit() else mc
    print("worker comfyui@%d pid %s since %s: RSS %s MiB, peak RSS %s MiB, cgroup %s" % (
        n, pid, kv.get("ActiveEnterTimestamp"), st.get("VmRSS"), st.get("VmHWM"), mc))
    try:
        with open(os.path.join(S2, "postcheck_rss.tsv"), "a") as f:
            f.write("%s\t%d\t%s\t%s\t%s\n" % (iso(now), n, pid, st.get("VmRSS"), st.get("VmHWM")))
    except OSError:
        pass
try:
    rows = [ln.split("\t") for ln in open(os.path.join(S2, "postcheck_rss.tsv")).read().splitlines()]
    for n in ("0", "1"):
        r = [x for x in rows if x[1] == n and x[2] == rows[-1 if n == "1" else -2][2]]
        if len(r) > 1:
            print("  trend comfyui@%s (same pid, %d samples %s .. %s): RSS %s -> %s MiB" % (n, len(r), r[0][0], r[-1][0],
                                                                                          r[0][3], r[-1][3]))
except (OSError, IndexError):
    pass

# 2 /dev/shm
files = sorted(os.listdir(RAW)) if os.path.isdir(RAW) else []
tot = 0
for x in files:
    p = os.path.join(RAW, x)
    s = os.path.getsize(p)
    tot += s
    print("  raw %s %.2f GB age %.0f s" % (x, s / 1e9, now - os.path.getmtime(p)))
vf = os.statvfs("/dev/shm")
print("/dev/shm/cmp50sr: %d files, %.2f GB; /dev/shm free %.1f GB" % (len(files), tot / 1e9, vf.f_bavail * vf.f_frsize / 1e9))

# 3 finalizer units
act, failed = [], []
for ln in sh(["systemctl", "list-units", "--all", "--plain", "--no-legend", "sr4kfin-*"]).splitlines():
    p = ln.split()
    if len(p) >= 4:
        if p[2] in ("active", "activating", "deactivating"):
            t = sh(["systemctl", "show", "-p", "ActiveEnterTimestamp", "--value", p[0]]).strip()
            act.append("%s (%s since %s)" % (p[0], p[2], t))
        elif p[2] == "failed":
            failed.append(p[0])
print("sr4kfin units: active %d %s; failed %d %s" % (len(act), act, len(failed), failed))
if failed:
    warn.append("failed finalizer units %s" % failed)
if files and not act:
    old = [x for x in files if now - os.path.getmtime(os.path.join(RAW, x)) > 120]
    if old:
        warn.append("raw files without an active finalizer: %s" % old)

# 4 shots
asy, sync = [], []
for d in sorted(glob.glob(ROOT + "/[0-9][0-9][0-9]")):
    k = os.path.basename(d)
    flags = [x for x in ("ENCODE_FAILED", "finalize.json", "sr.mov.part") if os.path.exists(os.path.join(d, x))]
    if flags:
        print("shot %s: %s" % (k, flags))
        if "ENCODE_FAILED" in flags or ("sr.mov.part" in flags and "finalize.json" not in flags):
            warn.append("shot %s %s" % (k, flags))
    wp = os.path.join(d, "win.json")
    try:
        w = json.load(open(wp))
    except (OSError, ValueError):
        continue
    L, mt = w["src"][1] - w["src"][0], os.path.getmtime(wp)
    if w.get("master") == "async" and mt >= since:
        asy.append((k, L, w))
    elif w.get("master") in (None, "sync") and w.get("seconds") and mt >= since - 4 * 3600:
        sync.append((k, L, float(w["seconds"]), mt >= since))
card = {}
for lg in ("/data/ep01/prod4k.log", "/data/ep01/prod4k_g0.log", "/data/ep01/prod4k_g1.log"):
    try:
        for ln in open(lg, errors="replace"):
            m = re.match(r"\S+ (g[01]) (\d{3}) ok SR4K", ln)
            if m:
                card[m.group(2)] = m.group(1)
    except OSError:
        pass
byL = {}
for _, L, s, _ in sync:
    byL.setdefault(L, []).append(s)
pf = [s / L for _, L, s, _ in sync if L]
pfm = statistics.median(pf) if pf else None
print("sync reference: %d shots in the last 4 h (%d since the deploy), median %.2f s/source frame" % (
    len(sync), sum(1 for x in sync if x[3]), pfm or 0))
for k, L, w in asy:
    g = w.get("graph_seconds") or w.get("seconds")
    ref = statistics.median(byL[L]) if L in byL else (pfm * L if pfm else None)
    src = "median of %d same-length sync" % len(byL[L]) if L in byL else "per-frame median x L"
    print("async %s %s L %d: graph %s s (%.2f s/frame), encode %s s, dump %s s, finalized %s | sync ref %s s (%s) -> %s" % (
        k, card.get(k, "g?"), L, g, (g or 0) / L, w.get("encode_seconds"), w.get("dump_seconds"),
        w.get("finalized_utc"), None if ref is None else round(ref, 1), src,
        "n/a" if not (ref and g) else "%+.1f %%" % (100.0 * (g - ref) / ref)))
    if not w.get("finalized_utc"):
        warn.append("async shot %s not finalized yet" % k)
if not asy:
    warn.append("no async shot since %s yet" % iso(since))

# 5 verify_masters on the async shots (read-only mode)
if asy:
    out = sh(["python3", "-B", VERIFY, "--shots", ",".join(k for k, _, _ in asy), "--no-global", "--root", ROOT], t=600)
    for ln in out.splitlines():
        if ln.startswith(("SHOT", "VERIFY", "WAIT", "ERR")):
            print("  " + ln[:300])
    m = re.search(r"VERIFY \S+ (\d+) shots, (\d+) with problems", out)
    if not m or m.group(2) != "0":
        warn.append("verify_masters: %s" % (m.group(0) if m else out.strip()[-200:]))

# 6 FAILED lines since the deploy (log lines carry only HH:MM:SS -> today's UTC date assumed)
day = time.strftime("%Y-%m-%d", time.gmtime(now))
bad = []
try:
    for ln in open("/data/ep01/prod4k.log", errors="replace"):
        m = re.match(r"(\d\d:\d\d:\d\d) (g[01]) .*FAIL", ln)
        if m and calendar.timegm(time.strptime(day + "T" + m.group(1), "%Y-%m-%dT%H:%M:%S")) >= since:
            bad.append(ln.strip()[:200])
except OSError:
    pass
for ln in bad:
    print("  prod4k.log: " + ln)
if bad:
    warn.append("%d FAILED lines in prod4k.log" % len(bad))
print("S2_POST %s" % ("OK" if not warn else "WARN " + "; ".join(warn)))
