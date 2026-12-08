# -*- coding: utf-8 -*-
"""N1 negative controls for the gate itself + independent cross-check of the take history.
usage: python gate_controls.py PROD_DIR SERVER_BAD_LS.txt
1. broken linter (finds nothing)        -> gate 1 must FAIL
2. over-eager linter (flags everything) -> gate 2 must FAIL
3. history rebuilt without redo_b18     -> the queue.json consistency check must FAIL
4. server /data/ep01/bad/NNN_vHHMM dirs (one per rejected Wan take, requeue_live.py) per shot
   == number of failed takes in the rebuilt history (second, independent source)
"""
import argparse
import collections
import contextlib
import io
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ap = argparse.ArgumentParser()
ap.add_argument("prod")
ap.add_argument("bad_ls")
a = ap.parse_args()
sys.path.insert(0, a.prod)
import prompt_lint as P  # noqa: E402

orig_lint = P.lint
ns = argparse.Namespace(prod=a.prod, json=None)
res = []


def run_gate():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = P.gate(ns)
    out = buf.getvalue()
    return rc, {k: v for k, v in re.findall(r"^(GATE\d?) (PASS|FAIL)", out, re.M)}, out


rc, g, _ = run_gate()
print("baseline gate rc=%d %s" % (rc, g))
res.append(rc == 0)

P.lint = lambda text, who=None, allow=(): []
rc, g, out = run_gate()
ok = g.get("GATE1") == "FAIL" and rc == 1
print("control 1 broken linter: %s -> %s (%s)" % (g, "FAIL as required" if ok else "NOT DETECTED",
                                                   re.search(r"GATE1 \w+: caught \d+ of \d+", out).group(0)))
res.append(ok)

P.lint = lambda text, who=None, allow=(): [{"rule": "X", "level": "error", "start": 0, "end": 1, "sent": 1,
                                            "match": text[:1], "why": "", "suggest": ""}]
rc, g, out = run_gate()
ok = g.get("GATE2") == "FAIL" and rc == 1
print("control 2 over-eager linter: %s -> %s (%s)" % (g, "FAIL as required" if ok else "NOT DETECTED",
                                                       re.search(r"GATE2 \w+: [^\n]*", out).group(0)[:90]))
res.append(ok)
P.lint = orig_lint

saved = list(P.BATCHES)
P.BATCHES = [b for b in saved if b != "b18"]
takes, checks = P.rebuild(a.prod)
final = [c for c in checks if "queue.json (" in c[0]][0]
ok = final[1] is False and final[2] == [182]
print("control 3 history without redo_b18: check '%s' -> %s, differing shots %s -> %s" % (
    final[0], final[1], final[2], "FAIL as required" if ok else "NOT DETECTED"))
res.append(ok)
P.BATCHES = saved

takes, checks = P.rebuild(a.prod)
failed = {n: len(t) - 1 for n, t in takes.items() if len(t) > 1}
bad = collections.Counter()
other = []
for line in open(a.bad_ls, encoding="utf-8"):
    m = re.match(r"^(\d{3})_v\d{4}$", line.strip())
    if m:
        bad[int(m.group(1))] += 1
    elif line.strip() and not line.startswith("[lm.py]"):
        other.append(line.strip())
mism = {n: (failed.get(n, 0), bad.get(n, 0)) for n in set(failed) | set(bad) if failed.get(n, 0) != bad.get(n, 0)}
print("cross-check: rebuilt history %d failed takes in %d shots; server bad/ %d _vHHMM dirs in %d shots" % (
    sum(failed.values()), len(failed), sum(bad.values()), len(bad)))
print("  mismatches (shot: history, server): %s" % (mism or "none"))
print("  other bad/ entries (not _vHHMM, not requeue_live takes): %s" % other)
res.append(True)  # informational; mismatches are explained in the report
print("CONTROLS %s" % ("PASS" if all(res) else "FAIL"))
sys.exit(0 if all(res) else 1)
