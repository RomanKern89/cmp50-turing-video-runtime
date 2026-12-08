#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 cross-check of the two independent listener collections (v1 raw_*, v2 raw2_*), read-only, system python3.

1) shots seen by BOTH listeners: node durations must agree (two processes, two websocket connections);
2) union of complete shots (dedup by card+shot, v2 preferred): per-node aggregate and the shot model a + b x frames.
usage: p0_xcheck.py RESULT_V1.json RESULT_V2.json
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def comp(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in d["rows"]:
        if r.get("complete") in (True, "True") and r.get("frames") and not r.get("win_stale"):
            out[(int(r["gpu"]), r["shot"])] = r
    return out


def fit(pairs):
    n = len(pairs)
    if n < 3 or len({p[0] for p in pairs}) < 2:
        return None
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    b = sum((p[0] - mx) * (p[1] - my) for p in pairs) / sxx
    a = my - b * mx
    ss = sum((p[1] - my) ** 2 for p in pairs)
    sr = sum((p[1] - a - b * p[0]) ** 2 for p in pairs)
    return a, b, (1 - sr / ss) if ss > 0 else 1.0, (sr / n) ** 0.5


def main():
    v1, v2 = comp(sys.argv[1]), comp(sys.argv[2])
    both = sorted(set(v1) & set(v2))
    print("# P0 cross-check of the two listeners")
    print("")
    print("complete shots: v1 %d, v2 %d, seen by both %d" % (len(v1), len(v2), len(both)))
    print("")
    print("## 1) Same prompt, two listeners: node durations")
    print("")
    print("| card | shot | nodes compared | max abs diff s | max rel diff (nodes >= 1 s) | exec_start diff s | "
          "sum nodes v1 / v2 s |")
    print("|---|---|---|---|---|---|---|")
    worst = 0.0
    for k in both:
        a = {n["id"]: n for n in v1[k]["nodes"]}
        b = {n["id"]: n for n in v2[k]["nodes"]}
        diffs, rel = [], []
        for nid in a:
            if nid in b and a[nid].get("dur") is not None and b[nid].get("dur") is not None:
                da, db = float(a[nid]["dur"]), float(b[nid]["dur"])
                diffs.append(abs(da - db))
                if max(da, db) >= 1.0:
                    rel.append(abs(da - db) / max(da, db))
        worst = max([worst] + diffs)
        print("| %d | %s | %d | %.3f | %.4f | %.3f | %.2f / %.2f |" % (
            k[0], k[1], len(diffs), max(diffs) if diffs else -1, max(rel) if rel else -1,
            float(v1[k]["exec_start"]) - float(v2[k]["exec_start"]), float(v1[k]["sum_nodes"]),
            float(v2[k]["sum_nodes"])))
    print("")
    print("- worst node difference between the two listeners: %.3f s" % worst)
    print("")
    u = dict(v1)
    u.update(v2)
    keys = sorted(u, key=lambda k: (k[0], float(u[k]["exec_start"])))
    cnt = {0: 0, 1: 0}
    for k in keys:
        cnt[k[0]] += 1
    tf = sum(int(u[k]["frames"]) for k in keys)
    tw = sum(float(u[k]["win_seconds"]) for k in keys)
    print("## 2) Union of complete shots (v2 preferred): %d shots (g0 %d, g1 %d), %d window frames, %.1f s" % (
        len(keys), cnt[0], cnt[1], tf, tw))
    print("")
    print("shots: %s" % ", ".join("g%d %s (%sf%s)" % (k[0], k[1], u[k]["frames"],
                                                     ", 7B load" if u[k].get("disk_loads") not in (0, "0", None)
                                                     else "") for k in keys))
    print("")
    types = []
    for k in keys:
        for n in u[k]["nodes"]:
            if n["type"] not in types:
                types.append(n["type"])
    print("| node | total s | s per window frame | share of shot | fit a + b x frames (R2) |")
    print("|---|---|---|---|---|")
    for t in types:
        ds = [(int(u[k]["frames"]), float(n["dur"])) for k in keys for n in u[k]["nodes"]
              if n["type"] == t and n.get("dur") is not None]
        tot = sum(d for _, d in ds)
        if tot < 0.5:
            continue
        f = fit(ds)
        print("| %s | %.1f | %.3f | %.1f %% | %s |" % (t, tot, tot / tf, 100 * tot / tw,
                                                     ("%.2f + %.4f x f (%.2f)" % f[:3]) if f else "-"))
    sn = sum(float(u[k]["sum_nodes"]) for k in keys)
    print("| **sum of nodes** | %.1f | %.3f | %.1f %% | |" % (sn, sn / tf, 100 * sn / tw))
    print("")
    f = fit([(int(u[k]["frames"]), float(u[k]["win_seconds"])) for k in keys])
    fl = fit([(int(u[k]["frames"]), float(u[k]["win_seconds"])) for k in keys
              if u[k].get("disk_loads") in (0, "0", None)])
    print("- shot model over the union (win.json s): %.1f s + %.3f s x frames (R2 %.3f, rms residual %.2f s), "
          "frames %d..%d" % (f + (min(int(u[k]["frames"]) for k in keys), max(int(u[k]["frames"]) for k in keys))))
    if fl:
        print("- same without shots that had a 7B disk load: %.1f s + %.3f s x frames (R2 %.3f, rms %.2f s)" % fl)
    # 3) S1.1 natural experiment: /data/studio-video/bin/cmp50_video.py (poll 3 s -> 0.5 s) was replaced at
    #    17:49:05Z mid-run (stat mtime); sr4k.py imports it per shot, so shots whose client started before that
    #    moment still polled every 3 s. Client lag = win.json mtime - execution_success.
    T_S11 = 1796752145.14   # 2026-12-08 17:49:05.14Z
    print("")
    print("## 3) Client lag after the prompt (win.json mtime - execution_success), before/after the S1.1 file swap "
          "17:49:05Z")
    print("")
    print("| card | shot | got prompt UTC | poll | lag s |")
    print("|---|---|---|---|---|")
    old, new = [], []
    import time as _t
    for k in keys:
        r = u[k]
        if r.get("win_mtime") in (None, "None") or r.get("got_prompt") in (None, "None"):
            continue
        lag = float(r["win_mtime"]) - float(r["exec_end"])
        gp = float(r["got_prompt"])
        (old if gp < T_S11 else new).append(lag)
        print("| %d | %s | %s | %s | %.2f |" % (k[0], k[1], _t.strftime("%H:%M:%S", _t.gmtime(gp)),
                                                 "3 s" if gp < T_S11 else "0.5 s", lag))
    print("")
    for name, xs in (("poll 3 s (before)", old), ("poll 0.5 s (after)", new)):
        if xs:
            print("- %s: n=%d, mean %.2f s, min %.2f, max %.2f" % (name, len(xs), sum(xs) / len(xs), min(xs), max(xs)))


if __name__ == "__main__":
    main()
