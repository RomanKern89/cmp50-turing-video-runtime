#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 analysis (runs on lmserver with system python3, read-only): per-shot node table from the passive raw dir.

Sources (independent where possible):
  ws_events.jsonl   progress_state transitions -> node start (first 'running') / end (first 'finished')
  history/*.json    graph (node id -> class_type, shot), execution_start / execution_cached / execution_success (ms)
  journal_gN.json   journalctl -o json of comfyui@N: 'got prompt', 'Prompt executed in X seconds', DiT tqdm s/it per
                    chunk, 'prepared for dynamic VRAM loading', 'Found quantization metadata', RIFE tqdm, TVE err
  gpu.jsonl         nvidia-smi 1 s samples; cpu.jsonl comfyui process CPU %; proc_events.jsonl sr4k.py / ffprobe
  /data/ep01/sr4k/NNN/win.json  client time of the shot (seconds) + window frames; mtime = moment the client finished

usage: p0_analyze.py RAWDIR [--swap TYPE_A,TYPE_B] [--drop TYPE] [--tag NAME]
  --swap / --drop are NEGATIVE CONTROLS of the analysis itself (deliberately wrong id->type mapping).
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

KNOWN_ENC, KNOWN_DEC = 0.80, 1.95      # s per window frame, TURING-VAE-ENGINE-PLAN (shot 040, tile 1024, TVE)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ORDER = ["LoadVideo", "GetVideoComponents", "ImageFromBatch", "ImageScaleBy", "UNETLoader", "VAELoader",
         "SeedVR2Preprocess", "VAEEncodeTiled", "SeedVR2TemporalChunk", "SeedVR2Conditioning", "KSampler",
         "SeedVR2TemporalMerge", "VAEDecodeTiled", "SeedVR2PostProcessing", "FrameInterpolationModelLoader",
         "FrameInterpolate", "CreateVideo", "SaveVideo"]


def jl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def journal(path):
    ev = []
    for e in jl(path):
        m = e.get("MESSAGE")
        if isinstance(m, list):
            m = bytes(m).decode("utf-8", "replace")
        if not isinstance(m, str):
            continue
        ev.append((int(e["__REALTIME_TIMESTAMP"]) / 1e6, ANSI.sub("", m)))
    ev.sort()
    return ev


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fit(pairs):
    """least squares dur = a + b*frames"""
    if len(pairs) < 3 or len({p[0] for p in pairs}) < 2:
        return None
    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    b = sum((p[0] - mx) * (p[1] - my) for p in pairs) / sxx
    a = my - b * mx
    ss = sum((p[1] - my) ** 2 for p in pairs)
    sr = sum((p[1] - a - b * p[0]) ** 2 for p in pairs)
    return a, b, (1 - sr / ss) if ss > 0 else 1.0


def f1(x, nd=1):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


_MASTER = {}


def master_frames(shot):
    """frames in the source master (ffprobe packet count; '-select_streams v:0' differs from sr4k.py's probe on
    purpose, so the proc matcher never mistakes this probe for the client's)."""
    if shot not in _MASTER:
        import subprocess
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                  "stream=nb_read_packets", "-of", "csv=p=0", "/data/ep01/wan/%s/master.mov" % shot],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
            _MASTER[shot] = int(out.split(",")[0])
        except (ValueError, OSError):
            _MASTER[shot] = None
    return _MASTER[shot]


def extra_sections(P, comp, rows, gpu, jr, R, types_seen):
    """Lead requests 2026-12-08 ~17:55Z: (1) clock limits per stage, (2) pre-encode segment by node vs master/window
    length, (3) 'Prompt executed' -> next 'got prompt' and all shots since the worker restart (journal)."""
    # ---------------- (1) clock-limit telemetry per stage (listener v2 fields; absent in v1 raw dirs)
    def samples(port, t0, t1):
        i = port - 8188
        return [(g["t"], x) for g in gpu if g.get("ok") and t0 <= g["t"] <= t1 for x in g["g"]
                if x.get("i") == i and "r_pcap" in x]

    has_v2 = any("r_pcap" in x for g in gpu if g.get("ok") for x in g["g"])
    P("## Clock limits by stage (nvidia-smi 1 s: clocks_event_reasons flags + counters, clocks, power, temperature)")
    P("")
    if not has_v2:
        P("- not in this raw dir (listener v1 had no throttle fields); see the raw2_ dir")
        P("")
    else:
        P("| stage (node) | samples | SW power cap % (flag) | SW power cap % (counter) | thermal % (sw/hw) | "
          "HW slowdown % | median SM MHz | median GR MHz | p10..p90 SM | mean W | power.limit W | mean temp C |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        stages = [t for t in types_seen if t in ("ImageScaleBy", "VAEEncodeTiled", "KSampler", "VAEDecodeTiled",
                                                 "SeedVR2PostProcessing", "FrameInterpolate", "SaveVideo")]
        for t, card in [(t, c) for t in stages for c in (0, 1)]:
            xs, cnt_us, cnt_s = [], 0.0, 0.0
            for r in comp:
                if r["gpu"] != card:
                    continue
                for n in r["nodes"]:
                    if n["type"] == t and n.get("run") and n.get("fin"):
                        s = samples(r["port"], n["run"], n["fin"])
                        xs += [x for _, x in s]
                        cs = [(tt, x["c_pcap"]) for tt, x in s if isinstance(x.get("c_pcap"), (int, float))]
                        if len(cs) >= 2 and cs[-1][0] > cs[0][0]:
                            cnt_us += cs[-1][1] - cs[0][1]
                            cnt_s += cs[-1][0] - cs[0][0]
            if len(xs) < 2:
                continue

            def frac(pred):
                return 100.0 * sum(1 for x in xs if pred(x)) / len(xs)
            sm = sorted(x["sm"] for x in xs)
            P("| %s g%d | %d | %.0f | %s | %.0f | %.0f | %.0f | %.0f | %.0f..%.0f | %.0f | %.0f | %.0f |" % (
                t, card, len(xs), frac(lambda x: x.get("r_pcap") == 1),
                ("%.0f" % (100.0 * cnt_us / 1e6 / cnt_s)) if cnt_s > 0 else "-",
                frac(lambda x: x.get("r_swth") == 1 or x.get("r_hwth") == 1), frac(lambda x: x.get("r_hw") == 1),
                statistics.median(sm), statistics.median(x["gr"] for x in xs), sm[len(sm) // 10],
                sm[min(len(sm) - 1, (9 * len(sm)) // 10)], mean([x["pw"] for x in xs]),
                mean([x["pl"] for x in xs]), mean([x["temp"] for x in xs])))
        allc = [x["c_pcap"] for g in gpu if g.get("ok") for x in g["g"] if isinstance(x.get("c_pcap"), (int, float))]
        P("")
        P("- power-cap counter distinct values over the whole run: %d (if ~1, the counter is not updated by the driver "
          "and only the 1 Hz flag column is usable)" % len(set(allc)))
        P("")
    # ---------------- (2) pre-encode segment: 'got prompt' -> VAEEncodeTiled start, by node
    P("## Pre-encode segment: 'got prompt' -> VAEEncodeTiled start, by node (+ encode end -> first DiT chunk)")
    P("")
    pre_rows = []
    for r in comp:
        nd = {n["type"]: n for n in r["nodes"]}
        enc = nd.get("VAEEncodeTiled")
        if not (enc and enc.get("run") and r.get("got_prompt")):
            continue
        before = sorted([n for n in r["nodes"] if n.get("run") and n["run"] < enc["run"]], key=lambda n: n["run"])
        d = {"shot": r["shot"], "gpu": r["gpu"], "win": r["frames"], "master": master_frames(r["shot"]),
             "queue": r["exec_start"] - r["got_prompt"], "total": enc["run"] - r["got_prompt"]}
        for n in before:
            d[n["type"]] = n["dur"]
        d["setup"] = (before[0]["run"] - r["exec_start"]) if before else None   # prompt start -> first node
        d["gaps"] = d["total"] - d["queue"] - (d["setup"] or 0) - sum(n["dur"] for n in before)
        ks = nd.get("KSampler")
        d["enc"] = enc["dur"]
        d["disk_loads"] = r.get("disk_loads")
        if ks and ks.get("run") and enc.get("fin"):
            d["enc_to_ks"] = ks["run"] - enc["fin"]
            d["ks_to_chunk1"] = r.get("xcheck_ks_start")
            if d["ks_to_chunk1"] is not None:
                d["to_chunk1"] = d["total"] + d["enc"] + d["enc_to_ks"] + d["ks_to_chunk1"]
        pre_rows.append(d)
    cols = ["queue", "setup", "LoadVideo", "GetVideoComponents", "ImageFromBatch", "ImageScaleBy", "SeedVR2Preprocess",
            "gaps"]
    P("| GPU | shot | master frames | window frames | " + " | ".join(cols) +
      " | **total pre-encode** | VAEEncodeTiled | encode end -> KSampler | KSampler start -> chunk 1 staging | "
      "**got prompt -> chunk 1 staging** | disk loads |")
    P("|---|---|---|---|" + "---|" * len(cols) + "---|---|---|---|---|---|")
    for d in pre_rows:
        P("| %d | %s | %s | %d | %s | **%.2f** | %.2f | %s | %s | **%s** | %s |" % (
            d["gpu"], d["shot"], d["master"], d["win"], " | ".join(f1(d.get(c), 2) for c in cols), d["total"],
            d["enc"], f1(d.get("enc_to_ks"), 2), f1(d.get("ks_to_chunk1"), 2), f1(d.get("to_chunk1"), 2),
            d.get("disk_loads")))
    if pre_rows:
        P("| | **mean** | %.1f | %.1f | %s | **%.2f** | %.2f | %s | %s | **%s** | |" % (
            mean([d["master"] for d in pre_rows if d["master"]]) or 0, mean([d["win"] for d in pre_rows]),
            " | ".join(f1(mean([d.get(c) for d in pre_rows]), 2) for c in cols), mean([d["total"] for d in pre_rows]),
            mean([d["enc"] for d in pre_rows]),
            f1(mean([d.get("enc_to_ks") for d in pre_rows]), 2), f1(mean([d.get("ks_to_chunk1") for d in pre_rows]),
                                                                       2), f1(mean([d.get("to_chunk1")
                                                                                    for d in pre_rows]), 2)))
    P("")
    for key in ("total", "ImageScaleBy", "GetVideoComponents", "SeedVR2Preprocess"):
        pts_m = [(d["master"], d[key]) for d in pre_rows if d.get("master") and d.get(key) is not None]
        pts_w = [(d["win"], d[key]) for d in pre_rows if d.get(key) is not None]
        fm, fwn = fit(pts_m), fit(pts_w)
        P("- %s: vs master frames r=%s, fit %s; vs window frames r=%s, fit %s" % (
            key, f1(pearson([p[0] for p in pts_m], [p[1] for p in pts_m]), 3),
            ("%.2f + %.4f*m (R2 %.2f)" % fm) if fm else "-",
            f1(pearson([p[0] for p in pts_w], [p[1] for p in pts_w]), 3),
            ("%.2f + %.4f*w (R2 %.2f)" % fwn) if fwn else "-"))
    P("")
    # ---------------- (3) journal: all shots since the worker restart, executed-in, client gap
    P("## Journal: every prompt since pass C start (executed-in vs frames; 'Prompt executed' -> next 'got prompt')")
    P("")
    # pairing by TIME (fix 2026-12-08 ~20:25 local): the 'ok' line of prod4k.log is written by the client right after
    # the prompt ends, so it is matched to the 'Prompt executed' journal line of the same card within [-2, +15] s.
    # (Index pairing was wrong whenever the exported journal started after 'pass C start'.)
    okl, start_hms = {0: [], 1: []}, None
    day = time.strftime("%Y-%m-%d", time.gmtime(min(r["exec_start"] for r in rows if r.get("exec_start"))))
    for line in open("/data/ep01/prod4k.log", encoding="utf-8", errors="replace"):
        if "pass C start" in line:
            start_hms, okl = line[:8], {0: [], 1: []}
        m = re.search(r"^(\d\d:\d\d:\d\d) g(\d) (\d+) ok SR4K \d+ .*src\[(\d+),(\d+)\) (\d+) frames in (\d+)s", line)
        if m:
            okl[int(m.group(2))].append({"shot": m.group(3), "frames": int(m.group(6)), "win_s": int(m.group(7)),
                                         "t_ok": calendar_ts(day, m.group(1))})
    t_start = calendar_ts(day, start_hms) if start_hms else 0
    allp = []
    for port in (8188, 8189):
        J = jr.get(port, [])
        gps = [t for t, msg in J if "got prompt" in msg and t >= t_start]
        exs = [(t, float(x.group(1))) for t, msg in J if t >= t_start
               for x in [re.search(r"Prompt executed in ([\d.]+) seconds", msg)] if x]
        loads = [t for t, msg in J if "Found quantization metadata" in msg]
        oks = okl.get(port - 8188, [])
        for k, (te, xin) in enumerate(exs):
            gp = [t for t in gps if t <= te - xin + 2]
            nxt = [t for t in gps if t > te]
            d = {"gpu": port - 8188, "k": k, "exec_in": xin, "t_exec_line": te,
                 "got_prompt": gp[-1] if gp else None, "next_got": nxt[0] if nxt else None}
            d["disk_load"] = any(te - xin - 2 <= t <= te for t in loads)
            cand = [o for o in oks if te - 2 <= o["t_ok"] <= te + 15]
            if cand:
                o = min(cand, key=lambda o: abs(o["t_ok"] - te))
                d.update(o)
                d["pair_ok"] = abs(d["win_s"] - xin) <= 5
            allp.append(d)
    P("journal coverage: g0 from %s, g1 from %s (UTC); pass C start %s" % tuple(
        [time.strftime("%H:%M:%S", time.gmtime(jr[p][0][0])) if jr.get(p) else "-" for p in (8188, 8189)] +
        [start_hms or "-"]))
    P("")
    P("| GPU | # | shot | frames | Prompt executed in s | win s (prod4k.log) | pair ok | 7B disk load in prompt | "
      "got prompt -> exec line - executed-in (queue) | 'Prompt executed' -> next 'got prompt' s |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for d in allp:
        P("| %d | %d | %s | %s | %.2f | %s | %s | %s | %s | %s |" % (
            d["gpu"], d["k"], d.get("shot", "?"), d.get("frames", "?"), d["exec_in"], d.get("win_s", "?"),
            d.get("pair_ok", "?"), d["disk_load"],
            f1((d["t_exec_line"] - d["exec_in"] - d["got_prompt"]) if d["got_prompt"] else None, 2),
            f1((d["next_got"] - d["t_exec_line"]) if d["next_got"] else None, 2)))
    P("")
    good = [d for d in allp if d.get("pair_ok")]
    first = [d for d in good if d["disk_load"]]
    rest = [d for d in good if not d["disk_load"]]
    fr = fit([(d["frames"], d["exec_in"]) for d in rest])
    res_ = [d["exec_in"] - fr[0] - fr[1] * d["frames"] for d in rest] if fr else []
    P("- 'Prompt executed in' vs window frames, all paired shots WITHOUT a 7B disk load (n=%d, frames %s..%s): %s; "
      "residual std %s s" % (
          len(rest), min([d["frames"] for d in rest] or [0]), max([d["frames"] for d in rest] or [0]),
          ("%.1f s + %.3f s x frames (R2 %.3f)" % fr) if fr else "-",
          f1(statistics.pstdev(res_), 2) if len(res_) > 1 else "-"))
    if fr:
        for d in first:
            P("- shot with a 7B disk load ('Found quantization metadata' inside the prompt) g%d %s (%d frames): "
              "executed in %.2f s, model predicts %.2f s -> extra %+.1f s" % (
                  d["gpu"], d["shot"], d["frames"], d["exec_in"], fr[0] + fr[1] * d["frames"],
                  d["exec_in"] - fr[0] - fr[1] * d["frames"]))
    cg = [d["next_got"] - d["t_exec_line"] for d in good if d.get("next_got") and d["next_got"] - d["t_exec_line"] < 30]
    if cg:
        P("- client gap 'Prompt executed' line -> next 'got prompt' (journal, both cards, gaps >= 30 s = GPU-window "
          "pauses excluded, n=%d): mean %.2f s, "
          "median %.2f, min %.2f, max %.2f" % (len(cg), mean(cg), statistics.median(cg), min(cg), max(cg)))
    P("")


def solve3(m, v):
    """3x3 linear system by Cramer's rule (no numpy in system python3)."""
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-9:
        return None
    out = []
    for k in range(3):
        mk = [row[:] for row in m]
        for i in range(3):
            mk[i][k] = v[i]
        out.append(det(mk) / d)
    return out


def fit2(rows3):
    """least squares y = a + b*x1 + c*x2 over [(x1, x2, y)] -> (a, b, c, R2) or None."""
    if len(rows3) < 4:
        return None
    s = [[0.0] * 3 for _ in range(3)]
    v = [0.0] * 3
    for x1, x2, y in rows3:
        xs = (1.0, x1, x2)
        for i in range(3):
            v[i] += xs[i] * y
            for j in range(3):
                s[i][j] += xs[i] * xs[j]
    c = solve3(s, v)
    if c is None:
        return None
    my = sum(r[2] for r in rows3) / len(rows3)
    ss = sum((r[2] - my) ** 2 for r in rows3)
    sr = sum((r[2] - c[0] - c[1] * r[0] - c[2] * r[1]) ** 2 for r in rows3)
    return c[0], c[1], c[2], (1 - sr / ss) if ss > 0 else 1.0


def const_section(P, comp, agg, types_seen):
    """Lead question 2026-12-08 ~20:20 local: what the constant ~13 s per shot is made of."""
    P("## Constant part of the shot time (what the intercept of 'a + b x window frames' is made of)")
    P("")
    fw = fit([(r["frames"], r["win_seconds"]) for r in comp])
    if not fw:
        P("- needs >= 3 shots with different window lengths")
        P("")
        return
    P("- shot model (win.json s vs window frames, n=%d): %.1f s + %.3f s x frames (R2 %.3f)" % (len(comp), *fw))
    m3 = [(r["frames"], master_frames(r["shot"]), r["win_seconds"]) for r in comp if master_frames(r["shot"])]
    f2 = fit2(m3)
    if f2:
        P("- two-variable model (window frames w, master frames m, n=%d): %.1f s + %.3f s x w + %.3f s x m (R2 %.3f)"
          % (len(m3), *f2))
    P("  (the number of DiT chunks is not used as a regressor: it is a function of the window length, so it is "
      "collinear with w)")
    nl = [r for r in comp if not r.get("disk_loads")]
    fn = fit([(r["frames"], r["win_seconds"]) for r in nl])
    if fn and len(nl) != len(comp):
        P("- shot model without prompts that had a 7B disk load (n=%d): %.1f s + %.3f s x frames (R2 %.3f)" % (
            len(nl), *fn))
    P("")
    P("Per node: fit vs window frames (a + b x w) and, for nodes before the encode, vs master frames (a + b x m).")
    P("Mean dur = mean seconds per shot. The intercept a of every node adds up to the shot intercept.")
    P("")
    P("| node | mean dur s | a (vs w) s | b s/frame | R2 | a (vs m) s | b (vs m) s/frame | R2 (vs m) |")
    P("|---|---|---|---|---|---|---|---|")
    sa = sb = 0.0
    for t in types_seen:
        ds = [(r["frames"], master_frames(r["shot"]), n["dur"]) for r in comp for n in r["nodes"]
              if n["type"] == t and n["dur"] is not None and not n["cached_ws"]]
        if not ds:
            continue
        fa = fit([(w, y) for w, _, y in ds])
        fm = fit([(m, y) for _, m, y in ds if m])
        if fa:
            sa += fa[0]
            sb += fa[1]
        P("| %s | %.2f | %s | %s | %s | %s | %s | %s |" % (
            t, mean([y for _, _, y in ds]), f1(fa[0] if fa else None, 2), f1(fa[1] if fa else None, 3),
            f1(fa[2] if fa else None, 2), f1(fm[0] if fm else None, 2), f1(fm[1] if fm else None, 4),
            f1(fm[2] if fm else None, 2)))
    gaps_in = [(r["frames"], r["span"] - r["sum_nodes"]) for r in comp]
    fg = fit(gaps_in)
    pm = [(r["frames"], r["win_mtime"] - r["exec_end"]) for r in comp if r.get("win_mtime")]
    fp = fit(pm)
    qs = [(r["frames"], r["exec_start"] - r["got_prompt"]) for r in comp if r.get("got_prompt")]
    P("| (gaps between nodes) | %.2f | %s | %s | | | | |" % (mean([y for _, y in gaps_in]), f1(fg[0] if fg else None, 2),
                                                          f1(fg[1] if fg else None, 3)))
    P("| (client: execution_success -> win.json) | %s | %s | %s | | | | |" % (
        f1(mean([y for _, y in pm]), 2), f1(fp[0] if fp else None, 2), f1(fp[1] if fp else None, 3)))
    fq = fit(qs)
    P("| (queue: 'got prompt' -> execution_start) | %s | %s | %s | | | | |" % (
        f1(mean([y for _, y in qs]), 2), f1(fq[0] if fq else None, 2), f1(fq[1] if fq else None, 3)))
    P("| **sum of node intercepts / slopes** | | **%.1f** | **%.3f** | | | | |" % (sa, sb))
    P("")
    P("- note: per-node intercepts include fit noise (window lengths of the sample are clustered), so their sum need "
      "not equal the shot intercept exactly; 'a (vs m)' shows which pre-encode nodes scale with the MASTER length "
      "(whole master decoded) rather than the window")
    P("")


def calendar_ts(day, hms):
    import calendar
    return calendar.timegm(time.strptime(day + " " + hms, "%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--swap", default="")
    ap.add_argument("--drop", default="")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--sr4k", default="/data/ep01/sr4k")
    ap.add_argument("--work", default="")   # journal_gN.json in, tables out (raw dir is root-owned)
    a = ap.parse_args()
    swap = a.swap.split(",") if a.swap else []
    R = a.raw
    W = a.work or R

    ws = jl(os.path.join(R, "ws_events.jsonl"))
    t_listen = {}
    for e in ws:
        if e["type"] == "_connected" and e["port"] not in t_listen:
            t_listen[e["port"]] = e["t"]
    nodes = {}      # (port, pid) -> nid -> {run, fin}
    prog = {}       # (port, pid) -> [(t, node, value, max)]
    status = {}     # port -> [(t, queue_remaining)]
    nev = {}
    for e in ws:
        typ, d, port = e["type"], e.get("data"), e.get("port")
        nev[typ] = nev.get(typ, 0) + 1
        if typ == "progress_state":
            k = (port, d["prompt_id"])
            rec = nodes.setdefault(k, {})
            for nid, st in d["nodes"].items():
                r = rec.setdefault(nid, {})
                if st["state"] == "running" and "run" not in r:
                    r["run"] = e["t"]
                elif st["state"] == "finished" and "fin" not in r:
                    r["fin"] = e["t"]
        elif typ == "progress":
            prog.setdefault((port, d.get("prompt_id")), []).append((e["t"], d.get("node"), d.get("value"), d.get("max")))
        elif typ == "status":
            q = (d.get("status") or {}).get("exec_info", {}).get("queue_remaining")
            status.setdefault(port, []).append((e["t"], q))

    gpu = jl(os.path.join(R, "gpu.jsonl"))
    cpu = jl(os.path.join(R, "cpu.jsonl"))
    pev = jl(os.path.join(R, "proc_events.jsonl"))
    jr = {p: journal(os.path.join(W, "journal_g%d.json" % (p - 8188))) for p in (8188, 8189)}
    gpu_bad = sum(1 for g in gpu if not g.get("ok"))

    def gpu_avg(port, t0, t1):
        i = port - 8188
        u = [x["util"] for g in gpu if g.get("ok") and t0 <= g["t"] <= t1 for x in g["g"] if x.get("i") == i]
        p = [x["pw"] for g in gpu if g.get("ok") and t0 <= g["t"] <= t1 for x in g["g"] if x.get("i") == i]
        c = [x["sm"] for g in gpu if g.get("ok") and t0 <= g["t"] <= t1 for x in g["g"] if x.get("i") == i]
        # v2 listener only: clocks_event_reasons.sw_power_cap flag (1 s samples) -> fraction of samples in power cap
        k = [x["r_pcap"] for g in gpu if g.get("ok") and t0 <= g["t"] <= t1 for x in g["g"]
             if x.get("i") == i and x.get("r_pcap") in (0, 1)]
        return (mean(u), mean(p), len(u), mean(c), (sum(k) / len(k)) if k else None, len(k))

    def cpu_avg(port, t0, t1):
        c = [r.get("c%d" % port) for r in cpu if t0 <= r["t"] <= t1]
        s = [r.get("sys_busy") for r in cpu if t0 <= r["t"] <= t1]
        return mean(c), mean(s)

    # optional nvidia-smi dmon -s ut -o DT files (server TZ = UTC): PCIe rx/tx MB/s per card
    import calendar
    dm = []
    for fp in glob.glob(os.path.join(os.path.dirname(R.rstrip("/")), "dmon*.txt")):
        for line in open(fp, encoding="utf-8", errors="replace"):
            p = line.split()
            if len(p) == 11 and p[0].isdigit():
                try:
                    t = calendar.timegm(time.strptime(p[0] + " " + p[1], "%Y%m%d %H:%M:%S"))
                    dm.append((t, int(p[2]), float(p[3]), float(p[9]), float(p[10])))
                except ValueError:
                    pass
    dm = sorted({(x[0], x[1]): x for x in dm}.values())    # two overlapping dmon files -> one sample per (t, gpu)

    def dmon_avg(port, t0, t1):
        x = [(sm, rx, tx) for t, g, sm, rx, tx in dm if g == port - 8188 and t0 <= t <= t1]
        if len(x) < 2:
            return None
        return (mean([v[0] for v in x]), mean([v[1] for v in x]), mean([v[2] for v in x]), len(x))

    # sr4k.py and ffprobe lifetimes. passive_prof.py converted /proc starttime with the INTEGER btime, so its absolute
    # start times are early by frac(boot time); correct with the sub-second boot time from /proc/uptime (10 ms)
    with open("/proc/uptime") as f:
        up = float(f.read().split()[0])
    now = time.time()
    with open("/proc/stat") as f:
        btime = int([x for x in f if x.startswith("btime")][0].split()[1])
    boot_off = (now - up) - btime
    procs = {}
    for e in pev:
        m = re.search(r"sr4k\.py (\d) \S+ \S+ (\d+)", e["cmd"])
        kind = None
        if m and "python" in e["cmd"]:
            kind, key = "sr4k", (int(m.group(1)), m.group(2))
        else:
            # exactly sr4k.py's probe (other ffprobe runs on the masters were seen from other sessions, 17:42:34Z)
            m = re.search(r"^ffprobe -v error -select_streams v -count_packets -show_entries stream=nb_read_packets "
                          r"-of csv=p=0 /data/ep01/wan/(\d+)/master\.mov$", e["cmd"].strip())
            if m:
                kind, key = "ffprobe", (None, m.group(1))
        if not kind:
            continue
        r = procs.setdefault((kind, key[1], e["pid"]), {"gpu": key[0]})
        if e["ev"] == "start":
            r["start"] = e["start"] + boot_off
            r["seen"] = e["t"]
        else:
            r["end"] = e["t"]

    def proc(kind, shot):
        c = [v for (k, s, _), v in procs.items() if k == kind and s == shot]
        c.sort(key=lambda v: v.get("start", 0))
        return c[-1] if c else None

    # ------------------------------------------------------------------ per prompt
    rows = []
    for hp in sorted(glob.glob(os.path.join(R, "history", "*.json"))):
        port, pid = os.path.basename(hp)[:-5].split("_", 1)
        port = int(port)
        h = json.load(open(hp, encoding="utf-8"))
        graph = h["prompt"][2]
        types = {nid: n["class_type"] for nid, n in graph.items()}
        if swap:                                  # negative control: wrong mapping
            ia = [n for n, t in types.items() if t == swap[0]]
            ib = [n for n, t in types.items() if t == swap[1]]
            for n in ia:
                types[n] = swap[1]
            for n in ib:
                types[n] = swap[0]
        msgs = {}
        for ev, d in h["status"].get("messages", []):
            msgs.setdefault(ev, d)
        es = msgs.get("execution_start", {}).get("timestamp")
        ee = msgs.get("execution_success", {}).get("timestamp")
        cached = msgs.get("execution_cached", {}).get("nodes", [])
        lv = [n["inputs"].get("file", "") for n in graph.values() if n["class_type"] == "LoadVideo"]
        m = re.search(r"ep01s_(\d+)_g(\d)", lv[0] if lv else "")
        shot = m.group(1) if m else "?"
        r = {"port": port, "gpu": port - 8188, "pid": pid, "shot": shot, "status": h["status"].get("status_str"),
             "exec_start": es / 1000 if es else None, "exec_end": ee / 1000 if ee else None, "cached": cached}
        r["span"] = r["exec_end"] - r["exec_start"] if es and ee else None
        r["complete"] = bool(es and ee and r["status"] == "success" and port in t_listen
                             and r["exec_start"] > t_listen[port] + 0.5)
        nd = nodes.get((port, pid), {})
        r["nodes"] = []
        for nid, t in types.items():
            x = nd.get(nid, {})
            run, fin = x.get("run"), x.get("fin")
            item = {"id": nid, "type": t, "run": run, "fin": fin,
                    "cached_ws": run is None and fin is not None, "cached_hist": nid in cached}
            item["ws_seen"] = run is not None or fin is not None
            if not item["ws_seen"] and item["cached_hist"]:
                # cached at prompt start (history execution_cached) and never staged -> no progress_state at all
                item["cached_ws"] = True
            item["dur"] = (fin - run) if (run and fin) else (0.0 if item["cached_ws"] else None)
            if run and fin:
                (item["gpu_util"], item["gpu_pw"], item["gpu_n"], item["gpu_sm"], item["gpu_pcap"],
                 item["gpu_pcap_n"]) = gpu_avg(port, run, fin)
                item["cpu_proc"], item["cpu_sys"] = cpu_avg(port, run, fin)
                item["dmon"] = dmon_avg(port, run, fin)
            r["nodes"].append(item)
        if r["complete"] and any(n["dur"] is None for n in r["nodes"]):
            r["complete"] = False
            r["why"] = "node without start/finish: " + ",".join(n["type"] for n in r["nodes"] if n["dur"] is None)
        drop = [n for n in r["nodes"] if n["type"] == a.drop]
        r["sum_nodes"] = sum(n["dur"] or 0 for n in r["nodes"] if n not in drop)
        # client view
        wj = os.path.join(a.sr4k, shot, "win.json")
        if os.path.exists(wj):
            w = json.load(open(wj))
            r["win_seconds"] = w.get("seconds")
            r["frames"] = w["src"][1] - w["src"][0]
            r["win_mtime"] = os.path.getmtime(wj)
            r["chunks"] = (w.get("chunks") or {}).get("latent_sizes")
            if r["exec_end"] and not (r["exec_end"] - 5 <= r["win_mtime"] <= r["exec_end"] + 30):
                r["win_stale"] = True      # win.json not from this prompt
        # journal
        J = jr.get(port, [])
        if r["exec_start"] and r["exec_end"]:
            t0, t1 = r["exec_start"], r["exec_end"]
            gp = [t for t, msg in J if "got prompt" in msg and t0 - 60 <= t <= t0 + 1]
            r["got_prompt"] = gp[-1] if gp else None
            pe = [float(x.group(1)) for t, msg in J if t1 - 2 <= t <= t1 + 10
                  for x in [re.search(r"Prompt executed in ([\d.]+) seconds", msg)] if x]
            r["comfy_exec"] = pe[0] if pe else None
            ks = [n for n in r["nodes"] if n["type"] == "KSampler" and n["run"]]
            if ks:
                k0, k1 = ks[0]["run"], ks[0]["fin"]
                sit = []
                for t, msg in J:
                    if k0 - 1 <= t <= k1 + 3 and "Frame interpolation" not in msg:
                        f = re.findall(r"\b1/1 \[[^\]]*?([\d.]+)s/it", msg)
                        if f:
                            sit.append(float(f[-1]))
                r["dit_sit"] = sit
                r["dit_prepared"] = sum(1 for t, msg in J if k0 - 1 <= t <= k1 + 1
                                        and "SeedVR2 prepared for dynamic VRAM loading" in msg)
            # independent boundary check from journal markers: decode start = 'Requested to load VideoAutoencoder'
            # after KSampler start; RIFE start = 'Model IFNet prepared'. ws: FrameInterpolate.run - VAEDecodeTiled.run
            if ks:
                jd = [t for t, msg in J if ks[0]["run"] <= t <= t1 and "Requested to load VideoAutoencoder" in msg]
                ji = [t for t, msg in J if ks[0]["run"] <= t <= t1 and "Model IFNet prepared" in msg]
                nd_ = {n["type"]: n for n in r["nodes"]}
                if jd and ji and nd_.get("VAEDecodeTiled", {}).get("run") and nd_.get("FrameInterpolate", {}).get("run"):
                    r["xcheck_dec_block"] = (ji[0] - jd[0], nd_["FrameInterpolate"]["run"] - nd_["VAEDecodeTiled"]["run"])
                jp = [t for t, msg in J if k0 - 1 <= t <= k1 + 1 and "SeedVR2 prepared for dynamic VRAM loading" in msg]
                if jp:
                    r["xcheck_ks_start"] = jp[0] - k0      # first chunk staging after KSampler start (ws)
            r["disk_loads"] = sum(1 for t, msg in J if t0 - 1 <= t <= t1 + 1 and "Found quantization metadata" in msg)
            r["load_requests"] = [msg.strip()[:60] for t, msg in J if t0 - 1 <= t <= t1 + 1 and "Requested to load" in msg]
            tve = [int(x.group(1)) for t, msg in J if t0 <= t <= t1 + 1
                   for x in [re.search(r"CMP50 TVE calls .*'err': (\d+)", msg)] if x]
            r["tve_err_max"] = max(tve) if tve else None
            rf = []
            for t, msg in J:
                if t0 <= t <= t1 + 3:
                    ms = re.findall(r"Frame interpolation: 100%\|[^|]*\| (\d+)/\d+ \[(\d+):(\d+)<", msg)
                    if ms:
                        rf.append((int(ms[-1][0]), int(ms[-1][1]) * 60 + int(ms[-1][2])))
            r["rife_tqdm"] = rf[-1] if rf else None    # (interpolated frames, tqdm elapsed s, 1 s resolution)
        rows.append(r)

    rows.sort(key=lambda r: (r["port"], r["exec_start"] or 0))
    comp = [r for r in rows if r["complete"] and r.get("frames") and not r.get("win_stale")]

    # ------------------------------------------------------------------ between shots
    # GPU-window pauses (W0 regulation) make a gap long: exclude them, list them separately
    paused = set()
    if os.path.exists("/data/ep01/prod4k.log"):
        for line in open("/data/ep01/prod4k.log", encoding="utf-8", errors="replace"):
            m = re.search(r"(g\d) paused before (\d+)", line)
            if m:
                paused.add((m.group(1), m.group(2)))
    for port in (8188, 8189):
        seq = [r for r in rows if r["port"] == port and r["exec_start"] and r["exec_end"]]
        for p, q in zip(seq, seq[1:]):
            g = {"prev": p["shot"], "next": q["shot"], "gap": q["exec_start"] - p["exec_end"]}
            if p.get("win_mtime") and not p.get("win_stale"):
                g["poll_move_json"] = p["win_mtime"] - p["exec_end"]
            if p.get("got_prompt") and p.get("win_seconds"):
                g["poll_move_est"] = p["got_prompt"] + p["win_seconds"] - p["exec_end"]
            sp, sq = proc("sr4k", p["shot"]), proc("sr4k", q["shot"])
            fq = proc("ffprobe", q["shot"])
            if sp and sp.get("end") and p.get("win_mtime"):
                g["py_exit"] = sp["end"] - p["win_mtime"]          # 0.25 s resolution
            if sp and sp.get("end") and sq and sq.get("start"):
                g["bash_loop"] = sq["start"] - sp["end"]
            if sq and sq.get("start") and fq and fq.get("start"):
                g["py_start_to_ffprobe"] = fq["start"] - sq["start"]
            if fq and fq.get("start") and fq.get("end"):
                g["ffprobe"] = fq["end"] - fq["start"]
            if fq and fq.get("end") and q.get("got_prompt"):
                g["copy_graph_post"] = q["got_prompt"] - fq["end"]
            if q.get("got_prompt"):
                g["queue_to_start"] = q["exec_start"] - q["got_prompt"]
            if sq and sq.get("start") and q.get("got_prompt"):
                g["client_start_to_post"] = q["got_prompt"] - sq["start"]
            u, _, n, _, _, _ = gpu_avg(port, p["exec_end"], q["exec_start"])
            if sq and sq.get("start") and p.get("win_mtime"):
                g["json_to_next_py_start"] = sq["start"] - p["win_mtime"]     # both precise (mtime, /proc starttime)
            g["gpu_util"], g["gpu_n"] = u, n
            g["paused"] = ("g%d" % (port - 8188), q["shot"]) in paused or g["gap"] > 30
            q["gap_before"] = g

    # ------------------------------------------------------------------ report
    L = []
    P = L.append
    P("# P0 table [%s] raw=%s" % (a.tag, R))
    P("")
    P("ws events: %s; nvidia-smi bad samples: %d of %d" % (json.dumps(nev, sort_keys=True), gpu_bad, len(gpu)))
    P("process start times corrected by +%.3f s (frac of boot time; /proc/uptime vs integer btime)" % boot_off)
    P("prompts in history: %d; complete (started after listener, success, all nodes timed, win.json fresh): %d" %
      (len(rows), len(comp)))
    for r in rows:
        if not r["complete"] or r.get("win_stale"):
            P("  excluded: port %d shot %s status %s complete=%s why=%s stale=%s" % (
                r["port"], r["shot"], r["status"], r["complete"], r.get("why", "-"), r.get("win_stale", False)))
    P("")
    P("## All prompts, raw node timeline (incl. excluded): id type dur(s) [cached_ws/cached_hist]")
    P("")
    for r in rows:
        P("- port %d shot %s start %s end %s span %s exec_in %s got_prompt %s dit_sit %s rife %s: %s" % (
            r["port"], r["shot"], f1(r["exec_start"], 2), f1(r["exec_end"], 2), f1(r["span"], 2),
            f1(r.get("comfy_exec"), 2), f1(r.get("got_prompt"), 2), r.get("dit_sit"), r.get("rife_tqdm"),
            "; ".join("%s %s %s%s" % (n["id"], n["type"], f1(n["dur"], 2),
                                      " [c%d/%d]" % (n["cached_ws"], n["cached_hist"])
                                      if (n["cached_ws"] or n["cached_hist"]) else "") for n in
                      sorted(r["nodes"], key=lambda n: n["run"] or n["fin"] or 0))))
    P("")
    if not comp:
        txt = "\n".join(L) + "\n"
        print(txt)
        print("GATES", json.dumps({"no_complete_prompts": True}))
        return
    # per-shot summary
    P("## Per shot (complete prompts)")
    P("")
    P("| GPU | shot | frames | win.json s | Comfy 'executed in' s | history span s | sum nodes s | sum/win | "
      "gap before s | DiT chunks (journal s/it) | disk loads | TVE err |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in comp:
        sit = r.get("dit_sit") or []
        P("| %d | %s | %d | %s | %s | %s | %s | %s | %s | %d: %s | %s | %s |" % (
            r["gpu"], r["shot"], r["frames"], f1(r.get("win_seconds")), f1(r.get("comfy_exec"), 2), f1(r["span"], 2),
            f1(r["sum_nodes"], 2), f1(r["sum_nodes"] / r["win_seconds"], 3) if r.get("win_seconds") else "-",
            f1((r.get("gap_before") or {}).get("gap"), 2), len(sit), "+".join("%.1f" % x for x in sit) + " lat%s" % (
                r.get("chunks"),),
            r.get("disk_loads"), r.get("tve_err_max")))
    P("")
    # per shot per node
    P("## Per shot by node: seconds (GPU util %, comfy CPU %)")
    P("")
    types_seen = [t for t in ORDER if any(n["type"] == t for r in comp for n in r["nodes"])]
    types_seen += sorted({n["type"] for r in comp for n in r["nodes"]} - set(types_seen))
    P("| node | " + " | ".join("g%d %s (%df)" % (r["gpu"], r["shot"], r["frames"]) for r in comp) + " |")
    P("|---|" + "---|" * len(comp))
    for t in types_seen:
        cells = []
        for r in comp:
            ns = [n for n in r["nodes"] if n["type"] == t]
            if not ns:
                cells.append("")
                continue
            n = ns[0]
            if n["cached_ws"]:
                cells.append("cached")
            else:
                cells.append("%.2f (%s, %s)" % (n["dur"], f1(n.get("gpu_util"), 0), f1(n.get("cpu_proc"), 0)))
        P("| %s | %s |" % (t, " | ".join(cells)))
    P("")
    # aggregate per window frame
    tot_frames = sum(r["frames"] for r in comp)
    tot_win = sum(r["win_seconds"] for r in comp)
    P("## Aggregate over %d complete shots, %d window frames, %.1f s of shots (win.json)" % (len(comp), tot_frames,
                                                                                            tot_win))
    P("")
    P("| node | total s | s per window frame | fit a + b*frames (R2) | mean GPU util % | mean GPU W | SM MHz | "
      "power cap % of time (1 s flag) | comfy CPU % | share of shot (win.json) |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    agg = {}
    for t in types_seen:
        ds = [(r["frames"], n) for r in comp for n in r["nodes"] if n["type"] == t]
        tot = sum(n["dur"] or 0 for _, n in ds)
        ft = fit([(fr, n["dur"]) for fr, n in ds if n["dur"] is not None and not n["cached_ws"]])
        w = [(n["dur"], n.get("gpu_util")) for _, n in ds if n.get("gpu_util") is not None]
        gu = sum(d * u for d, u in w) / sum(d for d, _ in w) if w and sum(d for d, _ in w) > 0 else None
        wp = [(n["dur"], n.get("gpu_pw")) for _, n in ds if n.get("gpu_pw") is not None]
        gp = sum(d * u for d, u in wp) / sum(d for d, _ in wp) if wp and sum(d for d, _ in wp) > 0 else None
        wsm = [(n["dur"], n.get("gpu_sm")) for _, n in ds if n.get("gpu_sm") is not None]
        sm = sum(d * u for d, u in wsm) / sum(d for d, _ in wsm) if wsm and sum(d for d, _ in wsm) > 0 else None
        wc = [(n["dur"], n.get("cpu_proc")) for _, n in ds if n.get("cpu_proc") is not None]
        cp = sum(d * u for d, u in wc) / sum(d for d, _ in wc) if wc and sum(d for d, _ in wc) > 0 else None
        # power cap: samples pooled over all nodes of this type (each 1 s sample counts once)
        pk = [(n.get("gpu_pcap"), n.get("gpu_pcap_n")) for _, n in ds if n.get("gpu_pcap") is not None]
        pkn = sum(c for _, c in pk)
        pc = (sum(v * c for v, c in pk) / pkn) if pkn else None
        ncached = sum(1 for _, n in ds if n["cached_ws"])
        agg[t] = {"total": tot, "per_frame": tot / tot_frames if tot_frames else None, "share": tot / tot_win if tot_win
                  else None, "gpu": gu, "pw": gp, "cpu": cp, "fit": ft, "cached": ncached, "sm": sm, "pcap": pc,
                  "pcap_n": pkn}
        P("| %s%s | %.1f | %.3f | %s | %s | %s | %s | %s | %s | %.1f %% |" % (
            t, " (cached %d/%d)" % (ncached, len(ds)) if ncached else "", tot, agg[t]["per_frame"],
            ("%.1f + %.3f*f (%.2f)" % ft) if ft else "-", f1(gu, 0), f1(gp, 0), f1(sm, 0),
            ("%.0f (n=%d)" % (100 * pc, pkn)) if pc is not None else "-", f1(cp, 0), 100 * agg[t]["share"]))
    sum_nodes = sum(r["sum_nodes"] for r in comp)
    span = sum(r["span"] for r in comp)
    P("| (gaps between nodes inside the prompt) | %.1f | %.3f | | | | | | | %.1f %% |" % (
        span - sum_nodes, (span - sum_nodes) / tot_frames, 100 * (span - sum_nodes) / tot_win))
    pm = [r["gap_before"].get("poll_move_json") for r in comp if r.get("gap_before")]
    pm_all = [r["win_mtime"] - r["exec_end"] for r in comp if r.get("win_mtime")]
    P("| (client after prompt end: poll lag + move + json, win.json mtime - execution_success) | %.1f | %.3f | | | | |"
      " | | %.1f %% |" % (sum(pm_all), sum(pm_all) / tot_frames, 100 * sum(pm_all) / tot_win))
    P("| **sum of nodes** | %.1f | %.3f | | | | | | | %.1f %% |" % (sum_nodes, sum_nodes / tot_frames,
                                                                  100 * sum_nodes / tot_win))
    P("")
    fw = fit([(r["frames"], r["win_seconds"]) for r in comp])
    P("- shot time model (win.json seconds vs window frames, %d shots): %s" % (
        len(comp), ("%.1f s + %.3f s x frames (R2 %.3f)" % fw) if fw else "needs >= 3 shots with different lengths"))
    ints = [(t, agg[t]["fit"][0], agg[t]["fit"][1]) for t in types_seen if agg[t].get("fit")]
    if ints:
        P("- constant part by node (fit intercept a, slope b per window frame): %s; sum of a = %.1f s, sum of b = "
          "%.3f s/frame" % (", ".join("%s a=%.1f b=%.3f" % x for x in ints), sum(x[1] for x in ints),
                            sum(x[2] for x in ints)))
    P("")
    const_section(P, comp, agg, types_seen)
    # DiT breakdown
    ks_tot = agg.get("KSampler", {}).get("total", 0)
    sit_tot = sum(sum(r.get("dit_sit") or []) for r in comp)
    nchunks = sum(len(r.get("dit_sit") or []) for r in comp)
    P("## DiT 7B (KSampler) breakdown")
    P("")
    P("- KSampler node total %.1f s = %.1f %% of shot time; pure DiT steps (journal tqdm s/it, %d chunks) %.1f s = "
      "%.1f %%; rest inside KSampler (per-chunk staging 'prepared for dynamic VRAM loading', conditioning, merge into "
      "batch) %.1f s = %.2f s per shot, %.2f s per chunk" % (
          ks_tot, 100 * ks_tot / tot_win, nchunks, sit_tot, 100 * sit_tot / tot_win, ks_tot - sit_tot,
          (ks_tot - sit_tot) / len(comp), (ks_tot - sit_tot) / max(1, nchunks)))
    exp_chunks = [(r["shot"], len(r.get("dit_sit") or []), len(r.get("chunks") or []), r.get("dit_prepared"))
                  for r in comp]
    P("- chunks per shot (journal s/it lines, win.json latent_sizes, 'prepared' lines): %s" % exp_chunks)
    P("- disk reloads of a model inside complete prompts ('Found quantization metadata'): %d; 'Requested to load' "
      "lines: %s" % (sum(r.get("disk_loads") or 0 for r in comp),
                     sorted({x for r in comp for x in (r.get("load_requests") or [])})))
    ul = [n for r in comp for n in r["nodes"] if n["type"] in ("UNETLoader", "VAELoader",
                                                               "FrameInterpolationModelLoader")]
    P("- loader nodes (UNETLoader, VAELoader, FrameInterpolationModelLoader): %d of %d in history execution_cached; "
      "%d of them had any progress_state (0 = never staged, not executed); non-loader nodes in execution_cached: %d" % (
          sum(1 for n in ul if n["cached_hist"]), len(ul), sum(1 for n in ul if n["ws_seen"]),
          sum(1 for r in comp for n in r["nodes"] if n["cached_hist"] and n not in ul)))
    P("")
    # PCIe by node (dmon, only nodes inside the dmon window)
    if dm:
        P("## PCIe traffic by node (nvidia-smi dmon -s ut, 1 s; nodes inside the dmon window only)")
        P("")
        P("dmon covers %s .. %s UTC, %d samples (both cards). rx = host->GPU, tx = GPU->host, MB = 10^6 B as printed "
          "by dmon (MB/s x s). Per window frame = node volume / window frames of the same shots." % (
              time.strftime("%H:%M:%S", time.gmtime(dm[0][0])), time.strftime("%H:%M:%S", time.gmtime(dm[-1][0])),
              len(dm)))
        P("")
        P("| node | n nodes | dmon sm % | rx MB/s (host->GPU) | tx MB/s (GPU->host) | rx GB per node | "
          "rx MB per window frame | tx MB per window frame |")
        P("|---|---|---|---|---|---|---|---|")
        for t in types_seen:
            xs = [(n["dur"], n["dmon"], r["frames"]) for r in comp for n in r["nodes"] if n["type"] == t and n.get("dmon")]
            if xs:
                fr_ = sum(f for _, _, f in xs)
                P("| %s | %d | %.0f | %.0f | %.0f | %.2f | %.1f | %.1f |" % (
                    t, len(xs), mean([d[0] for _, d, _ in xs]), mean([d[1] for _, d, _ in xs]),
                    mean([d[2] for _, d, _ in xs]), mean([dur * d[1] / 1024 for dur, d, _ in xs]),
                    sum(dur * d[1] for dur, d, _ in xs) / fr_, sum(dur * d[2] for dur, d, _ in xs) / fr_))
        P("")
        # whole shot: integrate the 1 s samples over [execution_start, execution_success]
        P("Whole shot (sum of 1 s dmon samples over the prompt span; shots fully inside the dmon window):")
        P("")
        P("| GPU | shot | window frames | span s | samples | rx GB | tx GB | rx MB/frame | tx MB/frame | mean rx MB/s | "
          "peak rx MB/s |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        tot_rx = tot_tx = tot_f = 0.0
        for r in comp:
            xs = [(rx, tx) for t, g, sm_, rx, tx in dm if g == r["gpu"] and r["exec_start"] <= t <= r["exec_end"]]
            if not xs or dm[0][0] > r["exec_start"] or dm[-1][0] < r["exec_end"] or len(xs) < 0.9 * r["span"]:
                continue
            rx, tx = sum(x[0] for x in xs), sum(x[1] for x in xs)
            tot_rx, tot_tx, tot_f = tot_rx + rx, tot_tx + tx, tot_f + r["frames"]
            P("| %d | %s | %d | %.1f | %d | %.2f | %.2f | %.1f | %.1f | %.0f | %.0f |" % (
                r["gpu"], r["shot"], r["frames"], r["span"], len(xs), rx / 1000, tx / 1000, rx / r["frames"],
                tx / r["frames"], rx / len(xs), max(x[0] for x in xs)))
        if tot_f:
            P("| | **all** | %d | | | %.2f | %.2f | **%.1f** | **%.1f** | | |" % (
                tot_f, tot_rx / 1000, tot_tx / 1000, tot_rx / tot_f, tot_tx / tot_f))
        P("")
    # between shots
    gaps_all = [r["gap_before"] for r in comp if r.get("gap_before")]
    gaps = [g for g in gaps_all if not g.get("paused")]
    for g in gaps_all:
        if g.get("paused"):
            P("- gap before %s excluded as a GPU-window pause / >30 s: %.1f s" % (g["next"], g["gap"]))
    P("## Between shots (same card, prev execution_success -> next execution_start), n=%d" % len(gaps))
    P("")
    keys = ["gap", "poll_move_json", "poll_move_est", "json_to_next_py_start", "py_exit", "bash_loop",
            "py_start_to_ffprobe", "ffprobe",
            "copy_graph_post", "queue_to_start", "client_start_to_post", "gpu_util"]
    P("| part | mean s | min | max | n |")
    P("|---|---|---|---|---|")
    for k in keys:
        xs = [g[k] for g in gaps if g.get(k) is not None]
        if xs:
            P("| %s | %.2f | %.2f | %.2f | %d |" % (k, mean(xs), min(xs), max(xs), len(xs)))
    P("")
    span_g = sum(r["span"] for r in comp if r.get("gap_before") and not r["gap_before"].get("paused"))
    cyc = span_g + sum(g["gap"] for g in gaps)
    P("- card cycle = execution span + gap before it (shots that have a previous prompt on the card): gaps %.1f s of "
      "%.1f s = %.2f %% of card time; per shot mean gap %.2f s" % (
          sum(g["gap"] for g in gaps), cyc, 100 * sum(g["gap"] for g in gaps) / cyc if cyc else 0,
          mean([g["gap"] for g in gaps]) or 0))
    P("")
    extra_sections(P, comp, rows, gpu, jr, R, types_seen)
    # gates
    P("## Gates")
    P("")
    res = {}
    devs = [(r["shot"], r["gpu"], (r["sum_nodes"] - r["win_seconds"]) / r["win_seconds"]) for r in comp]
    g1 = all(abs(d) <= 0.05 for _, _, d in devs) and len(comp) > 0
    res["G1_sum_vs_win"] = g1
    P("- G1 sum of nodes vs win.json seconds, every shot within +-5 %%: **%s**; deviations %s" % (
        "PASS" if g1 else "FAIL", ", ".join("%s/g%d %+.2f%%" % (s, g, 100 * d) for s, g, d in devs)))
    devc = [(r["shot"], (r["span"] - r["comfy_exec"]) / r["comfy_exec"]) for r in comp if r.get("comfy_exec")]
    P("- (cross-check) history span vs ComfyUI 'Prompt executed in': %s" % ", ".join(
        "%s %+.2f%%" % (s, 100 * d) for s, d in devc))
    xd = [(r["shot"], r["xcheck_dec_block"]) for r in comp if r.get("xcheck_dec_block")]
    P("- (independent, journal vs ws) decode block = 'Requested to load VideoAutoencoder' -> 'Model IFNet prepared' "
      "vs ws VAEDecodeTiled.start -> FrameInterpolate.start: %s" % ", ".join(
          "%s %.2f/%.2f s (%+.2f)" % (s, j, w, j - w) for s, (j, w) in xd))
    xk = [r["xcheck_ks_start"] for r in comp if r.get("xcheck_ks_start") is not None]
    if xk:
        P("- (independent) first 'SeedVR2 prepared' line after ws KSampler start: mean %.2f s (%.2f..%.2f), n=%d" % (
            mean(xk), min(xk), max(xk), len(xk)))
    enc = agg.get("VAEEncodeTiled", {}).get("per_frame")
    dec = agg.get("VAEDecodeTiled", {}).get("per_frame")
    g2e = enc is not None and abs(enc - KNOWN_ENC) / KNOWN_ENC <= 0.15
    g2d = dec is not None and abs(dec - KNOWN_DEC) / KNOWN_DEC <= 0.15
    res["G2_vae_enc"], res["G2_vae_dec"] = g2e, g2d
    pe = [n["dur"] / r["frames"] for r in comp for n in r["nodes"] if n["type"] == "VAEEncodeTiled" and n["dur"]]
    pd = [n["dur"] / r["frames"] for r in comp for n in r["nodes"] if n["type"] == "VAEDecodeTiled" and n["dur"]]
    P("- G2 VAEEncodeTiled per window frame %s s vs %.2f +-15 %%: **%s** (per shot %s..%s)" % (
        f1(enc, 3), KNOWN_ENC, "PASS" if g2e else "FAIL", f1(min(pe) if pe else None, 3),
        f1(max(pe) if pe else None, 3)))
    P("- G2 VAEDecodeTiled per window frame %s s vs %.2f +-15 %%: **%s** (per shot %s..%s)" % (
        f1(dec, 3), KNOWN_DEC, "PASS" if g2d else "FAIL", f1(min(pd) if pd else None, 3),
        f1(max(pd) if pd else None, 3)))
    cnt = {}
    for r in comp:
        cnt[r["gpu"]] = cnt.get(r["gpu"], 0) + 1
    res["G0_5_shots_per_card"] = all(cnt.get(g, 0) >= 5 for g in (0, 1))
    P("- complete shots per card: %s (need >= 5 each): **%s**" % (cnt, "PASS" if res["G0_5_shots_per_card"]
                                                                   else "FAIL"))
    P("")
    # decision inputs
    sv = agg.get("SaveVideo", {}).get("share")
    cv = agg.get("CreateVideo", {}).get("share")
    P("## Decision inputs")
    P("")
    P("- SaveVideo (ProRes 4444 encode) share of shot: %s %% (+ CreateVideo %s %%) -> S2 threshold 8 %%" % (
        f1(100 * sv if sv is not None else None, 1), f1(100 * cv if cv is not None else None, 2)))
    P("- DiT share: KSampler node %.1f %%, pure steps %.1f %% -> D2 threshold 20 %%" % (
        100 * ks_tot / tot_win, 100 * sit_tot / tot_win))
    lim = [(t, agg[t]) for t in types_seen if agg[t].get("pcap") is not None and agg[t]["pcap_n"] >= 5]
    if lim:
        P("- power-limited nodes (sw_power_cap flag in >= 50 %% of their 1 s samples): %s; share of shot time spent in "
          "those nodes %.1f %%; not limited (< 50 %%): %s" % (
              ", ".join("%s %.0f %% (%.0f W, %.0f MHz)" % (t, 100 * v["pcap"], v["pw"] or 0, v["sm"] or 0)
                        for t, v in lim if v["pcap"] >= 0.5) or "none",
              100 * sum(v["share"] for t, v in lim if v["pcap"] >= 0.5),
              ", ".join("%s %.0f %%" % (t, 100 * v["pcap"]) for t, v in lim if v["pcap"] < 0.5) or "none"))
        allk = [(n.get("gpu_pcap"), n.get("gpu_pcap_n")) for r in comp for n in r["nodes"] if n.get("gpu_pcap") is not None]
        kn = sum(c for _, c in allk)
        if kn:
            P("- power cap over all node time (samples pooled): %.1f %% of %d samples" % (
                100 * sum(v * c for v, c in allk) / kn, kn))
    else:
        P("- power-cap flag not in this raw dir (listener v1): see the raw2_ table")
    if pm_all:
        lag = mean(pm_all)
        eps = max(0.0, lag - 1.5)              # non-poll part (move + json + GET) if the 3 s poll phase is uniform
        save = lag - (0.25 + eps)
        P("- S1.1 (poll 3 s -> 0.5 s): measured client lag after execution_success (win.json mtime - "
          "execution_success) mean %.2f s (n=%d, %.2f..%.2f); uniform-phase model: non-poll part %.2f s, lag with "
          "0.5 s poll ~%.2f s -> saving ~%.2f s per shot = %.2f %% of mean shot (%.1f s)" % (
              lag, len(pm_all), min(pm_all), max(pm_all), eps, 0.25 + eps, save,
              100 * save / (tot_win / len(comp)), tot_win / len(comp)))
    json.dump({"rows": rows, "agg": {k: {kk: vv for kk, vv in v.items() if kk != "fit"} for k, v in agg.items()},
               "gates": res, "tag": a.tag}, open(os.path.join(W, "p0_result_%s.json" % a.tag), "w"), default=str)
    txt = "\n".join(L) + "\n"
    open(os.path.join(W, "p0_table_%s.md" % a.tag), "w", encoding="utf-8").write(txt)
    print(txt)
    print("GATES", json.dumps(res))


if __name__ == "__main__":
    main()
