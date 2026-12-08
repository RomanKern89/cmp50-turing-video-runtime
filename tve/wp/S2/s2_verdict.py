# -*- coding: utf-8 -*-
"""s2_verdict.py GATE_DIR [--wait-max SEC] - verdict of s2_gate.sh (CPU only, no torch, no CUDA).

Reads GATE_DIR/{meta.json, gate_checks.tsv, renders.tsv, restart.txt, hist_<tag>.json, prof/ws_events.jsonl} and the
renders GATE_DIR/<tag>/<shot>/{sr.mov, win.json} for tag A (stock SaveVideo), C, C2 (async node + finalizer), N (S1.2).
Waits for the finalizers of C/C2/N (job_state of the staged node module) up to --wait-max seconds, then checks:
  S2  R_A, R_C, R_C2   master present, frames = 3 x (L - 1) + 1, mode as asked (win.json), no markers
      EQ_C, EQ_C2      decoded frames identical to A (ffmpeg framemd5 of every frame, native pix_fmt) - FULL equality
      TAGS_C           stream fields identical to A (codec, profile, tag, size, pix_fmt, colour tags, rate, bits)
      RESTART          dev restarted right after C's graph returned while C's finalizer unit was active; C still good
      TIME_C           graph time A - C >= 0.8 x (SaveVideo+CreateVideo of A - Cmp50ProResRaw of C), per-node times
                       from the ws listener (progress_state) and node types from /history; P0 share 16.2 % printed
      SLOW_C2          C2 (started next to C's finalizer) graph time <= 1.05 x C
      CLEAN            no active sr4kfin unit of this gate, no raw file of this gate left in /dev/shm/cmp50sr
  S1.2 R_N             window length 4n+1, tail >= plan end, same head as A, frames = 3 x (L - 1) + 1
      PSNR_N           A (old window) vs N (new window) on the saved frames (plan range): min PSNR >= 45 dB
                       (decoded yuv444p12le, peak 4095); last three saved frames of both written as PNG for 1:1 viewing
Prints CHECK lines, a per-package summary and the last line "S2_GATE PASS|FAIL k/n"; exit 0 only on PASS of all
checks that ran (S1.2 not run -> reported as NOT RUN, does not fail S2)."""
import argparse
import calendar
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
assert "torch" not in sys.modules

P0_SHARE = 0.162
FIELDS = ("codec_name", "profile", "codec_tag_string", "width", "height", "pix_fmt", "color_space", "color_transfer",
          "color_primaries", "color_range", "r_frame_rate", "bits_per_raw_sample", "field_order")
CHECKS = []


def check(name, ok, detail):
    CHECKS.append((name, bool(ok), str(detail)))
    print("CHECK %-9s %s  %s" % (name, "PASS" if ok else "FAIL", str(detail)[:600]), flush=True)


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def ffprobe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_streams",
                        "-show_format", "-of", "json", path], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None
    d = json.loads(r.stdout)
    st = (d.get("streams") or [{}])[0]
    st["_format_tags"] = sorted(((d.get("format") or {}).get("tags") or {}).keys())
    return st


def framemd5(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "8", "-i", path, "-map", "0:v:0",
                        "-f", "framemd5", "-"], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        return None
    return [ln.split(",")[-1].strip() for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]


def raw_frames(path, w, h, idx_lo, idx_hi):
    """Yield (index, uint16 array) of decoded yuv444p12le frames idx_lo..idx_hi (inclusive)."""
    import numpy as np
    fb = w * h * 3 * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-threads", "8", "-i", path, "-map", "0:v:0",
                          "-f", "rawvideo", "-pix_fmt", "yuv444p12le", "-"], stdout=subprocess.PIPE)
    buf = bytearray(fb)
    i = 0
    try:
        while i <= idx_hi:
            mv, got = memoryview(buf), 0
            while got < fb:
                n = p.stdout.readinto(mv[got:])
                if not n:
                    return
                got += n
            if i >= idx_lo:
                yield i, np.frombuffer(bytes(buf), dtype="<u2")
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def psnr(a, b):
    import numpy as np
    d = a.astype(np.int32) - b.astype(np.int32)
    mse = float(np.mean(d.astype(np.float64) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(4095.0 ** 2 / mse)


def node_times(gdir, tag):
    """(exec_seconds or None, {class_type: seconds}) of the render's prompt: history of the dev process saved right
    after the render + progress_state transitions of the ws listener (first running -> first finished per node)."""
    h = jload(os.path.join(gdir, "hist_%s.json" % tag), {}) or {}
    best, pid = -1, None
    for k, v in h.items():
        ms = {m[0]: m[1].get("timestamp") for m in (v.get("status") or {}).get("messages", []) if len(m) == 2}
        ts = ms.get("execution_start") or 0
        if ts > best:
            best, pid = ts, k
    if pid is None:
        return None, {}, None
    v = h[pid]
    ms = {m[0]: m[1].get("timestamp") for m in (v.get("status") or {}).get("messages", []) if len(m) == 2}
    ex = None
    if ms.get("execution_start") and ms.get("execution_success"):
        ex = (ms["execution_success"] - ms["execution_start"]) / 1000.0
    graph = v.get("prompt", [None, None, {}])[2] or {}
    types = {str(k): x.get("class_type") for k, x in graph.items()}
    run, fin = {}, {}
    ev = os.path.join(gdir, "prof", "ws_events.jsonl")
    if os.path.exists(ev):
        with open(ev, encoding="utf-8") as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                if e.get("type") != "progress_state":
                    continue
                d = e.get("data") or {}
                if d.get("prompt_id") != pid:
                    continue
                for nid, st in (d.get("nodes") or {}).items():
                    s = (st or {}).get("state")
                    if s == "running" and nid not in run:
                        run[nid] = e["t"]
                    elif s == "finished" and nid not in fin:
                        fin[nid] = e["t"]
    per = {}
    for nid, t in fin.items():
        if nid in run:
            ct = types.get(str(nid), "?%s" % nid)
            per[ct] = per.get(ct, 0.0) + (t - run[nid])
    return ex, per, pid


def gate_checks(G):
    try:
        with open(os.path.join(G, "gate_checks.tsv"), encoding="utf-8") as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 3 and p[0] != "G_RESTORE":
                    check(p[0], p[1] == "PASS", p[2])
    except OSError:
        check("G_CHECKS", False, "no gate_checks.tsv")


def short_verdict(G, meta, pa, wait_max):
    """Short gate (user 19:25Z): one async render C of a finished prod shot, same window -> decoded frames must be
    identical to the PROD master (stock SaveVideo); negative controls on the same data must fail."""
    shot = meta["shot"]
    d = os.path.join(G, "C", shot)
    pd = os.path.join(meta["prod_root"], shot)
    gate_checks(G)
    rr = {}
    try:
        for ln in open(os.path.join(G, "renders.tsv"), encoding="utf-8"):
            p = ln.rstrip("\n").split("\t")
            if len(p) == 4:
                rr[p[0]] = p[1]
    except OSError:
        pass
    t_end = time.time() + wait_max
    st = pa.job_state(d)
    while st[0] == "active" and time.time() < t_end:
        time.sleep(2)
        st = pa.job_state(d)
    print("finalizer C: %s %s" % (st[0], st[2]), flush=True)
    w, pw = jload(os.path.join(d, "win.json")), jload(os.path.join(pd, "win.json"))
    mov, pmov = os.path.join(d, "sr.mov"), os.path.join(pd, "sr.mov")
    pr = ffprobe(mov) if os.path.exists(mov) else None
    pp = ffprobe(pmov) if os.path.exists(pmov) else None
    exp = 3 * (w["src"][1] - w["src"][0] - 1) + 1 if w else None
    n = int(pr.get("nb_read_packets") or -1) if pr else None
    why = []
    if rr.get("C") != "0":
        why.append("sr4k.py rc %s" % rr.get("C"))
    if st[0] != "none":
        why.append("job_state %s %s" % (st[0], st[2]))
    if not w or w.get("master") != "async":
        why.append("win.json %s" % (w and w.get("master")))
    if n != exp:
        why.append("frames %s != %s" % (n, exp))
    if os.path.exists(mov + ".part"):
        why.append("sr.mov.part left")
    check("R_C", not why, "%s; src %s frames %s/%s graph %ss encode %ss dump %ss (%ss/frame)" % (
        "; ".join(why) or "ok", w and w.get("src"), n, exp, w and w.get("graph_seconds"), w and w.get("encode_seconds"),
        w and w.get("dump_seconds"), w and w.get("dump_s_per_frame")))
    check("W_PROD", bool(w and pw) and w["src"] == pw["src"] and w.get("model") == pw.get("model") and
          w.get("chunk", "auto") == pw.get("chunk", "auto"),
          "C src %s chunk %s, prod src %s chunk %s" % (w and w.get("src"), w and w.get("chunk"), pw and pw.get("src"),
                                                    pw and pw.get("chunk")))
    mc = framemd5(mov) if pr else None
    mp = framemd5(pmov) if pp else None
    if mc is None or mp is None:
        check("EQ_PROD", False, "framemd5 failed (C %s, prod %s)" % (mc is not None, mp is not None))
    else:
        same = sum(1 for x, y in zip(mc, mp) if x == y)
        first = next((i for i, (x, y) in enumerate(zip(mc, mp)) if x != y), None)
        check("EQ_PROD", len(mc) == len(mp) > 0 and same == len(mc),
              "decoded frames identical to the prod master %d/%d (C %d, prod %d), first differing %s" % (
                  same, max(len(mc), len(mp)), len(mc), len(mp), first))
        sh = sum(1 for x, y in zip(mc[1:], mp[:-1]) if x == y)
        check("NEG_SHIFT", len(mc) > 1 and sh < len(mc) - 1,
              "same comparison with a one-frame offset must differ: %d/%d equal" % (sh, len(mc) - 1))
    if pr and exp:
        cut = os.path.join(G, "neg_drop.mov")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", mov, "-map", "0:v", "-c", "copy",
                        "-frames:v", str(exp - 1), cut], timeout=120)
        pc = ffprobe(cut) if os.path.exists(cut) else None
        nc = int(pc.get("nb_read_packets") or -1) if pc else -1
        try:
            os.remove(cut)
        except OSError:
            pass
        check("NEG_DROP", 0 < nc != exp, "master with one frame dropped: %d frames vs expected %d -> refused" % (nc, exp))
    if pr and pp:
        fa = {k: pp.get(k) for k in FIELDS}
        fc = {k: pr.get(k) for k in FIELDS}
        diff = {k: (fa[k], fc[k]) for k in FIELDS if fa[k] != fc[k]}
        check("TAGS_P", not diff and pp["_format_tags"] == pr["_format_tags"],
              "stream fields %s; tag keys prod %s C %s%s" % (fc, pp["_format_tags"], pr["_format_tags"],
                                                           ("; DIFF %s" % diff) if diff else ""))
    rs = {}
    try:
        for kv in open(os.path.join(G, "restart.txt"), encoding="utf-8").read().split():
            k, _, v = kv.partition("=")
            rs[k] = v
    except OSError:
        pass
    c_ok = next((ok for n_, ok, _ in CHECKS if n_ == "R_C"), False)
    check("RESTART", rs.get("before_stop") in ("active", "activating") and
          rs.get("after_stop") in ("active", "activating") and rs.get("start_rc") == "0" and c_ok,
          "finalizer %s: before stop %s, after stop %s, after start %s; dev start rc %s; master %s" % (
              rs.get("unit"), rs.get("before_stop"), rs.get("after_stop"), rs.get("after_start"), rs.get("start_rc"),
              "good" if c_ok else "BAD"))
    ex, per, _ = node_times(G, "C")
    if w and pw:
        fr = w["src"][1] - w["src"][0]
        print("INFO time: C graph %s s (server exec %s s, dump node %.1f s); prod shot %s s with SaveVideo; P0 SaveVideo "
              "0.740 s/source frame x %d = %.0f s expected saving" % (
                  w.get("graph_seconds"), None if ex is None else round(ex, 1), per.get("Cmp50ProResRaw", 0.0),
                  pw.get("seconds"), fr, 0.740 * fr), flush=True)
    units = []
    try:
        r = subprocess.run(["systemctl", "list-units", "--all", "--plain", "--no-legend", "sr4kfin-%s-g2-*" % shot],
                           capture_output=True, text=True, timeout=30)
        units = [ln.split()[0] for ln in r.stdout.splitlines()
                 if len(ln.split()) >= 3 and ln.split()[2] in ("active", "activating", "deactivating")]
    except (OSError, subprocess.SubprocessError):
        pass
    raw_dir = meta.get("raw_dir", "/dev/shm/cmp50sr")
    left = sorted(x for x in (os.listdir(raw_dir) if os.path.isdir(raw_dir) else []) if x.startswith("ep01_%s_g2_" % shot))
    check("CLEAN", not units and not left, "active finalizer units %s, raw files left %s" % (units, left))
    need = {"R_C", "W_PROD", "EQ_PROD", "NEG_SHIFT", "NEG_DROP", "TAGS_P", "RESTART", "CLEAN"}
    names = {n_ for n_, _, _ in CHECKS}
    missing = sorted(need - names)
    good = sum(1 for _, ok, _ in CHECKS if ok)
    allok = good == len(CHECKS) and not missing
    if missing:
        print("checks that did not run: %s" % missing)
    print("S2_GATE %s %d/%d (short: shot %s vs prod master)" % ("PASS" if allok else "FAIL", good, len(CHECKS), shot),
          flush=True)
    return 0 if allok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gdir")
    ap.add_argument("--wait-max", type=float, default=240)
    ap.add_argument("--min-psnr", type=float, default=45.0)
    a = ap.parse_args()
    G = a.gdir
    meta = jload(os.path.join(G, "meta.json"))
    if not meta:
        print("S2_GATE FAIL 0/1 (no meta.json in %s)" % G)
        return 1
    shot = meta["shot"]
    pa_b = meta["plan"][1]
    spec = importlib.util.spec_from_file_location("pa_v", meta["node"])
    pa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pa)
    print("VERDICT %s mode %s shot %s plan %s gate plan start %d chunk %s node %s sr4k %s" % (
        G, meta.get("mode", "full"), shot, meta["plan"], meta["plan_a"], meta["chunk"], meta["node_md5"][:8],
        meta["sr4k_md5"][:8]), flush=True)
    if meta.get("mode") == "short":
        return short_verdict(G, meta, pa, a.wait_max)

    # gate-level checks written by s2_gate.sh
    try:
        with open(os.path.join(G, "gate_checks.tsv"), encoding="utf-8") as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 3 and p[0] != "G_RESTORE":
                    check(p[0], p[1] == "PASS", p[2])
    except OSError:
        check("G_CHECKS", False, "no gate_checks.tsv")
    renders = {}
    try:
        with open(os.path.join(G, "renders.tsv"), encoding="utf-8") as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) == 4:
                    renders[p[0]] = {"rc": p[1], "t0": float(p[2]), "t1": float(p[3])}
    except OSError:
        pass
    ran = [t for t in ("A", "C", "C2", "N") if renders.get(t, {}).get("rc") not in (None, "skipped")]
    print("renders: %s" % {t: renders[t]["rc"] for t in renders}, flush=True)

    def d_of(tag):
        return os.path.join(G, tag, shot)

    # wait for the finalizers
    t_end = time.time() + a.wait_max
    for tag in ("C", "C2", "N"):
        if tag not in ran:
            continue
        while True:
            st = pa.job_state(d_of(tag))
            if st[0] != "active" or time.time() > t_end:
                break
            time.sleep(2)
        print("finalizer %s: %s %s" % (tag, st[0], st[2]), flush=True)

    info = {}
    for tag in ran:
        d = d_of(tag)
        w = jload(os.path.join(d, "win.json"))
        mov = os.path.join(d, "sr.mov")
        pr = ffprobe(mov) if os.path.exists(mov) else None
        st = pa.job_state(d)
        info[tag] = {"win": w, "probe": pr, "state": st, "mov": mov}
    want_mode = {"A": "sync", "C": "async", "C2": "async", "N": "async"}
    for tag in ran:
        x = info[tag]
        w, pr, st = x["win"], x["probe"], x["state"]
        ok, why = True, []
        if renders[tag]["rc"] != "0":
            ok = False
            why.append("sr4k.py rc %s" % renders[tag]["rc"])
        if not w:
            ok = False
            why.append("no win.json")
        if pr is None:
            ok = False
            why.append("no readable sr.mov")
        if st[0] != "none":
            ok = False
            why.append("job_state %s %s" % (st[0], st[2]))
        if os.path.exists(x["mov"] + ".part"):
            ok = False
            why.append("sr.mov.part left")
        exp = n = None
        if w and pr is not None:
            s0, s1 = w["src"]
            exp = 3 * (s1 - s0 - 1) + 1
            n = int(pr.get("nb_read_packets") or -1)
            if n != exp:
                ok = False
                why.append("frames %d != 3 x (L - 1) + 1 = %d" % (n, exp))
            if w.get("master") != want_mode[tag]:
                ok = False
                why.append("master %s, asked %s" % (w.get("master"), want_mode[tag]))
        x["exp"] = exp
        check("R_" + tag, ok, "%s; src %s, frames %s/%s, master %s, graph %ss, encode %ss, dump %ss" % (
            "; ".join(why) or "ok", w and w.get("src"), n, exp, w and w.get("master"), w and w.get("graph_seconds"),
            w and w.get("encode_seconds"), w and w.get("dump_seconds")))

    # ------------------------------------------------------------------ S2 equality + tags
    md_a = framemd5(info["A"]["mov"]) if "A" in info and info["A"]["probe"] else None
    for tag in ("C", "C2"):
        if tag not in info or "A" not in info:
            continue
        md_t = framemd5(info[tag]["mov"]) if info[tag]["probe"] else None
        if md_a is None or md_t is None:
            check("EQ_" + tag, False, "framemd5 failed (A %s, %s %s)" % (md_a is not None, tag, md_t is not None))
            continue
        same = sum(1 for x, y in zip(md_a, md_t) if x == y)
        first = next((i for i, (x, y) in enumerate(zip(md_a, md_t)) if x != y), None)
        check("EQ_" + tag, len(md_a) == len(md_t) and same == len(md_a) and len(md_a) > 0,
              "decoded frames identical %d/%d (A %d frames, %s %d frames), first differing frame %s" % (
                  same, max(len(md_a), len(md_t)), len(md_a), tag, len(md_t), first))
    if "A" in info and "C" in info and info["A"]["probe"] and info["C"]["probe"]:
        fa = {k: info["A"]["probe"].get(k) for k in FIELDS}
        fc = {k: info["C"]["probe"].get(k) for k in FIELDS}
        diff = {k: (fa[k], fc[k]) for k in FIELDS if fa[k] != fc[k]}
        tk = (info["A"]["probe"]["_format_tags"], info["C"]["probe"]["_format_tags"])
        check("TAGS_C", not diff and tk[0] == tk[1], "stream fields %s; container tag keys A %s C %s%s" % (
            fa, tk[0], tk[1], ("; DIFF %s" % diff) if diff else ""))

    # ------------------------------------------------------------------ restart right after the graph
    if "C" in info:
        rs = {}
        try:
            for kv in open(os.path.join(G, "restart.txt"), encoding="utf-8").read().split():
                k, _, v = kv.partition("=")
                rs[k] = v
        except OSError:
            pass
        overlap = rs.get("before_stop") in ("active", "activating") and rs.get("after_stop") in ("active", "activating")
        c_ok = next((ok for n_, ok, _ in CHECKS if n_ == "R_C"), False)
        check("RESTART", overlap and c_ok and rs.get("start_rc") == "0",
              "finalizer unit %s: before stop %s, after stop %s, after start %s; dev start rc %s; C master %s" % (
                  rs.get("unit"), rs.get("before_stop"), rs.get("after_stop"), rs.get("after_start"),
                  rs.get("start_rc"), "good" if c_ok else "BAD"))

    # ------------------------------------------------------------------ times
    nt = {t: node_times(G, t) for t in ran}
    for t in ran:
        ex, per, pid = nt[t]
        top = sorted(per.items(), key=lambda kv: -kv[1])[:8]
        print("TIMES %s prompt %s exec %s s, client graph %s s, nodes %s" % (
            t, pid, None if ex is None else round(ex, 1), (info[t]["win"] or {}).get("graph_seconds"),
            ", ".join("%s %.1f" % kv for kv in top)), flush=True)
    if "A" in info and "C" in info:
        exa, pera, _ = nt["A"]
        exc, perc, _ = nt["C"]
        ga = exa if exa is not None else (info["A"]["win"] or {}).get("graph_seconds")
        gc = exc if exc is not None else (info["C"]["win"] or {}).get("graph_seconds")
        save_a = pera.get("SaveVideo", 0.0) + pera.get("CreateVideo", 0.0)
        dump_c = perc.get("Cmp50ProResRaw", 0.0)
        core_a = sum(v for k, v in pera.items() if k not in ("SaveVideo", "CreateVideo"))
        core_c = sum(v for k, v in perc.items() if k != "Cmp50ProResRaw")
        if ga and gc and "SaveVideo" in pera and "Cmp50ProResRaw" in perc:
            exp_s = save_a - dump_c
            act = ga - gc
            check("TIME_C", exp_s > 0 and act >= 0.8 * exp_s,
                  "graph A %.1fs, C %.1fs: saved %.1fs = %.1f %% of A; expected %.1fs (SaveVideo+CreateVideo %.1fs = "
                  "%.1f %% of A, P0 %.1f %%; dump node %.1fs); ratio %.2f (>= 0.80); nodes without the output: A %.1fs "
                  "C %.1fs" % (ga, gc, act, 100 * act / ga, exp_s, save_a, 100 * save_a / ga, 100 * P0_SHARE, dump_c,
                               act / exp_s if exp_s else 0, core_a, core_c))
        else:
            check("TIME_C", False, "not measurable: graph A %s C %s, nodes A %s, nodes C %s" % (
                ga, gc, sorted(pera), sorted(perc)))
    if "C" in info and "C2" in info:
        exc, _, _ = nt["C"]
        exc2, _, _ = nt["C2"]
        gc = exc if exc is not None else (info["C"]["win"] or {}).get("graph_seconds")
        gc2 = exc2 if exc2 is not None else (info["C2"]["win"] or {}).get("graph_seconds")
        wc = info["C"]["win"] or {}
        ov = ""
        try:
            fin_end = calendar.timegm(time.strptime(wc["finalized_utc"], "%Y-%m-%dT%H:%M:%SZ"))
            ov = "; C finalizer ended %.0fs after C2 started (C2 ran %.0fs)" % (
                fin_end - renders["C2"]["t0"], renders["C2"]["t1"] - renders["C2"]["t0"])
        except (KeyError, ValueError, TypeError):
            pass
        if gc and gc2:
            check("SLOW_C2", gc2 <= 1.05 * gc, "graph C %.1fs, C2 %.1fs (%+.1f %%, limit +5 %%)%s" % (
                gc, gc2, 100 * (gc2 / gc - 1), ov))
        else:
            check("SLOW_C2", False, "not measurable: C %s C2 %s" % (gc, gc2))

    # ------------------------------------------------------------------ S1.2
    s12 = "NOT RUN"
    if "N" in info and "A" in info and info["N"]["win"] and info["A"]["win"]:
        wa, wn = info["A"]["win"], info["N"]["win"]
        a0, a1 = wa["src"]
        n0, n1 = wn["src"]
        L = n1 - n0
        okw = n0 == a0 and n1 >= pa_b and n1 <= a1 and L % 4 == 1
        check("W_N", okw, "old window %s (L %d), new window %s (L %d = 4n+1: %s), plan end %d, tail %s" % (
            wa["src"], a1 - a0, wn["src"], L, L % 4 == 1, pa_b, wn.get("tail")))
        pr_a, pr_n = info["A"]["probe"], info["N"]["probe"]
        if pr_a and pr_n and info["N"]["state"][0] == "none":
            w, h = int(pr_a["width"]), int(pr_a["height"])
            lo = 3 * (meta["plan_a"] - a0)
            hi = 3 * (pa_b - 1 - a0)
            vals = {}
            ga = raw_frames(info["A"]["mov"], w, h, lo, hi)
            gn = raw_frames(info["N"]["mov"], w, h, lo, hi)
            for (ia, fa), (in_, fn) in zip(ga, gn):
                vals[ia] = psnr(fa, fn)
            fin = list(vals.values())
            mn = min(fin) if fin else float("nan")
            finite = [v for v in fin if not math.isinf(v)]
            mean = "inf" if fin and not finite else ("%.2f" % (sum(finite) / len(finite)) if finite else "n/a")
            check("PSNR_N", bool(fin) and len(vals) == hi - lo + 1 and mn >= a.min_psnr,
                  "saved frames %d..%d (%d of %d compared): min %.2f dB, mean %s dB, last three %s (>= %.0f dB)" % (
                      lo, hi, len(vals), hi - lo + 1, mn, mean,
                      [round(vals.get(i, float("nan")), 2) for i in (hi - 2, hi - 1, hi)], a.min_psnr))
            png = os.path.join(G, "s12_last3")
            os.makedirs(png, exist_ok=True)
            for tag in ("A", "N"):
                subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", info[tag]["mov"], "-vf",
                                "select=between(n\\,%d\\,%d)" % (hi - 2, hi), "-fps_mode", "passthrough",
                                os.path.join(png, "%s_%%d.png" % tag)], timeout=300)
            print("S1.2 1:1 view: last three saved frames (master %d..%d) -> %s/{A,N}_{1,2,3}.png" % (hi - 2, hi, png))
        else:
            check("PSNR_N", False, "N master not ready: %s" % (info["N"]["state"],))
        s12 = "PASS" if all(ok for n_, ok, _ in CHECKS if n_ in ("R_N", "W_N", "PSNR_N")) else "FAIL"

    # ------------------------------------------------------------------ clean
    units = []
    try:
        r = subprocess.run(["systemctl", "list-units", "--all", "--plain", "--no-legend", "sr4kfin-%s-g2-*" % shot],
                           capture_output=True, text=True, timeout=30)
        for ln in r.stdout.splitlines():
            p = ln.split()
            if len(p) >= 3 and p[2] in ("active", "activating", "deactivating", "reloading"):
                units.append(p[0])
    except (OSError, subprocess.SubprocessError):
        pass
    raw_dir = meta.get("raw_dir", "/dev/shm/cmp50sr")
    left = sorted(x for x in (os.listdir(raw_dir) if os.path.isdir(raw_dir) else [])
                  if x.startswith("ep01_%s_g2_" % shot))
    check("CLEAN", not units and not left, "active finalizer units %s, raw files of this gate left %s" % (units, left))

    s2_names = [n_ for n_, _, _ in CHECKS if n_ not in ("R_N", "W_N", "PSNR_N")]
    s2 = "PASS" if all(ok for n_, ok, _ in CHECKS if n_ in s2_names) else "FAIL"
    need = {"R_A", "R_C", "EQ_C", "TAGS_C", "RESTART", "TIME_C"}
    missing = sorted(need - set(s2_names))
    if missing:
        s2 = "FAIL"
        print("S2 checks that did not run: %s" % missing)
    print("SUMMARY S2 %s (%s); S1.2 %s; C2 %s" % (s2, ", ".join("%s %s" % (n_, "ok" if ok else "FAIL")
                                                                for n_, ok, _ in CHECKS), s12,
                                                  "run" if "C2" in info else "not run"))
    good = sum(1 for _, ok, _ in CHECKS if ok)
    allok = good == len(CHECKS) and not missing
    print("S2_GATE %s %d/%d" % ("PASS" if allok else "FAIL", good, len(CHECKS)), flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
