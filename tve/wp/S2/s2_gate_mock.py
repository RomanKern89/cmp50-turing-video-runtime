# -*- coding: utf-8 -*-
"""CPU self-test of the S2 gate tooling (no GPU, no ComfyUI): s2_verdict.py on mock gate dirs built from the CPU-suite
masters (real19_stock.mov = stock SaveVideo encode, root/real19/sr.mov = finalizer output of the same 19 frames), and
s2_gate.sh preflight/refusals.
  POS   all renders good -> S2_GATE PASS
  NEG   C2 with one frame replaced (18/19 equal), C graph barely faster, restart without a live finalizer,
        N shifted by one frame -> EQ_C2, TIME_C, RESTART, PSNR_N must FAIL (and the rest PASS)
  GATE  preflight on a mock dev tree: install gives the reviewed __init__.py (097f3855), restore gives the base back;
        preflight on the real dev tree is refused; a real run outside a gpuwin window is refused before any install.
usage (root): python3 s2_gate_mock.py WORKDIR     last line: S2_MOCK PASS|FAIL k/n"""
import json
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
S2 = "/data/ep01/ops4k/S2"
CPU2 = S2 + "/cpu2"
STOCK = CPU2 + "/real19_stock.mov"
FINAL = CPU2 + "/root/real19/sr.mov"
RAND6 = CPU2 + "/rand6_stock.mov"
VENV = "/data/ai-venv-cu130/bin/python"
RES = []


def check(name, ok, detail=""):
    RES.append(bool(ok))
    print("MOCK %-58s %s  %s" % (name, "PASS" if ok else "FAIL", str(detail)[:400]), flush=True)


def ff(*args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y"] + list(args), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("ffmpeg failed: %s %s" % (args, r.stderr[-400:]))


def hist(pid, t0, ex, nodes):
    g = {str(i + 1): {"class_type": ct, "inputs": {}} for i, (ct, _) in enumerate(nodes)}
    return {pid: {"prompt": [0, pid, g, {}, []], "status": {"status_str": "success", "completed": True, "messages": [
        ["execution_start", {"timestamp": int(t0 * 1000)}], ["execution_success", {"timestamp": int((t0 + ex) * 1000)}]]}}}


def events(pid, t0, nodes):
    out, t = [], t0
    for i, (ct, dur) in enumerate(nodes):
        nid = str(i + 1)
        out.append({"t": t, "port": 8190, "type": "progress_state", "data": {"prompt_id": pid, "nodes": {
            nid: {"state": "running", "node_id": nid}}}})
        t += dur
        out.append({"t": t, "port": 8190, "type": "progress_state", "data": {"prompt_id": pid, "nodes": {
            nid: {"state": "finished", "node_id": nid}}}})
    return out


def build(g, neg, parts):
    if os.path.exists(g):
        shutil.rmtree(g)
    os.makedirs(g + "/prof")
    plan = [1, 5]
    json.dump({"card": 0, "shot": "040", "plan": plan, "plan_a": 1, "chunk": "21/1", "limit": 675,
               "node": S2 + "/node/prores_async.py", "node_md5": "mock0000", "sr4k": S2 + "/../S1/sr4k.py",
               "sr4k_md5": "mock0000", "ts": "mock", "dev": "/nonexistent", "raw_dir": "/dev/shm/cmp50sr",
               "port": 8190}, open(g + "/meta.json", "w"))
    open(g + "/gate_checks.tsv", "w").write("G_PRE\tPASS\tmock\nG_INSTALL\tPASS\tmock\nG_NODE\tPASS\tmock\n")
    t = 1.8e9
    rows, ev = [], []
    spec = {
        "A": ("sync", [0, 7], STOCK, 100.0, [("KSampler", 60.0), ("CreateVideo", 0.5), ("SaveVideo", 20.0)]),
        "C": ("async", [0, 7], FINAL, 95.0 if neg else 79.0, [("KSampler", 60.0), ("Cmp50ProResRaw", 1.0)]),
        "C2": ("async", [0, 7], parts["c2neg"] if neg else FINAL, 81.0, [("KSampler", 60.0), ("Cmp50ProResRaw", 1.0)]),
        "N": ("async", [0, 5], parts["nneg"] if neg else parts["n13"], 70.0, [("KSampler", 55.0), ("Cmp50ProResRaw", 1.0)]),
    }
    hn = {}
    for tag, (mode, src, mov, ex, nodes) in spec.items():
        d = "%s/%s/040" % (g, tag)
        os.makedirs(d)
        shutil.copy(mov, d + "/sr.mov")
        w = {"plan": plan, "src": src, "model": "7b", "tile": "1024", "master": mode, "graph_seconds": ex + 0.4,
             "tail": "4n1" if tag == "N" else "4"}
        if mode == "async":
            w.update({"encode_seconds": 30.0, "dump_seconds": 1.0, "finalized_utc": "2027-01-15T08:00:40Z"})
        json.dump(w, open(d + "/win.json", "w"))
        pid = "pid-" + tag
        h = hist(pid, t, ex, nodes)
        if tag == "N":
            h.update(hn)   # no restart between C2 and N: the history holds both, the latest is N's
        if tag == "C2":
            hn = h
        json.dump(h, open("%s/hist_%s.json" % (g, tag), "w"))
        ev += events(pid, t, nodes)
        rows.append("%s\t0\t%.3f\t%.3f" % (tag, t, t + ex + 1))
        t += ex + 30
    with open(g + "/prof/ws_events.jsonl", "w") as f:
        for e in ev:
            f.write(json.dumps(e) + "\n")
    open(g + "/renders.tsv", "w").write("\n".join(rows) + "\n")
    open(g + "/restart.txt", "w").write("unit=sr4kfin-040-g2-1 before_stop=%s after_stop=%s after_start=inactive "
                                        "start_rc=0\n" % (("inactive", "inactive") if neg else ("active", "active")))


def verdict(g):
    r = subprocess.run([VENV, "-B", S2 + "/s2_verdict.py", g, "--wait-max", "5"], capture_output=True, text=True,
                       timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    out = r.stdout + r.stderr
    open(g + "/verdict.log", "w").write(out)
    st = {}
    for ln in out.splitlines():
        p = ln.split()
        if len(p) >= 3 and p[0] == "CHECK":
            st[p[1]] = p[2]
    last = [ln for ln in out.splitlines() if ln.startswith("S2_GATE")]
    return r.returncode, st, (last[-1] if last else out[-600:])


def main():
    w = sys.argv[1]
    os.makedirs(w, exist_ok=True)
    parts = {"n13": w + "/n13.mov", "nneg": w + "/nneg.mov", "c2neg": w + "/c2neg.mov"}
    ff("-i", STOCK, "-map", "0:v", "-c", "copy", "-frames:v", "13", parts["n13"])
    ff("-i", STOCK, "-map", "0:v", "-vf", "select=gte(n\\,1)", "-fps_mode", "passthrough", "-frames:v", "13",
       "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuv444p10le", parts["nneg"])
    ff("-i", STOCK, "-map", "0:v", "-c", "copy", "-frames:v", "18", w + "/p1.mov")
    ff("-i", RAND6, "-map", "0:v", "-c", "copy", "-frames:v", "1", w + "/p2.mov")
    open(w + "/cat.txt", "w").write("file '%s/p1.mov'\nfile '%s/p2.mov'\n" % (w, w))
    ff("-f", "concat", "-safe", "0", "-i", w + "/cat.txt", "-map", "0:v", "-c", "copy", parts["c2neg"])

    gp = w + "/gate_pos"
    build(gp, False, parts)
    rc, st, last = verdict(gp)
    check("POS verdict: all checks PASS, rc 0", rc == 0 and last.startswith("S2_GATE PASS") and st and
          all(v == "PASS" for v in st.values()), "%s rc=%d %s" % (last, rc, st))
    for name in ("R_A", "R_C", "R_C2", "R_N", "EQ_C", "EQ_C2", "TAGS_C", "RESTART", "TIME_C", "SLOW_C2", "W_N",
                 "PSNR_N", "CLEAN"):
        check("POS check %s ran" % name, st.get(name) == "PASS", st.get(name))
    pl = open(gp + "/verdict.log").read()
    check("POS S1.2 last-three PNGs written (1:1 view)", all(os.path.exists("%s/s12_last3/%s_%d.png" % (gp, t, i))
                                                             for t in ("A", "N") for i in (1, 2, 3)),
          sorted(os.listdir(gp + "/s12_last3")) if os.path.isdir(gp + "/s12_last3") else "none")
    check("POS TIME_C numbers (saved 21.0 s, expected 19.5 s)", "saved 21.0s" in pl and "expected 19.5s" in pl,
          [ln for ln in pl.splitlines() if "TIME_C" in ln][:1])

    gn = w + "/gate_neg"
    build(gn, True, parts)
    rc, st, last = verdict(gn)
    nl = open(gn + "/verdict.log").read()
    check("NEG verdict FAIL, rc 1", rc == 1 and last.startswith("S2_GATE FAIL"), last)
    check("NEG EQ_C2 FAIL with 18/19 equal, first differing frame 18",
          st.get("EQ_C2") == "FAIL" and "identical 18/19" in nl and "first differing frame 18" in nl,
          [ln for ln in nl.splitlines() if "EQ_C2" in ln][:1])
    check("NEG TIME_C FAIL (C only 5 s faster)", st.get("TIME_C") == "FAIL", st.get("TIME_C"))
    check("NEG RESTART FAIL (finalizer not active at the restart)", st.get("RESTART") == "FAIL", st.get("RESTART"))
    check("NEG PSNR_N FAIL (window shifted by one frame)", st.get("PSNR_N") == "FAIL",
          [ln for ln in nl.splitlines() if "PSNR_N" in ln][:1])
    check("NEG the unchanged parts still PASS (R_A, R_C, EQ_C, TAGS_C, R_C2, W_N, CLEAN)",
          all(st.get(k) == "PASS" for k in ("R_A", "R_C", "EQ_C", "TAGS_C", "R_C2", "W_N", "CLEAN")),
          {k: st.get(k) for k in ("R_A", "R_C", "EQ_C", "TAGS_C", "R_C2", "W_N", "CLEAN")})

    # ---- s2_gate.sh preflight / refusals
    mock = w + "/mockdev"
    if os.path.exists(mock):
        shutil.rmtree(mock)
    ct = mock + "/custom_nodes/cmp50_turing"
    shutil.copytree("/opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing", ct)
    base = subprocess.run(["md5sum", ct + "/__init__.py"], capture_output=True, text=True).stdout[:32]
    r = subprocess.run(["bash", S2 + "/s2_gate.sh", "0"], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, S2_GATE_PREFLIGHT="1", S2_GATE_DEV=mock))
    out = r.stdout + r.stderr
    after = subprocess.run(["md5sum", ct + "/__init__.py"], capture_output=True, text=True).stdout[:32]
    check("GATE preflight on a mock dev tree: install = 097f3855, restore = base, no prores_async.py left",
          r.returncode == 0 and "G_INSTALL PASS mock install: __init__.py 097f3855b4ac61b3249f04a016ec6d5d" in out
          and "G_RESTORE PASS" in out and after == base and not os.path.exists(ct + "/prores_async.py"),
          "rc=%d base %s after %s | %s" % (r.returncode, base[:8], after[:8],
                                          " / ".join(ln for ln in out.splitlines() if "CHECK" in ln)))
    r = subprocess.run(["bash", S2 + "/s2_gate.sh", "0"], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, S2_GATE_PREFLIGHT="1"))
    out = r.stdout + r.stderr
    check("GATE NEG preflight on the real dev tree refused", r.returncode != 0 and "needs S2_GATE_DEV" in out,
          [ln for ln in out.splitlines() if "CHECK" in ln][-1:])
    real = "/opt/ai/ComfyUI-dev/custom_nodes/cmp50_turing"
    before = subprocess.run(["md5sum", real + "/__init__.py"], capture_output=True, text=True).stdout[:32]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUWIN_")}
    r = subprocess.run(["bash", S2 + "/s2_gate.sh", "0"], capture_output=True, text=True, timeout=120, env=env)
    out = r.stdout + r.stderr
    after = subprocess.run(["md5sum", real + "/__init__.py"], capture_output=True, text=True).stdout[:32]
    check("GATE NEG real run outside a gpuwin window refused, dev tree untouched",
          r.returncode != 0 and "not inside a gpuwin window" in out and before == after and
          not os.path.exists(real + "/prores_async.py") and "G_INSTALL" not in out,
          "rc=%d %s | dev __init__ %s -> %s" % (r.returncode, [ln for ln in out.splitlines() if "CHECK" in ln][-1:],
                                               before[:8], after[:8]))
    print("S2_MOCK %s %d/%d" % ("PASS" if all(RES) else "FAIL", sum(RES), len(RES)))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
