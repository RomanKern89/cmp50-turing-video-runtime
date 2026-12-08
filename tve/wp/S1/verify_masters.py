#!/usr/bin/env python3
"""verify_masters.py - after (or during) an SR 4K run: is every shot's master really complete? (S1.4/S2, 2026-12-08)

With async masters (S2) the exit code of sr4k.py and the "ok" lines of prod4k.log no longer prove that sr.mov is
there: the finalizer unit finishes later and may fail. This script checks the files themselves, independently of the
SKIP code in sr4k.py:
  per shot  sr.mov and win.json present; win.json window covers the current plan with the full head
            (src0 <= max(0, a-4), src0 <= a, b <= src1) and comes from the current Wan master (mtime), model, chunk;
            ffprobe packet count of sr.mov == 3 * (src1 - src0 - 1) + 1; stream = prores 4444 2560x1440 @60, BT.709 /
            IEC 61966-2-1 tags; no ENCODE_FAILED, no finalize.json, no held finalize.lock.
  globally  no active sr4kfin-* unit; no raw dump left in the raw dir.
usage (root): verify_masters.py [--shots 1,2,3 | --lists FILE[,FILE]] [--root DIR] [--plan FILE] [--wan DIR]
              [--model 7b] [--chunk VALUE|@FILE] [--raw-dir DIR] [--comfy-root DIR] [--wait SEC]
              [--mark-dead] [--refinalize]
  default shots: the prod4k lists (M/prod4k_g0.txt, M/prod4k_g1.txt); chunk: @M/prod4k_chunk.txt.
  --wait SEC    first wait (<= SEC) until no sr4kfin-* unit is active.
  --mark-dead   write ENCODE_FAILED for a job whose finalizer died without a result (else only reported).
  --refinalize  restart the finalizer for failed/dead shots whose raw dump is intact (then use --wait to see it).
Exit 0 = every shot complete and nothing pending; 1 = problems (listed); 2 = usage.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

M = "/home/lmserver/mf1207"
EXPECT_STREAM = {"codec_name": "prores", "profile": "4444", "width": 2560, "height": 1440, "r_frame_rate": "60/1",
                 "color_space": "bt709", "color_transfer": "iec61966-2-1", "color_primaries": "bt709"}


def load_pa(root):
    p = os.path.join(root, "custom_nodes", "cmp50_turing", "prores_async.py")
    if not os.path.exists(p):
        return None
    spec = importlib.util.spec_from_file_location("cmp50_prores_async_v", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ffprobe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=codec_name,profile,width,height,r_frame_rate,color_space,color_transfer,"
                          "color_primaries,nb_read_packets", "-of", "json", path], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    try:
        return json.loads(out.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return None


def read_chunk(v):
    if v.startswith("@"):
        try:
            return open(v[1:]).read().strip() or "auto"
        except OSError:
            return "auto"
    return v


def shot_list(a):
    if a.shots:
        return ["%03d" % int(x) for x in a.shots.replace(" ", ",").split(",") if x.strip()]
    keys = []
    for f in a.lists.split(","):
        for w in open(f).read().split():
            k = "%03d" % int(w)
            if k not in keys:
                keys.append(k)
    return keys


def check_shot(key, a, plan, chunk, pa):
    d = os.path.join(a.root, key)
    probs = []
    if pa is not None:
        state, job, detail = pa.job_state(d)
        if state == "dead" and a.mark_dead:
            pa.mark_failed(d, "finalizer gone without a result (verify_masters --mark-dead): " + detail, job)
            state, detail = "failed", "marked: " + detail
        if state != "none":
            probs.append("async master %s: %s" % (state, detail))
    else:
        for x in ("finalize.json", "ENCODE_FAILED"):
            if os.path.exists(os.path.join(d, x)):
                probs.append("%s present (prores_async.py not found to read its state)" % x)
    mov, wj = os.path.join(d, "sr.mov"), os.path.join(d, "win.json")
    if os.path.exists(mov + ".part"):
        probs.append("partial sr.mov.part left (hard-killed finalizer?)")
    if not os.path.exists(mov) or os.path.getsize(mov) == 0:
        probs.append("no sr.mov")
    try:
        win = json.load(open(wj))
    except (OSError, ValueError):
        win = None
        probs.append("no/unreadable win.json")
    if key not in plan:
        probs.append("shot not in the plan")
    if win is not None and key in plan:
        a0, b0 = plan[key]
        src = win.get("src")
        if not (isinstance(src, list) and len(src) == 2):
            probs.append("win.json without src")
        else:
            s0, s1 = src
            if not (s0 <= max(0, a0 - 4) and s0 <= a0 and b0 <= s1):
                probs.append("window %s does not cover plan [%d,%d) with the 4-frame head" % (src, a0, b0))
            m = os.path.join(a.wan, key, "master.mov")
            if not os.path.exists(m) or win.get("master_mtime") != os.path.getmtime(m):
                probs.append("made from another Wan master (mtime %s)" % win.get("master_mtime"))
            if win.get("model") != a.model:
                probs.append("model %s != %s" % (win.get("model"), a.model))
            if win.get("chunk", "auto") != chunk:
                probs.append("chunk %s != %s" % (win.get("chunk", "auto"), chunk))
            if os.path.exists(mov) and os.path.getsize(mov) > 0:
                st = ffprobe(mov)
                if st is None:
                    probs.append("ffprobe cannot read sr.mov")
                else:
                    exp = 3 * (s1 - s0 - 1) + 1
                    got = int(st.get("nb_read_packets") or -1)
                    if got != exp:
                        probs.append("sr.mov has %d frames, window %s needs %d" % (got, src, exp))
                    for k, v in EXPECT_STREAM.items():
                        if str(st.get(k)) != str(v):
                            probs.append("stream %s=%s, expected %s" % (k, st.get(k), v))
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", default="")
    ap.add_argument("--lists", default=M + "/prod4k_g0.txt," + M + "/prod4k_g1.txt")
    ap.add_argument("--root", default=os.environ.get("SR4K_ROOT", "/data/ep01/sr4k"))
    ap.add_argument("--plan", default="/data/ep01/edit_plan.json")
    ap.add_argument("--wan", default="/data/ep01/wan")
    ap.add_argument("--model", default="7b")
    ap.add_argument("--chunk", default="@" + M + "/prod4k_chunk.txt")
    ap.add_argument("--raw-dir", default="/dev/shm/cmp50sr")
    ap.add_argument("--comfy-root", default="/opt/ai/ComfyUI")
    ap.add_argument("--wait", type=int, default=0)
    ap.add_argument("--mark-dead", action="store_true")
    ap.add_argument("--refinalize", action="store_true")
    ap.add_argument("--no-global", action="store_true",
                    help="only the listed shots: no global unit/raw-dir checks, --wait waits for these shots only "
                         "(for a check DURING a run, e.g. the first shot after D1)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pa = load_pa(a.comfy_root)
    plan = json.load(open(a.plan, encoding="utf-8"))
    chunk = read_chunk(a.chunk)
    keys = shot_list(a)
    if a.refinalize:
        if pa is None:
            print("REFINALIZE impossible: prores_async.py not found under %s" % a.comfy_root)
            return 1
        for key in keys:
            d = os.path.join(a.root, key)
            state, job, detail = pa.job_state(d)
            if state not in ("failed", "dead") or not job:
                continue
            side = pa.read_json(job.get("raw_json", ""))
            raw = job.get("raw", "")
            ok = isinstance(side, dict) and os.path.exists(raw) and \
                os.path.getsize(raw) == int(side.get("frames", 0)) * int(side.get("frame_bytes", 0)) and \
                int(side.get("frames", -1)) == int(job.get("expect_frames", -2))
            if not ok:
                print("REFINALIZE %s skipped: raw dump not intact (%s)" % (key, raw))
                continue
            job["unit"] = "%s%s-re-%d" % (pa.UNIT_PREFIX, key, int(time.time() * 1000))
            job["launched_ts"], job["launched_utc"] = time.time(), pa.utc()
            jp = os.path.join(d, pa.JOB_NAME)
            pa.remove(os.path.join(d, pa.FAILED_NAME))   # first: a marker next to a job means that job failed
            pa.write_json_atomic(jp, job)
            pa.launch(jp, job["unit"], job["python"], job["finalizer"])
            print("REFINALIZE %s started %s" % (key, job["unit"]))
    if a.wait and pa is not None:
        t0 = time.time()
        while True:
            if a.no_global:
                u = [k for k in keys if pa.job_state(os.path.join(a.root, k))[0] == "active"]
            else:
                u = pa.active_units()
            if not u or time.time() - t0 > a.wait:
                break
            time.sleep(2)
        print("WAIT %.0fs, %s still active: %s" % (time.time() - t0, "shots" if a.no_global else "finalizer units", u))
    problems = 0
    for key in keys:
        probs = check_shot(key, a, plan, chunk, pa)
        for p in probs:
            print("SHOT %s: %s" % (key, p))
        problems += bool(probs)
    glob = []
    if a.no_global:
        pass
    elif pa is not None:
        u = pa.active_units()
        if u is None:
            glob.append("systemctl did not answer (finalizer units unknown)")
        elif u:
            glob.append("active finalizer units: %s" % " ".join(u))
    if os.path.isdir(a.raw_dir) and not a.no_global:
        left = sorted(e.name for e in os.scandir(a.raw_dir) if e.is_file())
        if left:
            glob.append("raw dir %s not empty: %s" % (a.raw_dir, " ".join(left[:20])))
    for g in glob:
        print("GLOBAL: %s" % g)
    ok = problems == 0 and not glob
    print("VERIFY %s: %d shots, %d with problems, %d global problems (root %s, chunk %s, model %s)" % (
        "PASS" if ok else "FAIL", len(keys), problems, len(glob), a.root, chunk, a.model))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
