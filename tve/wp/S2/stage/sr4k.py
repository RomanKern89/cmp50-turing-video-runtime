"""EP01 4K path, step 1 (server): SeedVR2 x2 (1280x720 -> 2560x1440) on the edit window only, then RIFE x3, ProRes @60.
usage: sr4k.py GPU MODEL(3b|7b) TILE(1024|full) shot1 [shot2 ...]
Window = edit_plan.json [a, b): MARGIN source frames before a (clamped at 0); after b the former fixed 4-frame tail or
(S1.2, switch "4n1") the fewest frames 0..3 that make the window 4n+1 long (clamped at the master end), see window().
The chosen window is written to /data/ep01/sr4k/NNN/win.json so the local 4K cut can trim exactly the planned frames.
Skips a shot when sr.mov exists and its win.json window still holds the current plan with the full head, from the same
master, model and DiT chunk setting (see up_to_date(); re-plan outside the old window -> redo), and when an S2
finalizer still works on the shot ("in progress").
Does not unload models on the worker (Wan may still run on the same ComfyUI).

Switches (read per shot call, so they act from the next shot on; the environment variable wins over the file):
  SR4K_MASTER / M/sr4k_master.gN   sync (default): CreateVideo + SaveVideo ProRes in the graph, as before 2026-12-08;
                                   async (S1.4 + S2): node Cmp50ProResRaw dumps the quantized frames to /dev/shm and
                                   returns; this script starts the finalizer unit sr4kfin-* (systemd-run, not a child
                                   of ComfyUI) and exits; the finalizer encodes with the stock encoder, checks the
                                   frame count, moves sr.mov into place and writes win.json LAST. Failure: marker
                                   NNN/ENCODE_FAILED, raw file kept. sr4k.py's exit code then says nothing about the
                                   encode: check the run with verify_masters.py.
  SR4K_TAIL / M/sr4k_tail          4 (default, the former tail) | 4n1 (S1.2) | N (fixed N-frame tail)
Other env: SR4K_CHUNK (DiT temporal chunk), SR4K_ROOT, SR4K_FREE, SR4K_RAW_DIR, SR4K_RAW_MAX_BYTES, SR4K_WAIT_MAX,
SR4K_COMFY_ROOT, bench only: SR4K_SHIFT, SR4K_LEN, SR4K_PLAN_A.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.environ.get("SR4K_ROOT", "/data/ep01/sr4k")
M_DIR = "/home/lmserver/mf1207"

MARGIN = 4
CHUNK = os.environ.get("SR4K_CHUNK", "auto")  # SeedVR2 DiT temporal chunk: auto (node law) or F[/OV]
MIN_CHUNK = 5  # latent frames: from 5 on the DiT time window (ceil(min(t,30)/4)) covers 2 latent frames
RAW_DIR = os.environ.get("SR4K_RAW_DIR", "/dev/shm/cmp50sr")
# S2 back-pressure (lead 2026-12-08): before a shot wait while the raw dumps on /dev/shm exceed RAW_MAX bytes (both
# cards together) or /dev/shm has less free space than 2 dumps of this shot; give up (this shot in sync mode) when no
# finalizer is active (waiting cannot help) or after WAIT_MAX s.
RAW_MAX = int(os.environ.get("SR4K_RAW_MAX_BYTES", str(12 * 10 ** 9)))
WAIT_MAX = int(os.environ.get("SR4K_WAIT_MAX", "1200"))
VENV_PY = "/data/ai-venv-cu130/bin/python"


def node_chunks(tl, c, ov):
    """Latent chunk sizes exactly as SeedVR2TemporalChunk cuts them (fixed size c, step c-ov, remainder last)."""
    ov = min(ov, c - 1)
    sizes, start = [], 0
    while True:
        end = min(start + c, tl)
        sizes.append(end - start)
        if end >= tl:
            return sizes
        start += c - ov


def even_chunks(n_frames, f0, ov):
    """Per-shot chunking, lead decision 2026-12-08 (PERF-PROGRAM 4.1): n = latent frames after SeedVR2Preprocess pads
    the window to 4n+1; n <= 8 -> one chunk; otherwise simulate the node's cut for F in (f0, f0+4, f0-4, f0+8)
    (= 21, 25, 17, 29) with overlap ov and take the first whose shortest chunk is >= MIN_CHUNK latent frames; if none,
    the F with the longest shortest chunk (logged). Memory measured for F 21 and 29 at 1440p.
    Returns (frames_per_chunk, overlap, latent sizes)."""
    tl = -(-(n_frames - 1) // 4) + 1
    cands = [f0, f0 + 4, f0 - 4, f0 + 8]
    if tl <= (max(cands) - 1) // 4 + 1:
        return 4 * (tl - 1) + 1, 0, [tl]
    best = None
    for f in cands:
        sizes = node_chunks(tl, (f - 1) // 4 + 1, ov)
        if min(sizes) >= MIN_CHUNK:
            return f, ov, sizes
        if best is None or min(sizes) > min(best[2]):
            best = (f, ov, sizes)
    print("CHUNKS WARNING %d frames: no F gives chunks >= %d latent, using F=%d %s" % (n_frames, MIN_CHUNK, best[0],
                                                                                        best[2]), flush=True)
    return best


def switch(env, path, default, allowed):
    v = os.environ.get(env)
    if not v:
        try:
            v = open(path).read().split()[0]
        except (OSError, IndexError):
            v = default
    if not allowed(v):
        raise SystemExit("%s / %s: bad value %r" % (env, path, v))
    return v


def tail_mode():
    return switch("SR4K_TAIL", M_DIR + "/sr4k_tail", "4", lambda v: v == "4n1" or (v.isdigit() and int(v) <= 16))


def master_mode(gpu):
    return switch("SR4K_MASTER", M_DIR + "/sr4k_master.g%d" % gpu, "sync", lambda v: v in ("sync", "async"))


def window(a, b, nb, tail):
    """Source window [s0, s1) for the planned frames [a, b) of a master with nb frames.
    Head: MARGIN frames (clamped at 0) - warm-up for the causal VAE. Tail "4n1" (S1.2): the least e in 0..3 with
    (b + e - s0) = 4n+1, so SeedVR2Preprocess has nothing to pad (nodes_seedvr.cut_videos fills a window up to 4n+1
    with copies of its last frame); at the master end the window is clamped to nb and the node pads as before (the
    padded length is the same for any s1 in [b, nb] there). tail=N: fixed tail of N frames, clamped (4 = before S1.2)."""
    s0 = max(0, a - MARGIN)
    if tail != "4n1":
        return s0, min(nb, b + int(tail))
    return s0, min(nb, b + (s0 + 1 - b) % 4)


def up_to_date(old, win, exact):
    """S1.2: a finished shot (old win.json) stays valid while its window still holds the current plan with the full
    head (old s0 <= new s0 = max(0, a - MARGIN), b <= old s1), made from the same master, model and DiT chunk setting.
    final_cut_4k.py accepts such windows (trims [3(a-s0), 3(b-1-s0)+1) and checks plan inside master), so shots made
    with the former 4-frame tail are not redone. exact=True (bench: SR4K_SHIFT / SR4K_LEN / SR4K_PLAN_A): same window."""
    if old.get("master_mtime") != win["master_mtime"] or old.get("model") != win["model"] \
            or old.get("chunk", "auto") != win["chunk"]:
        return False
    if exact:
        return old.get("src") == win["src"]
    src = old.get("src")
    if not (isinstance(src, list) and len(src) == 2):
        return False
    a, b = win["plan"]
    return src[0] <= win["src"][0] and src[0] <= a and b <= src[1]


def probe(path):
    """(frames, width, height) of a video: packets counted (no decode) + stream size."""
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                   "-show_entries", "stream=nb_read_packets,width,height", "-of", "json", path])
    s = json.loads(out)["streams"][0]
    return int(s["nb_read_packets"]), int(s["width"]), int(s["height"])


def load_pa(gpu):
    """The S2 module (job state, launch) from the ComfyUI tree of this worker; None if it is not installed."""
    root = os.environ.get("SR4K_COMFY_ROOT") or ("/opt/ai/ComfyUI-dev" if gpu == 2 else "/opt/ai/ComfyUI")
    p = os.path.join(root, "custom_nodes", "cmp50_turing", "prores_async.py")
    if not os.path.exists(p):
        return None
    spec = importlib.util.spec_from_file_location("cmp50_prores_async", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def node_registered(gpu):
    try:
        info = json.loads(urllib.request.urlopen("http://127.0.0.1:%d/object_info/Cmp50ProResRaw" % (8188 + gpu),
                                                 timeout=10).read())
        return "Cmp50ProResRaw" in info
    except Exception:  # noqa: BLE001
        return False


def clean_failed(key, d, pa):
    """Before re-rendering a shot whose async master failed: drop its marker, job file and raw dump (only files
    inside RAW_DIR are removed)."""
    for name in ("ENCODE_FAILED", "finalize.json"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            j = pa.read_json(p) or {}
            job = j.get("job") if name == "ENCODE_FAILED" else j
            for r in ((job or {}).get("raw"), (job or {}).get("raw_json")):
                if r and os.path.dirname(os.path.realpath(r)) == os.path.realpath(RAW_DIR) and pa.remove(r):
                    print("SR4K_CLEAN %s removed old raw %s" % (key, r), flush=True)
            pa.remove(p)
    if pa.remove(os.path.join(d, "sr.mov.part")):   # left by a hard-killed finalizer
        print("SR4K_CLEAN %s removed sr.mov.part" % key, flush=True)


def async_state(key, d, pa):
    """None when the shot may be rendered; else the reason it is in progress. Marks hard-killed finalizers failed."""
    state, job, detail = pa.job_state(d)
    if state == "active":
        return "finalizer active (%s)" % detail
    if state == "dead":
        pa.mark_failed(d, "finalizer gone without a result: " + detail, job)
        state, detail = "failed", "finalizer gone without a result"
    if state == "failed":
        print("SR4K_WARN %s ENCODE_FAILED (%s): rendering again" % (key, detail), flush=True)
        clean_failed(key, d, pa)
    return None


def wait_for_shm(key, need, pa):
    """S2 back-pressure. Returns None to go on in async mode, or the reason to render this shot in sync mode."""
    t0, said = time.time(), False
    while True:
        used, free = pa.raw_usage(RAW_DIR)
        if used <= RAW_MAX and free >= 2 * need:
            if said:
                print("SR4K_WAIT_END %s after %.0fs: raw %.1f GB, /dev/shm free %.1f GB" % (key, time.time() - t0,
                                                                                          used / 1e9, free / 1e9),
                      flush=True)
            return None
        units = pa.active_units()
        why = "raw %.1f GB (max %.1f), /dev/shm free %.1f GB (need 2 x %.1f)" % (used / 1e9, RAW_MAX / 1e9, free / 1e9,
                                                                               need / 1e9)
        if not units:
            return why + ", no active finalizer"
        if time.time() - t0 > WAIT_MAX:
            return why + ", waited %ds" % WAIT_MAX
        if not said:
            print("SR4K_WAIT %s %s, finalizers %s" % (key, why, " ".join(units)), flush=True)
            said = True
        time.sleep(2)


def start_finalizer(p, side, pa):
    """Write the job, drop the stale win.json, start the finalizer unit (inline run if systemd-run fails)."""
    key, d = p["key"], p["d"]
    unit = "%s%s-g%d-%d" % (pa.UNIT_PREFIX, key, p["gpu"], int(time.time() * 1000))
    job = {"version": 1, "key": key, "gpu": p["gpu"], "raw": side["raw"], "raw_json": p["base"] + ".json",
           "out": d + "/sr.mov", "expect_frames": p["expect"], "done_json": {"path": d + "/win.json", "data": p["win"]},
           "unit": unit, "launched_utc": pa.utc(), "launched_ts": time.time(), "comfy_root": side["comfy_root"],
           "finalizer": side["finalizer"], "python": side["python"]}
    pa.remove(os.path.join(d, "ENCODE_FAILED"))
    job_p = os.path.join(d, pa.JOB_NAME)
    pa.write_json_atomic(job_p, job)
    if pa.remove(d + "/win.json"):   # a stale pair (re-plan): the shot reads "not done" until the finalizer is through
        print("SR4K %s: stale win.json removed, sr.mov is replaced by the finalizer" % key, flush=True)
    try:
        pa.launch(job_p, unit, side["python"], side["finalizer"])
        return unit
    except Exception as e:  # noqa: BLE001
        print("SR4K_ASYNC_INLINE %s: %s -> finalizing in this process" % (key, e), flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        rc = subprocess.run([side["python"], "-B", side["finalizer"], "finalize", job_p], env=env).returncode
        if rc != 0:
            raise SystemExit("async master %s: inline finalizer rc=%d (see %s/ENCODE_FAILED)" % (key, rc, d))
        return "inline"


def main():
    spec = importlib.util.spec_from_file_location("cv", "/data/studio-video/bin/cmp50_video.py")
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    if os.environ.get("SR4K_FREE") != "1":
        cv.free_worker = lambda srv: None  # keep Wan loaded unless asked
    plan = json.load(open("/data/ep01/edit_plan.json", encoding="utf-8"))
    gpu, model, tile = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    tail = tail_mode()
    mode = master_mode(gpu)
    exact = bool(os.environ.get("SR4K_SHIFT") or os.environ.get("SR4K_LEN") or os.environ.get("SR4K_PLAN_A"))
    pa = load_pa(gpu) if mode == "async" else None
    if mode == "async" and pa is None:
        print("SR4K_ASYNC_FALLBACK all: prores_async.py not installed in the worker tree -> sync", flush=True)
        mode = "sync"
    if mode == "async" and not node_registered(gpu):
        print("SR4K_ASYNC_FALLBACK all: worker :%d has no Cmp50ProResRaw (not restarted?) -> sync" % (8188 + gpu),
              flush=True)
        mode = "sync"
    for s in sys.argv[4:]:
        n = int(s)
        key = "%03d" % n
        m = "/data/ep01/wan/%s/master.mov" % key
        if not os.path.exists(m) or key not in plan:
            print("SKIP %s no master/plan" % key, flush=True)
            continue
        nb, mw, mh = probe(m)
        a, b = plan[key]
        if os.environ.get("SR4K_PLAN_A"):  # bench (S1.2 gate): later plan start, real plan end -> short window, real tail
            a = int(os.environ["SR4K_PLAN_A"])
        s0, s1 = window(a, b, nb, tail)
        if os.environ.get("SR4K_SHIFT"):  # bench: shift the window so ComfyUI cannot reuse cached node outputs
            s0 += int(os.environ["SR4K_SHIFT"])
        if os.environ.get("SR4K_LEN"):  # bench: first LEN frames of the window only
            s1 = min(s1, s0 + int(os.environ["SR4K_LEN"]))
        win = {"plan": [a, b], "src": [s0, s1], "model": model, "tile": tile, "master_mtime": os.path.getmtime(m),
               "chunk": CHUNK, "tail": tail}
        d = os.path.join(ROOT, key)
        wj = d + "/win.json"
        markers = [x for x in ("finalize.json", "finalize.lock", "ENCODE_FAILED") if os.path.exists(os.path.join(d, x))]
        if markers:   # an async master of this shot exists or existed (also checked in sync mode)
            pa_s = pa or load_pa(gpu)
            if pa_s is None:
                raise SystemExit("shot %s has S2 files %s but prores_async.py is not installed" % (key, markers))
            busy = async_state(key, d, pa_s)
            if busy:
                print("SKIP %s in progress: %s" % (key, busy), flush=True)
                continue
        if os.path.exists(d + "/sr.mov") and os.path.exists(wj) and up_to_date(json.load(open(wj)), win, exact):
            print("SKIP %s up to date" % key, flush=True)
            continue
        expect = 3 * (s1 - s0 - 1) + 1
        shot_mode = mode
        if shot_mode == "async":
            why = wait_for_shm(key, expect * (2 * mw) * (2 * mh) * 6, pa)
            if why:
                print("SR4K_ASYNC_FALLBACK %s sync: %s" % (key, why), flush=True)
                shot_mode = "sync"
        win["master"] = shot_mode
        os.makedirs(d, exist_ok=True)
        os.makedirs(os.path.join(cv.COMFY_IN, "cmp50v"), exist_ok=True)
        name = "cmp50v/ep01s_%s_g%d.mov" % (key, gpu)
        shutil.copy2(m, os.path.join(cv.COMFY_IN, name))
        g = cv.G()
        vid = g.add("LoadVideo", file=name)
        comp = g.add("GetVideoComponents", video=cv.G.out(vid))
        cut = g.add("ImageFromBatch", image=cv.G.out(comp, 0), batch_index=s0, length=s1 - s0)
        up = cv.add_upscale(g, cv.G.out(cut), model, 7, cv.vae_tile_px(tile, 1280, 720))
        if CHUNK != "auto":  # SR4K_CHUNK=F[/OV]: manual DiT chunk (4n+1 pixel frames), OV latent frames crossfaded
            f, ov = (CHUNK.split("/") + ["0"])[:2]
            fpc, ovl, sizes = even_chunks(s1 - s0, int(f), int(ov))
            nodes = [x for x in g.nodes.values() if x["class_type"] == "SeedVR2TemporalChunk"]
            if len(nodes) != 1:
                raise SystemExit("expected one SeedVR2TemporalChunk node, found %d" % len(nodes))
            nodes[0]["inputs"].update({"chunking_mode": "manual", "chunking_mode.frames_per_chunk": fpc,
                                       "temporal_overlap": ovl})
            win["chunks"] = {"frames_per_chunk": fpc, "overlap": ovl, "latent_sizes": sizes}
            print("CHUNKS %s window %d -> frames_per_chunk %d overlap %d latent chunks %s" % (
                key, s1 - s0, fpc, ovl, sizes), flush=True)
        img = cv.add_interp(g, up, 3)
        t0 = time.time()
        p = {"key": key, "d": d, "gpu": gpu, "win": win, "expect": expect}
        if shot_mode == "async":
            os.makedirs(RAW_DIR, exist_ok=True)
            p["base"] = os.path.join(RAW_DIR, "ep01_%s_g%d_%d" % (key, gpu, int(t0 * 1000)))
            g.add("Cmp50ProResRaw", images=img, fps=60.0, path=p["base"])
        else:
            cv.add_master(g, img, None, 60, "ep01sr/%s_sr%s_g%d" % (key, model, gpu))
        files, gsec = cv.run_graph(gpu, g.nodes)
        win["graph_seconds"] = round(gsec, 1)
        try:
            os.remove(os.path.join(cv.COMFY_IN, name))
        except OSError:
            pass
        if shot_mode == "async":
            side = pa.read_json(p["base"] + ".json")
            size = os.path.getsize(p["base"] + ".rgb48") if os.path.exists(p["base"] + ".rgb48") else -1
            if not isinstance(side, dict) or side.get("frames") != expect or size != expect * side.get("frame_bytes", 0):
                for x in (".rgb48", ".json"):
                    pa.remove(p["base"] + x)
                raise SystemExit("async dump of %s invalid: sidecar %s, raw %d bytes, expected %d frames" % (
                    key, None if side is None else {k: side.get(k) for k in ("frames", "frame_bytes")}, size, expect))
            win["seconds"] = round(time.time() - t0, 1)
            unit = start_finalizer(p, side, pa)
            print("SR4K %s %s tile=%s src[%d,%d) %d frames in %.0fs (graph %.1fs), master async: dump %d frames "
                  "%.1fs (%.3f s/frame), finalizer %s" % (key, model, tile, s0, s1, s1 - s0, win["seconds"], gsec,
                                                         side["frames"], side["dump_seconds"],
                                                         side["dump_s_per_frame"], unit), flush=True)
            continue
        src = [f for f in files if "_sr" in os.path.basename(f) and f.lower().endswith(".mov")]
        if not src:
            raise SystemExit("no sr master in %s" % files)
        shutil.move(src[0], d + "/sr.mov")
        win["seconds"] = round(time.time() - t0, 1)
        json.dump(win, open(wj, "w"))
        print("SR4K %s %s tile=%s src[%d,%d) %d frames in %.0fs" % (key, model, tile, s0, s1, s1 - s0, win["seconds"]),
              flush=True)
    print("SR4K_DONE")


if __name__ == "__main__":
    main()
