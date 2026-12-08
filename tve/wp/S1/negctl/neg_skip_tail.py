"""EP01 4K path, step 1 (server): SeedVR2 x2 (1280x720 -> 2560x1440) on the edit window only, then RIFE x3, ProRes @60.
usage: sr4k.py GPU MODEL(3b|7b) TILE(1024|full) shot1 [shot2 ...]
Window = edit_plan.json [a, b): MARGIN source frames before a (clamped at 0); after b the fewest frames (0..3) that make
the window 4n+1 frames long (clamped at the master end), see window(). The chosen window is written to
/data/ep01/sr4k/NNN/win.json so the local 4K cut can trim exactly the planned frames.
Skips a shot when sr.mov exists and its win.json window still holds the current plan with the full head, from the same
master, model and DiT chunk setting (see up_to_date(); re-plan outside the old window -> redo).
Does not unload models on the worker (Wan may still run on the same ComfyUI).
Env: SR4K_CHUNK (DiT temporal chunk), SR4K_TAIL (4n1 | N = former fixed N-frame tail), SR4K_MASTER (sync | async),
SR4K_ROOT, SR4K_FREE, bench only: SR4K_SHIFT, SR4K_LEN.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.environ.get("SR4K_ROOT", "/data/ep01/sr4k")

MARGIN = 4
CHUNK = os.environ.get("SR4K_CHUNK", "auto")  # SeedVR2 DiT temporal chunk: auto (node law) or F[/OV]
MIN_CHUNK = 5  # latent frames: from 5 on the DiT time window (ceil(min(t,30)/4)) covers 2 latent frames
# S1.2 (PERF-PROGRAM 2026-12-08): window tail. "4n1" = fewest frames after the plan that make the window 4n+1 long;
# a number = the former fixed tail (4 = before 2026-12-08), used by the A/B gate.
TAIL = os.environ.get("SR4K_TAIL") or "4n1"
# S1.4: master writer. sync = SaveVideo ProRes 4444 inside the graph (as before); async = node Cmp50ProResAsync (S2)
# encodes in the background of the ComfyUI process and leaves PATH + PATH.done.json. Per card switch without touching
# the caller: file /home/lmserver/mf1207/sr4k_master.gN with the word "async" (the env var wins when set).
MASTER_SWITCH = "/home/lmserver/mf1207/sr4k_master.g%d"
ASYNC_STALL = 300      # s: no done marker and PATH.part has not grown for this long -> the encoder is gone
ASYNC_TIMEOUT = 1800   # s: hard limit for one async master after its graph finished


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


def window(a, b, nb, tail=TAIL):
    """Source window [s0, s1) for the planned frames [a, b) of a master with nb frames.
    Head: MARGIN frames (clamped at 0) - warm-up for the causal VAE. Tail (S1.2): the least e in 0..3 with
    (b + e - s0) = 4n+1, so SeedVR2Preprocess has nothing to pad (nodes_seedvr.cut_videos fills a window up to 4n+1
    with copies of its last frame); at the master end the window is clamped to nb and the node pads as before (the
    padded length is the same for any s1 in [b, nb] there). tail=N: the former fixed tail of N frames, clamped."""
    s0 = max(0, a - MARGIN)
    if tail != "4n1":
        return s0, min(nb, b + int(tail))
    return s0, min(nb, b + (s0 + 1 - b) % 4)


def up_to_date(old, win, exact):
    """S1.2: a finished shot (old win.json) stays valid while its window still holds the current plan with the full
    head (old s0 <= new s0 = max(0, a - MARGIN), b <= old s1), made from the same master, model and DiT chunk setting.
    final_cut_4k.py accepts such windows (trims [3(a-s0), 3(b-1-s0)+1) and checks plan inside master), so shots made
    with the former 4-frame tail are not redone. exact=True (bench: SR4K_SHIFT / SR4K_LEN): same window, as before."""
    if old.get("master_mtime") != win["master_mtime"] or old.get("model") != win["model"] \
            or old.get("chunk", "auto") != win["chunk"]:
        return False
    if exact:
        return old.get("src") == win["src"]
    src = old.get("src")
    if not (isinstance(src, list) and len(src) == 2):
        return False
    a, b = win["plan"]
    return src[0] <= win["src"][0] and src[0] <= a and b - 1 <= src[1]


def master_mode(gpu):
    mode = os.environ.get("SR4K_MASTER")
    if not mode:
        try:
            mode = open(MASTER_SWITCH % gpu).read().split()[0]
        except (OSError, IndexError):
            mode = "sync"
    if mode not in ("sync", "async"):
        raise SystemExit("SR4K_MASTER must be sync or async, got %r" % mode)
    return mode


def count_frames(path):
    return int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets",
                                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path]).strip())


def finish(p):
    """Hand a finished master over: move it into the shot dir, then win.json (written last, the SKIP marker)."""
    shutil.move(p["src_file"], p["d"] + "/sr.mov")
    p["win"]["seconds"] = round(time.time() - p["t0"], 1)
    json.dump(p["win"], open(p["d"] + "/win.json", "w"))
    s0, s1 = p["win"]["src"]
    print("SR4K %s %s tile=%s src[%d,%d) %d frames in %.0fs%s" % (p["key"], p["model"], p["tile"], s0, s1, s1 - s0,
                                                                   p["win"]["seconds"], p.get("note", "")), flush=True)


def finish_async(p):
    """S1.4: wait for the done marker the S2 node writes LAST (after PATH.part -> PATH), never for the file itself
    (ERR-143814); require rc 0 and the expected frame count in the marker and again by ffprobe on the file."""
    path = p["path"]
    done, part = path + ".done.json", path + ".part"
    size_last, t_change = None, time.time()
    while not os.path.exists(done):
        time.sleep(0.5)
        size = os.path.getsize(part) if os.path.exists(part) else -1
        if size != size_last:
            size_last, t_change = size, time.time()
        elif time.time() - t_change > ASYNC_STALL:
            raise RuntimeError("async master %s: no %s and %s unchanged for %d s (encoder gone - worker restarted?)"
                               % (p["key"], os.path.basename(done), os.path.basename(part), ASYNC_STALL))
        if time.time() - p["t_graph"] > ASYNC_TIMEOUT:
            raise RuntimeError("async master %s: no done marker %d s after the graph" % (p["key"], ASYNC_TIMEOUT))
    info = None
    for _ in range(20):  # the marker should be renamed into place whole; still tolerate a half-written one
        try:
            info = json.load(open(done))
            break
        except ValueError:
            time.sleep(0.25)
    if not isinstance(info, dict):
        raise RuntimeError("async master %s: unreadable done marker %s" % (p["key"], done))
    if info.get("rc") != 0 or info.get("frames") != p["expect"]:
        raise RuntimeError("async master %s failed: %s (expected rc 0, %d frames)" % (p["key"], info, p["expect"]))
    if not os.path.exists(path):
        raise RuntimeError("async master %s: done marker without %s" % (p["key"], path))
    nf = count_frames(path)
    if nf != p["expect"]:
        raise RuntimeError("async master %s: ffprobe %d frames, expected %d" % (p["key"], nf, p["expect"]))
    p["src_file"] = path
    p["note"] = " (async encode %.1fs)" % float(info.get("seconds", -1))
    finish(p)
    os.remove(done)


class AsyncJob(threading.Thread):
    """At most one async master pending per sr4k.py call: it is finished while the next shot's graph runs."""

    def __init__(self, p):
        super().__init__(name="sr4k-async-%s" % p["key"])
        self.p, self.error = p, None

    def run(self):
        try:
            finish_async(self.p)
        except Exception as e:  # noqa: BLE001
            self.error = "%s: %s" % (type(e).__name__, e)
            print("SR4K_ASYNC_FAIL %s %s" % (self.p["key"], self.error), flush=True)


def main():
    spec = importlib.util.spec_from_file_location("cv", "/data/studio-video/bin/cmp50_video.py")
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    if os.environ.get("SR4K_FREE") != "1":
        cv.free_worker = lambda srv: None  # keep Wan loaded unless asked
    plan = json.load(open("/data/ep01/edit_plan.json", encoding="utf-8"))
    gpu, model, tile = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    mode = master_mode(gpu)
    exact = bool(os.environ.get("SR4K_SHIFT") or os.environ.get("SR4K_LEN"))
    pending = None
    try:
        for s in sys.argv[4:]:
            n = int(s)
            key = "%03d" % n
            m = "/data/ep01/wan/%s/master.mov" % key
            if not os.path.exists(m) or key not in plan:
                print("SKIP %s no master/plan" % key, flush=True)
                continue
            nb = count_frames(m)
            a, b = plan[key]
            s0, s1 = window(a, b, nb)
            if os.environ.get("SR4K_SHIFT"):  # bench: shift the window so ComfyUI cannot reuse cached node outputs
                s0 += int(os.environ["SR4K_SHIFT"])
            if os.environ.get("SR4K_LEN"):  # bench: first LEN frames of the window only
                s1 = min(s1, s0 + int(os.environ["SR4K_LEN"]))
            win = {"plan": [a, b], "src": [s0, s1], "model": model, "tile": tile, "master_mtime": os.path.getmtime(m),
                   "chunk": CHUNK, "tail": TAIL}
            d = os.path.join(ROOT, key)
            wj = d + "/win.json"
            if os.path.exists(d + "/sr.mov") and os.path.exists(wj) and up_to_date(json.load(open(wj)), win, exact):
                print("SKIP %s up to date" % key, flush=True)
                continue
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
            p = {"key": key, "d": d, "win": win, "model": model, "tile": tile, "t0": time.time(),
                 "expect": 3 * (s1 - s0 - 1) + 1}
            if mode == "async":
                out_dir = os.path.join(cv.COMFY_OUT % gpu, "ep01sr")
                os.makedirs(out_dir, exist_ok=True)
                # a fresh name per run: a marker left by an earlier failed run can never be taken for this one
                p["path"] = os.path.join(out_dir, "%s_sr%s_g%d_%d.mov" % (key, model, gpu, int(p["t0"] * 1000)))
                win["master"] = "async"
                g.add("Cmp50ProResAsync", images=img, fps=60.0, path=p["path"])
            else:
                cv.add_master(g, img, None, 60, "ep01sr/%s_sr%s_g%d" % (key, model, gpu))
            files, _ = cv.run_graph(gpu, g.nodes)
            p["t_graph"] = time.time()
            try:
                os.remove(os.path.join(cv.COMFY_IN, name))
            except OSError:
                pass
            if mode == "async":
                prev, pending = pending, AsyncJob(p)
                if prev is not None:
                    prev.join()
                pending.start()
                if prev is not None and prev.error:
                    raise SystemExit("async master %s failed: %s" % (prev.p["key"], prev.error))
                continue
            src = [f for f in files if "_sr" in os.path.basename(f) and f.lower().endswith(".mov")]
            if not src:
                raise SystemExit("no sr master in %s" % files)
            p["src_file"] = src[0]
            finish(p)
    finally:
        if pending is not None:
            pending.join()
    if pending is not None and pending.error:
        raise SystemExit("async master %s failed: %s" % (pending.p["key"], pending.error))
    print("SR4K_DONE")


if __name__ == "__main__":
    main()
