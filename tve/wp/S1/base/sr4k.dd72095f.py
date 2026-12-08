"""EP01 4K path, step 1 (server): SeedVR2 x2 (1280x720 -> 2560x1440) on the edit window only, then RIFE x3, ProRes @60.
usage: sr4k.py GPU MODEL(3b|7b) TILE(1024|full) shot1 [shot2 ...]
Window = edit_plan.json [a, b) widened by MARGIN source frames each side (clamped); the chosen start frame is written
to /data/ep01/sr4k/NNN/win.json so the local 4K cut can trim exactly the planned window.
Skips a shot when sr.mov exists and win.json matches the current plan window (re-plan -> redo).
Does not unload models on the worker (Wan may still run on the same ComfyUI).
"""
import importlib.util
import json
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
spec = importlib.util.spec_from_file_location("cv", "/data/studio-video/bin/cmp50_video.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
if os.environ.get("SR4K_FREE") != "1":
    cv.free_worker = lambda srv: None  # keep Wan loaded unless asked
ROOT = os.environ.get("SR4K_ROOT", "/data/ep01/sr4k")

MARGIN = 4
CHUNK = os.environ.get("SR4K_CHUNK", "auto")  # SeedVR2 DiT temporal chunk: auto (node law) or F[/OV]
PLAN = json.load(open("/data/ep01/edit_plan.json", encoding="utf-8"))
MIN_CHUNK = 5  # latent frames: from 5 on the DiT time window (ceil(min(t,30)/4)) covers 2 latent frames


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


gpu, model, tile = int(sys.argv[1]), sys.argv[2], sys.argv[3]
for s in sys.argv[4:]:
    n = int(s)
    key = "%03d" % n
    m = "/data/ep01/wan/%s/master.mov" % key
    if not os.path.exists(m) or key not in PLAN:
        print("SKIP %s no master/plan" % key, flush=True)
        continue
    nb = int(cv.subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets",
                                         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", m]).strip())
    a, b = PLAN[key]
    s0, s1 = max(0, a - MARGIN), min(nb, b + MARGIN)
    if os.environ.get("SR4K_SHIFT"):  # bench: shift the window so ComfyUI cannot reuse cached node outputs
        s0 += int(os.environ["SR4K_SHIFT"])
    if os.environ.get("SR4K_LEN"):  # bench: first LEN frames of the window only
        s1 = min(s1, s0 + int(os.environ["SR4K_LEN"]))
    win = {"plan": [a, b], "src": [s0, s1], "model": model, "tile": tile, "master_mtime": os.path.getmtime(m),
           "chunk": CHUNK}
    d = os.path.join(ROOT, key)
    wj = d + "/win.json"
    if os.path.exists(d + "/sr.mov") and os.path.exists(wj):
        old = json.load(open(wj))
        if old.get("src") == [s0, s1] and old.get("master_mtime") == win["master_mtime"] and old.get("model") == model \
                and old.get("chunk", "auto") == CHUNK:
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
        print("CHUNKS %s window %d -> frames_per_chunk %d overlap %d latent chunks %s" % (key, s1 - s0, fpc, ovl, sizes),
              flush=True)
    img = cv.add_interp(g, up, 3)
    cv.add_master(g, img, None, 60, "ep01sr/%s_sr%s_g%d" % (key, model, gpu))
    t0 = time.time()
    files, _ = cv.run_graph(gpu, g.nodes)
    src = [f for f in files if "_sr" in os.path.basename(f) and f.lower().endswith(".mov")]
    if not src:
        raise SystemExit("no sr master in %s" % files)
    shutil.move(src[0], d + "/sr.mov")
    try:
        os.remove(os.path.join(cv.COMFY_IN, name))
    except OSError:
        pass
    win["seconds"] = round(time.time() - t0, 1)
    json.dump(win, open(wj, "w"))
    print("SR4K %s %s tile=%s src[%d,%d) %d frames in %.0fs" % (key, model, tile, s0, s1, s1 - s0, win["seconds"]),
          flush=True)
print("SR4K_DONE")
