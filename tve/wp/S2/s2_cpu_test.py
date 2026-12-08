# -*- coding: utf-8 -*-
"""S2 CPU tests: stock CreateVideo+SaveVideo (the real node classes) vs Cmp50ProResAsync on the same frames.
No ComfyUI server, no GPU. Run as root on lmserver (the venv python is root-only):

  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 nice -n 19 /data/ai-venv-cu130/bin/python -B s2_cpu_test.py \
      WORKDIR SRC_MASTER N_REAL

Child modes (used by the test itself): --child-kill PATH N | --child-flock SECONDS | --nice-check WORKDIR
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import fcntl  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/opt/ai/ComfyUI")
sys.path.insert(0, os.path.join(HERE, "node"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

CHECKS = []
RES = {}


def check(name, ok, detail):
    CHECKS.append({"name": name, "pass": bool(ok), "detail": detail})
    print("CHECK %-58s %s  %s" % (name, "PASS" if ok else "FAIL", json.dumps(detail, default=str)[:600]), flush=True)


# ------------------------------------------------------------------ frames

def frames_like_interp(x_nhwc):
    """FrameInterpolate returns BCHW float32 storage viewed as BHWC (movedim) and clamped: same layout here."""
    return x_nhwc.movedim(-1, 1).contiguous().movedim(1, -1)


def load_real(src, n):
    import av
    import numpy as np
    import torch
    out = []
    with av.open(src) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i >= n:
                break
            out.append(torch.from_numpy(f.to_ndarray(format="rgb48le").astype(np.float32) / 65535.0))
    return frames_like_interp(torch.stack(out)).clamp_(0.0, 1.0)


def synth(n, h, w, seed=1, clamp=False):
    import torch
    g = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0, 1, h).view(h, 1).expand(h, w)
    xx = torch.linspace(0, 1, w).view(1, w).expand(h, w)
    out = torch.empty(n, 3, h, w)
    for i in range(n):
        out[i, 0], out[i, 1], out[i, 2] = xx, yy, (xx + yy) / 2
        out[i, :, : h // 2, : w // 2] = torch.rand(3, h // 2, w // 2, generator=g)
        out[i, :, h // 2:, w // 2:] = float(i % 2)
        out[i, 0, :8, :] = 1.2      # out of range on purpose: the clamp in save_to must behave identically
        out[i, 2, -8:, :] = -0.2
    x = out.movedim(1, -1)
    return x.clamp(0.0, 1.0) if clamp else x


# ------------------------------------------------------------------ encoders

def stock_save(images, fps, outdir, prompt, chroma="auto"):
    """The real stock nodes: CreateVideo(images, fps) -> SaveVideo(format=auto, codec=prores), as add_master builds them."""
    import folder_paths
    from comfy_api.latest import io as cio
    from comfy_extras.nodes_video import CreateVideo, SaveVideo
    folder_paths.set_output_directory(outdir)
    video = CreateVideo.PREPARE_CLASS_CLONE(None).execute(images=images, fps=float(fps), chroma_subsampling=chroma)[0]
    sv = SaveVideo.PREPARE_CLASS_CLONE({"hidden_inputs": {cio.Hidden.prompt: prompt}})
    before = set(glob.glob(os.path.join(outdir, "stock", "*")))
    r0, t0 = resource.getrusage(resource.RUSAGE_SELF), time.time()
    sv.execute(video=video, filename_prefix="stock/A", format={"format": "auto", "codec": {"codec": "prores"}})
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    new = sorted(set(glob.glob(os.path.join(outdir, "stock", "*"))) - before)
    assert len(new) == 1, new
    return new[0], {"wall_s": round(wall, 3), "cpu_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 3)}


def task_nices():
    res = {}
    for t in os.listdir("/proc/self/task"):
        try:
            s = open("/proc/self/task/%s/stat" % t).read()
            res[int(t)] = int(s[s.rindex(")") + 2:].split()[16])
        except (OSError, ValueError, IndexError):
            pass
    return res


class Sampler(threading.Thread):
    """Samples threads of this process while an encode runs: new OS threads + their nice, encoder threads alive."""

    def __init__(self):
        super().__init__(daemon=True)
        self.base = set(task_nices())
        self.stop = threading.Event()
        self.new_nice, self.max_new, self.max_enc = {}, 0, 0

    def run(self):
        me = threading.get_native_id()
        while not self.stop.is_set():
            cur = task_nices()
            new = {t: n for t, n in cur.items() if t not in self.base and t != me}
            self.new_nice.update(new)
            self.max_new = max(self.max_new, len(new))
            self.max_enc = max(self.max_enc, sum(1 for t in threading.enumerate()
                                                  if t.name.startswith("cmp50-prores-") and t.is_alive()))
            time.sleep(0.05)


def spin(sec):
    n, end = 0, time.perf_counter() + sec
    while time.perf_counter() < end:
        n += 1
    return n / sec


def node_save(pa, images, fps, path, prompt, gil_probe=False, via_class=False):
    smp = Sampler()
    smp.start()
    t0 = time.time()
    if via_class:   # the real node entry point (hidden PROMPT -> SaveVideo-style metadata)
        ui = pa.Cmp50ProResAsync().run(images, fps, path, prompt=prompt, extra_pnginfo=None)
        assert ui == {"ui": {"text": [path]}}, ui
        th = pa._STATE["thread"]
    else:
        info, th = pa.start(images, fps, path, metadata={"prompt": prompt})
    ret_s = time.time() - t0
    rate = None
    if gil_probe:
        rate = spin(2.0)
    th.join()
    wall = time.time() - t0
    smp.stop.set()
    smp.join()
    done = json.load(open(path + ".done.json"))
    nices = sorted(set(smp.new_nice.values()))
    return done, {"return_s": round(ret_s, 4), "wall_to_marker_s": round(wall, 3), "spin_rate_during": rate,
                  "new_threads_max": smp.max_new, "new_thread_nices": nices, "encoder_threads_max": smp.max_enc}


# ------------------------------------------------------------------ comparison

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


FIELDS = ["codec_name", "profile", "codec_tag_string", "pix_fmt", "color_range", "color_space", "color_transfer",
          "color_primaries", "width", "height", "r_frame_rate", "avg_frame_rate", "time_base", "nb_frames",
          "bits_per_raw_sample"]


def probe(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_streams", "-of", "json", path])
    st = json.loads(r.stdout)["streams"][0]
    d = {k: st.get(k) for k in FIELDS}
    d["nb_read_packets"] = st.get("nb_read_packets")
    d["vendor_id"] = st.get("tags", {}).get("vendor_id")
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_entries",
             "frame=color_range,color_space,color_transfer,color_primaries,pix_fmt", "-of", "json", path])
    d["frame0"] = json.loads(r.stdout)["frames"][0]
    r = run(["ffprobe", "-v", "error", "-show_entries", "format_tags=encoder", "-of", "json", path])
    d["encoder"] = json.loads(r.stdout).get("format", {}).get("tags", {}).get("encoder")
    return d


def framemd5(path, copy):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0"] + (["-c", "copy"] if copy else []) + ["-f", "framemd5", "-"]
    r = run(cmd)
    return [ln.split(",")[-1].strip() for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]


def psnr_ffmpeg(a, b):
    r = run(["ffmpeg", "-v", "info", "-nostats", "-i", a, "-i", b, "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"])
    m = re.findall(r"PSNR y:\S+ u:\S+ v:\S+ average:(\S+)", r.stderr)
    return m[-1] if m else "n/a: " + r.stderr[-300:]


def planes(path):
    import av
    import numpy as np
    with av.open(path) as c:
        for f in c.decode(video=0):
            yield [np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[:, :p.width] for p in f.planes], \
                f.format.name


def psnr_pyav(a, b):
    import math
    import numpy as np
    se, cnt, mx, n, fmts = 0.0, 0, 0, 0, set()
    for (pa_, fa), (pb_, fb) in zip(planes(a), planes(b)):
        fmts.update([fa, fb])
        for x, y in zip(pa_, pb_):
            if x.shape != y.shape:   # e.g. 4:2:2 vs 4:4:4 chroma planes: not comparable sample by sample
                return {"frames": n, "max_abs": None, "psnr_12bit": None, "formats": sorted(fmts),
                        "shape_mismatch": [list(x.shape), list(y.shape)]}
            d = x.astype(np.int64) - y.astype(np.int64)
            se += float((d * d).sum())
            cnt += d.size
            mx = max(mx, int(np.abs(d).max()))
        n += 1
    mse = se / max(cnt, 1)
    return {"frames": n, "max_abs": mx, "psnr_12bit": "inf" if mse == 0 else round(10 * math.log10(4095.0 ** 2 / mse), 2),
            "formats": sorted(fmts)}


def md5file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compare(a, b):
    pa_, pb_ = probe(a), probe(b)
    diff_fields = {k: (pa_[k], pb_[k]) for k in pa_ if pa_[k] != pb_[k]}
    ka, kb = framemd5(a, True), framemd5(b, True)
    da, db = framemd5(a, False), framemd5(b, False)
    return {"probe_a": pa_, "fields_differ": diff_fields, "packets": [len(ka), len(kb)], "packets_equal": ka == kb and len(ka) > 0,
            "decoded_frames": [len(da), len(db)], "decoded_equal": da == db and len(da) > 0,
            "psnr_ffmpeg_avg": psnr_ffmpeg(a, b), "pyav": psnr_pyav(a, b), "file_md5_equal": md5file(a) == md5file(b),
            "sizes": [os.path.getsize(a), os.path.getsize(b)]}


def checker(path, n):
    r = run(["python3", os.path.join(HERE, "s2_check_master.py"), path, str(n)])
    return r.returncode, r.stdout.strip()[:500]


# ------------------------------------------------------------------ child modes

def child_kill(path, n):
    import prores_async as pa
    x = synth(n, 1440, 2560, seed=5, clamp=True)
    info, th = pa.start(x, 60.0, path, metadata=None)
    print("CHILD_STARTED", flush=True)
    th.join()
    print("CHILD_FINISHED (should have been killed)", flush=True)


def child_flock(sec):
    import prores_async as pa
    fd = os.open(pa.lock_path(), os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    print("LOCKED", flush=True)
    time.sleep(sec)
    os.close(fd)


def nice_check(work):
    import prores_async as pa
    x = synth(30, 720, 1280, seed=9, clamp=True)
    base = os.getpriority(os.PRIO_PROCESS, 0)
    done, t = node_save(pa, x, 60.0, os.path.join(work, "nice.mov"), {"t": "nice"})
    print("NICE_RESULT " + json.dumps({"process_nice": base, "encoder_thread_nice": done.get("nice"),
                                       "rc": done["rc"], "new_threads_max": t["new_threads_max"],
                                       "new_thread_nices": t["new_thread_nices"]}), flush=True)


def breakdown(work, src, n):
    """Per-stage CPU cost of the stock encode, replicating save_to's per-frame steps (same calls, same order)."""
    import av
    import numpy as np
    import torch
    torch.set_num_threads(int(os.environ.get("S2_TORCH_THREADS", "8")))
    x = load_real(src, n)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "breakdown.mov")
    t = {"conv_rgb48": 0.0, "from_ndarray+reformat": 0.0, "encode+mux": 0.0}
    with av.open(path, mode="w", format="mov", options={"movflags": "use_metadata_tags+faststart"}) as out:
        st = out.add_stream("prores_ks", rate=60)
        st.width, st.height, st.pix_fmt = x.shape[2], x.shape[1], "yuv444p10le"
        st.options = {"profile": "4444", "alpha_bits": "16"}
        before = {"thread_count": st.codec_context.thread_count, "thread_type": str(st.codec_context.thread_type)}
        for fr in x:
            t0 = time.perf_counter()
            img = (fr[..., :3].float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
            t1 = time.perf_counter()
            f = av.VideoFrame.from_ndarray(img, format="rgb48le").reformat(format="yuv444p10le", dst_colorspace=1)
            t2 = time.perf_counter()
            out.mux(st.encode(f))
            t3 = time.perf_counter()
            t["conv_rgb48"] += t1 - t0
            t["from_ndarray+reformat"] += t2 - t1
            t["encode+mux"] += t3 - t2
        after = {"thread_count": st.codec_context.thread_count, "thread_type": str(st.codec_context.thread_type)}
        t0 = time.perf_counter()
        out.mux(st.encode(None))
    t["flush+close(faststart)"] = time.perf_counter() - t0
    per = {k: round(v / n, 4) for k, v in t.items()}
    print("BREAKDOWN " + json.dumps({"frames": n, "size": [x.shape[2], x.shape[1]], "sec_per_frame": per,
                                     "codec_threads_before_open": before, "after_open": after,
                                     "torch_threads": torch.get_num_threads()}), flush=True)


# ------------------------------------------------------------------ main

def main(work, src, n_real):
    os.makedirs(work, exist_ok=True)
    os.environ["CMP50_PRORES_LOCK_DIR"] = work
    os.environ["CMP50_PRORES_ROOTS"] = work
    import prores_async as pa
    import torch
    torch.set_num_threads(int(os.environ.get("S2_TORCH_THREADS", "8")))
    RES["env"] = {"torch_threads": torch.get_num_threads(), "nice": os.getpriority(os.PRIO_PROCESS, 0),
                  "node_md5": md5file(pa.__file__), "src": src, "loadavg": open("/proc/loadavg").read().strip()}
    prompt = {"1": {"class_type": "S2Test", "inputs": {}}}

    # ---- 0. path validation (must raise, must not create files)
    for bad in ("rel/x.mov", os.path.join(work, "x.mp4"), "/tmp/s2_outside.mov"):
        try:
            pa.start(synth(1, 64, 64), 60.0, bad)
            check("validate path %s" % bad, False, "no exception")
        except ValueError as e:
            check("validate path %s" % bad, not os.path.exists(bad), str(e)[:160])

    it = pa.Cmp50ProResAsync.INPUT_TYPES()
    check("node interface: images/fps/path + hidden prompt, output node, always re-run",
          list(it["required"]) == ["images", "fps", "path"] and pa.Cmp50ProResAsync.OUTPUT_NODE
          and pa.Cmp50ProResAsync.IS_CHANGED() != pa.Cmp50ProResAsync.IS_CHANGED()
          and pa._metadata(prompt, None) == {"prompt": prompt},
          {"required": list(it["required"]), "hidden": it["hidden"]})
    sets = {"real": load_real(src, n_real), "synth_big": synth(6, 1440, 2560, seed=2), "synth_odd": synth(5, 362, 642, seed=3)}
    RES["sets"] = {k: [tuple(v.shape), str(v.dtype), v.is_contiguous()] for k, v in sets.items()}
    out = {}
    for name, x in sets.items():
        sd = os.path.join(work, name)
        shutil.rmtree(sd, ignore_errors=True)
        os.makedirs(sd)
        a, ta = stock_save(x, 60.0, sd, prompt)
        b = os.path.join(sd, "node.mov")
        done, tb = node_save(pa, x, 60.0, b, prompt, gil_probe=(name == "real"), via_class=(name == "synth_odd"))
        c = compare(a, b)
        out[name] = {"stock": a, "stock_time": ta, "node_done": done, "node_time": tb, "cmp": c}
        n = x.shape[0]
        check("%s: node rc=0, frames=%d" % (name, n), done["rc"] == 0 and done["frames"] == n, {"rc": done["rc"], "frames": done["frames"]})
        check("%s: packet count stock=node=N" % name, c["packets"] == [n, n] and c["decoded_frames"] == [n, n],
              {"packets": c["packets"], "decoded": c["decoded_frames"]})
        check("%s: ffprobe fields identical" % name, not c["fields_differ"], c["fields_differ"] or c["probe_a"])
        check("%s: bitstream (packet md5) identical" % name, c["packets_equal"], c["packets"])
        check("%s: decoded frames identical (framemd5)" % name, c["decoded_equal"], c["decoded_frames"])
        check("%s: PSNR ffmpeg=inf, PyAV max_abs=0" % name, c["psnr_ffmpeg_avg"] == "inf" and c["pyav"]["max_abs"] == 0,
              {"ffmpeg": c["psnr_ffmpeg_avg"], "pyav": c["pyav"]})
        print("TIMING %s stock %s node %s file_md5_equal=%s" % (name, ta, tb, c["file_md5_equal"]), flush=True)
    RES["sets_out"] = out
    real = out["real"]
    n = sets["real"].shape[0]

    # ---- GIL / return time (informational + sanity)
    base_rate = spin(2.0)
    RES["gil"] = {"spin_rate_idle": base_rate, "spin_rate_during_encode": real["node_time"]["spin_rate_during"],
                  "ratio": round(real["node_time"]["spin_rate_during"] / base_rate, 3)}
    check("node returns before the encode ends (return_s << encode)",
          real["node_time"]["return_s"] < 0.5 and real["node_done"]["seconds"] > 5 * real["node_time"]["return_s"],
          {"return_s": real["node_time"]["return_s"], "encode_s": real["node_done"]["seconds"]})

    # ---- negative controls of the comparison itself
    sd = os.path.join(work, "neg_cmp")
    shutil.rmtree(sd, ignore_errors=True)
    os.makedirs(sd)
    xc = sets["real"].clone()
    xc[3, 100:300, 100:300, :] = 0.5
    cpath, _ = stock_save(frames_like_interp(xc), 60.0, sd, prompt)
    c = compare(real["stock"], cpath)
    check("NEG compare: altered frame 3 is detected", not c["packets_equal"] and not c["decoded_equal"]
          and c["psnr_ffmpeg_avg"] != "inf" and c["pyav"]["max_abs"] > 0,
          {"packets_equal": c["packets_equal"], "decoded_equal": c["decoded_equal"], "psnr": c["psnr_ffmpeg_avg"],
           "pyav": c["pyav"]})
    dpath, _ = stock_save(sets["real"], 60.0, sd, prompt, chroma="422")
    c = compare(real["stock"], dpath)
    check("NEG compare: 422/hq encode differs in fields", bool(c["fields_differ"]), c["fields_differ"])

    # ---- checker (consumer side): positive and dropped-frame / wrong-count negatives
    b = real["node_done"]["path"]
    rc, txt = checker(b, n)
    check("checker: node master with N frames -> ready", rc == 0, txt)
    rc, txt = checker(b, n + 1)
    check("NEG checker: expected N+1 -> not ready", rc == 1, txt)
    drop = os.path.join(work, "drop", "drop.mov")
    keep = os.path.join(work, "drop", "keep.mov")
    os.makedirs(os.path.dirname(drop), exist_ok=True)
    r1 = run(["ffmpeg", "-y", "-v", "error", "-i", b, "-map", "0:v", "-c", "copy", keep])
    r2 = run(["ffmpeg", "-y", "-v", "error", "-i", b, "-map", "0:v", "-c", "copy", "-bsf:v", "noise=drop=eq(n\\,%d)" % (n // 2), drop])
    for p in (keep, drop):   # forged markers claim rc=0 frames=N
        shutil.copy(b + ".done.json", p + ".done.json")
    rc, txt = checker(keep, n)
    check("checker: same remux without a drop + copied marker -> ready (control of the method)", rc == 0 and r1.returncode == 0,
          txt if rc == 0 else (txt, r1.stderr[-300:]))
    rc, txt = checker(drop, n)
    reasons = json.loads(txt).get("reasons") if txt.startswith("{") else None
    check("NEG checker: master with one dropped frame + forged marker -> not ready (only the count)",
          rc == 1 and r2.returncode == 0 and reasons == ["ffprobe packets=%d, expected %d" % (n - 1, n)],
          txt if r2.returncode == 0 else r2.stderr[-300:])

    # ---- failure inside the encoder: rc != 0, no <path>, no .part
    orig = pa.save_part
    fp = os.path.join(work, "fail", "fail.mov")

    def failing(images, fps, part, metadata):
        orig(images[:3], fps, part, metadata)      # a real partial .part on disk first
        raise RuntimeError("injected encoder failure")
    pa.save_part = failing
    try:
        done, _ = node_save(pa, sets["synth_odd"], 60.0, fp, prompt)
    finally:
        pa.save_part = orig
    check("NEG encoder exception: rc!=0, frames 0, no path, no .part",
          done["rc"] != 0 and done["frames"] == 0 and not os.path.exists(fp) and not os.path.exists(fp + ".part"),
          {"rc": done["rc"], "error": done["error"], "path": os.path.exists(fp), "part": os.path.exists(fp + ".part")})
    rc, txt = checker(fp, sets["synth_odd"].shape[0])
    check("NEG checker after encoder exception -> not ready", rc == 1, txt)

    # ---- encoder wrote fewer frames than given: rc=3, no <path>
    mp = os.path.join(work, "short", "short.mov")
    pa.save_part = lambda images, fps, part, metadata: orig(images[:-1], fps, part, metadata)
    try:
        done, _ = node_save(pa, sets["synth_odd"], 60.0, mp, prompt)
    finally:
        pa.save_part = orig
    check("NEG short encode: rc=3 (count mismatch), no path", done["rc"] == 3 and not os.path.exists(mp),
          {"rc": done["rc"], "error": done["error"], "counted": done["frames_counted"]})

    # ---- stale outputs removed at the call
    sp = os.path.join(work, "stale", "stale.mov")
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    for p in (sp, sp + ".part", sp + ".done.json"):
        open(p, "w").write('{"rc": 0, "frames": 5}')
    info, th = pa.start(sets["synth_odd"], 60.0, sp, metadata=None)
    gone = not os.path.exists(sp + ".done.json") and not os.path.exists(sp)
    th.join()
    done = json.load(open(sp + ".done.json"))
    check("stale path/part/marker removed at the call, fresh marker after", gone and done["rc"] == 0 and len(info["removed_stale"]) == 3,
          {"removed": info["removed_stale"], "rc": done["rc"]})

    # ---- one encoder at a time (same process): the second call waits for the first
    s1, s2 = os.path.join(work, "ser", "s1.mov"), os.path.join(work, "ser", "s2.mov")
    smp = Sampler()
    smp.start()
    i1, t1 = pa.start(sets["synth_big"], 60.0, s1, metadata=None)
    i2, t2 = pa.start(sets["synth_odd"], 60.0, s2, metadata=None)
    t2.join()
    smp.stop.set()
    smp.join()
    d1, d2 = json.load(open(s1 + ".done.json")), json.load(open(s2 + ".done.json"))
    check("serial: 2nd call waited for the 1st, never 2 encoders alive",
          smp.max_enc == 1 and i2["wait_s"] >= 0.8 * d1["seconds"] and d1["rc"] == 0 and d2["rc"] == 0,
          {"max_encoders": smp.max_enc, "wait2": i2["wait_s"], "enc1_s": d1["seconds"]})

    # ---- one encoder per card across processes (flock)
    ch = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "--child-flock", "4"], stdout=subprocess.PIPE,
                          text=True, env=dict(os.environ))
    assert ch.stdout.readline().strip() == "LOCKED"
    fl = os.path.join(work, "flock", "f.mov")
    info, th = pa.start(sets["synth_odd"], 60.0, fl, metadata=None)
    th.join()
    ch.wait()
    check("flock: call waits while another process holds the card lock", info["wait_s"] >= 3.5, {"wait_s": info["wait_s"]})

    # ---- process killed mid-write: only .part remains
    kp = os.path.join(work, "kill", "k.mov")
    os.makedirs(os.path.dirname(kp), exist_ok=True)
    for p in (kp, kp + ".part", kp + ".done.json"):
        if os.path.exists(p):
            os.remove(p)
    ch = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "--child-kill", kp, "48"],
                          stdout=subprocess.PIPE, text=True, env=dict(os.environ))
    t0, size_at_kill, alive = time.time(), 0, False
    while time.time() - t0 < 120:
        if os.path.exists(kp + ".part") and os.path.getsize(kp + ".part") > 8 << 20:
            alive = ch.poll() is None
            size_at_kill = os.path.getsize(kp + ".part")
            ch.send_signal(signal.SIGKILL)
            break
        time.sleep(0.05)
    ch.wait()
    full = os.path.getsize(real["node_done"]["path"]) / n * 48
    check("NEG kill mid-write: no path, no marker, .part left",
          alive and ch.returncode == -9 and not os.path.exists(kp) and not os.path.exists(kp + ".done.json")
          and os.path.exists(kp + ".part"),
          {"alive_at_kill": alive, "child_rc": ch.returncode, "part_bytes_at_kill": size_at_kill,
           "est_full_bytes": int(full), "path": os.path.exists(kp), "marker": os.path.exists(kp + ".done.json")})
    rc, txt = checker(kp, 48)
    check("NEG checker after kill -> not ready", rc == 1, txt)

    RES["checks"] = CHECKS
    json.dump(RES, open(os.path.join(work, "results.json"), "w"), indent=1, default=str)
    npass = sum(c["pass"] for c in CHECKS)
    print("S2_CPU_TEST %s %d/%d" % ("PASS" if npass == len(CHECKS) else "FAIL", npass, len(CHECKS)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--child-kill":
        child_kill(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "--child-flock":
        child_flock(float(sys.argv[2]))
    elif sys.argv[1] == "--breakdown":
        breakdown(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "--nice-check":
        os.makedirs(sys.argv[2], exist_ok=True)
        os.environ["CMP50_PRORES_LOCK_DIR"] = sys.argv[2]
        os.environ["CMP50_PRORES_ROOTS"] = sys.argv[2]
        nice_check(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
