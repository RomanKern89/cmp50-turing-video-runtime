# -*- coding: utf-8 -*-
"""S2: the ProRes 4444 master of an SR 4K shot is encoded outside the ComfyUI graph AND outside the ComfyUI process
(PERF-PROGRAM-2026-12-08 S2, construction fixed by the lead on 2026-12-08 evening).

Stock path (cmp50_video.add_master): CreateVideo(images, fps) -> SaveVideo(format=auto, codec=prores). SaveVideo keeps
the graph busy for the whole CPU encode (P0: 16.2 % of a shot). Here the work is split in two:

1. Node Cmp50ProResRaw(images, fps, path) - output node, runs in the graph. It quantizes the frames EXACTLY as the stock
   encoder does (VideoFromComponents.save_to, high-bit-depth branch, comfy_api/latest/_input_impl/video_types.py:
   ``(frame.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)``) and writes them raw to tmpfs:
       <path>.rgb48   uint16 little endian, frame after frame, H x W x 3 (rgb48le), written as .part then renamed
       <path>.json    sidecar written LAST (the dump is complete): frames, size, fps, container metadata, timings,
                      the finalizer file and the python/ComfyUI tree that made the dump.
   No encoding in the ComfyUI process: the graph returns right after the dump.

2. Finalizer ``python prores_async.py finalize <shot_dir>/finalize.json`` - a separate process, started by the caller
   (sr4k.py) as its own systemd unit (sr4kfin-*): not a child of ComfyUI, so it survives a worker restart. It holds an
   flock on <shot_dir>/finalize.lock for its whole life and runs the STOCK encoder (imported from the ComfyUI tree this
   file belongs to): VideoFromComponents(VideoComponents(images, Fraction(fps)), bit_depth=8, color_space="sRGB",
   chroma_subsampling=None).save_to(<out>.part, format=mov, codec=prores, metadata=<as SaveVideo>, crf=None) - the
   CreateVideo defaults and SaveVideo arguments of add_master. The images handed to it are (u + 0.5) / 65535 in float32
   for the dumped u: the stock quantizer maps them back to exactly u (|rounding error| < 0.01 << 0.5; checked for all
   65536 values by the CPU test), so the bitstream is the stock one.
   Then: packet count == expected frames (else rc 3), <out>.part -> <out>, the job file removed, <done_json> written
   (win.json for sr4k.py: the shot is complete only now), the raw files removed.
   Any failure, SIGTERM (systemctl stop, RuntimeMaxSec), SIGINT, SIGHUP: <out>.part removed, the raw files KEPT, marker
   <shot_dir>/ENCODE_FAILED (json with the reason) written, the job file kept. A SIGKILL leaves no marker: job_state()
   then sees the job file, a free lock and a dead unit and reports "dead" (callers write ENCODE_FAILED for it).

Module level imports are the standard library only: sr4k.py (system python) imports this file for job_state() and
launch(), and a failure here must never take the other cmp50_turing nodes down.
"""
import fcntl
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from fractions import Fraction

LOG = logging.getLogger("cmp50_turing.prores_async")
VERSION = "s2-raw-2"
RAW_DIR = "/dev/shm/cmp50sr"
JOB_NAME = "finalize.json"
LOCK_NAME = "finalize.lock"
FAILED_NAME = "ENCODE_FAILED"
LOG_NAME = "finalize.log"
UNIT_PREFIX = "sr4kfin-"
START_GRACE_S = 60          # a job launched less than this ago counts as active even before its lock is taken
LOCK_WAIT_S = 15            # the finalizer retries a busy lock this long (a checker holds it for microseconds)
RC_OK, RC_ERR, RC_COUNT, RC_RAW, RC_BUSY, RC_TERM = 0, 1, 3, 4, 75, 143
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def write_json_atomic(p, obj):
    tmp = "%s.%d.tmp" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)   # key order kept: container metadata tags stay in SaveVideo order
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def remove(p):
    try:
        os.remove(p)
        return True
    except FileNotFoundError:
        return False


def fsync_path(p, directory=False):
    fd = os.open(p, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def raw_roots():
    return [os.path.realpath(r) for r in os.environ.get("CMP50_RAW_ROOTS", RAW_DIR).split(":") if r]


def check_base(path):
    """Raw base path: absolute, directly inside one of CMP50_RAW_ROOTS (default /dev/shm/cmp50sr), plain file name."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("Cmp50ProResRaw: path must be absolute, got %r" % (path,))
    d, name = os.path.split(path)
    if not _NAME_RE.match(name):
        raise ValueError("Cmp50ProResRaw: bad file name %r (allowed [A-Za-z0-9_.-])" % name)
    real_d = os.path.realpath(d)
    if real_d not in raw_roots():
        raise ValueError("Cmp50ProResRaw: %r is not inside CMP50_RAW_ROOTS %s" % (path, raw_roots()))
    return os.path.join(real_d, name)


def comfy_root():
    """ComfyUI tree this file is installed in: <root>/custom_nodes/cmp50_turing/prores_async.py."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


# ------------------------------------------------------------------------------------------------ node side (dump)

def dump(images, fps, base, metadata=None):
    """Quantize like save_to and write <base>.rgb48 + <base>.json (json last). Returns the sidecar dict."""
    import numpy as np
    base = check_base(base)
    fps = float(fps)
    if not fps > 0:
        raise ValueError("Cmp50ProResRaw: fps must be > 0, got %r" % fps)
    if images is None or images.ndim != 4 or images.shape[0] < 1 or images.shape[-1] != 3:
        raise ValueError("Cmp50ProResRaw: images must be [N,H,W,3] with N >= 1 (alpha is not supported), got %s"
                         % ((None if images is None else tuple(images.shape)),))
    n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    raw, part, side = base + ".rgb48", base + ".rgb48.part", base + ".json"
    os.makedirs(os.path.dirname(base), exist_ok=True)
    removed = [p for p in (side, raw, part) if remove(p)]
    frame_bytes = h * w * 3 * 2
    chunk = max(1, int(os.environ.get("CMP50_RAW_CHUNK", "4")))
    t0 = time.time()
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        for i in range(0, n, chunk):
            # the stock expression (save_to, high bit depth), on a slice of frames: element-wise, so identical per frame
            img = (images[i:i + chunk].float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
            if sys.byteorder != "little":
                img = img.byteswap()
            mv = memoryview(np.ascontiguousarray(img)).cast("B")
            off = 0
            while off < len(mv):
                off += os.write(fd, mv[off:])
            img = mv = None
    except BaseException:
        os.close(fd)
        remove(part)
        raise
    os.close(fd)
    size = os.path.getsize(part)
    if size != n * frame_bytes:
        remove(part)
        raise RuntimeError("Cmp50ProResRaw: wrote %d bytes, expected %d" % (size, n * frame_bytes))
    os.replace(part, raw)
    dt = time.time() - t0
    info = {"version": VERSION, "node": "Cmp50ProResRaw", "raw": raw, "frames": n, "height": h, "width": w,
            "channels": 3, "dtype": "uint16le", "layout": "N,H,W,3 rgb48le", "frame_bytes": frame_bytes,
            "bytes": n * frame_bytes, "fps": fps, "metadata": metadata, "dump_seconds": round(dt, 3),
            "dump_s_per_frame": round(dt / n, 4), "created_utc": utc(), "pid": os.getpid(),
            "finalizer": os.path.realpath(__file__), "comfy_root": comfy_root(), "python": sys.executable,
            "removed_stale": removed}
    write_json_atomic(side, info)   # LAST: the dump is complete
    LOG.info("Cmp50ProResRaw %s: %d frames %dx%d, %.1f MB, %.2fs (%.3fs/frame)", raw, n, w, h,
             n * frame_bytes / 1e6, dt, dt / n)
    return info


def _metadata(prompt, extra_pnginfo):
    """Container tags exactly as SaveVideo builds them (none with --disable-metadata)."""
    try:
        from comfy.cli_args import args
        if args.disable_metadata:
            return None
    except Exception:  # noqa: BLE001
        pass
    md = {}
    if extra_pnginfo is not None:
        md.update(extra_pnginfo)
    if prompt is not None:
        md["prompt"] = prompt
    return md or None


class Cmp50ProResRaw:
    """Output node: quantized frames of `images` to <path>.rgb48 + <path>.json on tmpfs for the S2 finalizer."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "images": ("IMAGE",),
                    "fps": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 240.0, "step": 1.0}),
                    "path": ("STRING", {"default": RAW_DIR + "/master",
                                        "tooltip": "Raw base path in /dev/shm/cmp50sr; <path>.json is written last."}),
                },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "cmp50/turing"
    DESCRIPTION = ("Raw dump of the ProRes master frames (quantized as SaveVideo does) for the S2 finalizer, which "
                   "encodes them with the stock encoder outside ComfyUI.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")   # always run: a resubmitted graph must produce a fresh dump

    def run(self, images, fps, path, prompt=None, extra_pnginfo=None):
        info = dump(images, fps, path, metadata=_metadata(prompt, extra_pnginfo))
        return {"ui": {"text": [path + ".json", "%d frames, dump %.2fs" % (info["frames"], info["dump_seconds"])]}}


def register(class_mappings, display_mappings):
    class_mappings["Cmp50ProResRaw"] = Cmp50ProResRaw
    display_mappings["Cmp50ProResRaw"] = "CMP50 ProRes master: raw dump (S2)"


# ------------------------------------------------------------------------------------------------ job state (callers)

def _lock_held(lock_path):
    """True if another process holds the flock (we take and drop it at once when it is free)."""
    if not os.path.exists(lock_path):
        return False
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)   # closing drops our lock if we got it
    return False


def unit_state(unit):
    if not unit:
        return "none"
    try:
        r = subprocess.run(["systemctl", "show", "-p", "ActiveState", "--value", unit], capture_output=True, text=True,
                           timeout=20)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def job_state(d):
    """State of the async master of shot dir d:
    none   - no job, no failure marker (the caller decides by sr.mov / win.json)
    active - a finalizer works on it (lock held, its unit active/activating, or launched < START_GRACE_S ago)
    failed - ENCODE_FAILED present and nothing active
    dead   - job file present, nothing active, no marker (finalizer killed hard): callers mark it failed
    Returns (state, job dict or None, detail)."""
    job_p, lock_p, fail_p = (os.path.join(d, x) for x in (JOB_NAME, LOCK_NAME, FAILED_NAME))
    if _lock_held(lock_p):
        return "active", read_json(job_p), "lock held"
    job = read_json(job_p) if os.path.exists(job_p) else None
    if job is None and os.path.exists(job_p):
        job = {}
    if job is not None:
        us = unit_state(job.get("unit"))
        if us in ("active", "activating", "deactivating", "reloading"):
            return "active", job, "unit %s %s" % (job.get("unit"), us)
    if os.path.exists(fail_p):   # callers remove a stale marker BEFORE writing a new job, so it belongs to this job
        return "failed", job, (read_json(fail_p) or {}).get("reason", "ENCODE_FAILED")
    if job is not None:
        age = time.time() - float(job.get("launched_ts") or 0)
        if age < START_GRACE_S:
            return "active", job, "launched %.0fs ago" % age
    if job is not None:
        return "dead", job, "job file without a live finalizer (unit %s: %s)" % (job.get("unit"),
                                                                                 unit_state(job.get("unit")))
    return "none", None, ""


def mark_failed(d, reason, job=None, rc=None):
    obj = {"reason": reason, "rc": rc, "utc": utc(), "pid": os.getpid(), "job": job,
           "raw_kept": [p for p in ((job or {}).get("raw"), (job or {}).get("raw_json")) if p and os.path.exists(p)]}
    write_json_atomic(os.path.join(d, FAILED_NAME), obj)
    return obj


def active_units():
    """Names of active/activating sr4kfin-* units (any card, prod or dev); None if systemctl does not answer."""
    try:
        r = subprocess.run(["systemctl", "list-units", "--type=service", "--state=active,activating", "--no-legend",
                            "--plain", UNIT_PREFIX + "*"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]


def raw_usage(raw_dir=RAW_DIR):
    """(bytes of raw files in raw_dir, free bytes of its filesystem)."""
    total = 0
    try:
        for e in os.scandir(raw_dir):
            if e.is_file() and (e.name.endswith(".rgb48") or e.name.endswith(".rgb48.part")):
                total += e.stat().st_size
    except FileNotFoundError:
        pass
    st = os.statvfs(raw_dir if os.path.isdir(raw_dir) else os.path.dirname(raw_dir))
    return total, st.f_bavail * st.f_frsize


def launch(job_path, unit, python, finalizer, props=None, env=None):
    """Start the finalizer as its own transient systemd unit (returns at once). Raises on failure."""
    d = os.path.dirname(job_path)
    log = os.path.join(d, LOG_NAME)
    cmd = ["systemd-run", "--unit=" + unit, "--collect", "--quiet",
           "-p", "StandardOutput=append:" + log, "-p", "StandardError=append:" + log]
    for p in (props if props is not None else ["Nice=10", "CPUWeight=20", "MemoryMax=8G", "RuntimeMaxSec=3600",
                                                "TimeoutStopSec=30"]):
        cmd += ["-p", p]
    for k, v in dict({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
                      "PYTHONUTF8": "1"}, **(env or {})).items():
        cmd += ["-E", "%s=%s" % (k, v)]
    cmd += [python, "-B", finalizer, "finalize", job_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("systemd-run %s failed rc=%d: %s" % (unit, r.returncode, (r.stderr or r.stdout)[-500:]))
    return cmd


# ------------------------------------------------------------------------------------------------ finalizer process

class _Terminated(BaseException):
    pass


def _on_signal(signum, frame):
    raise _Terminated("signal %d" % signum)


class RawFrames:
    """Lazy frame sequence for the stock save_to: frame i = (u + 0.5) / 65535 (float32) of the dumped uint16 u."""

    def __init__(self, path, n, h, w):
        import numpy as np
        self._np = np
        self._mm = np.memmap(path, dtype="<u2", mode="r", shape=(n, h, w, 3))
        self.shape = (n, h, w, 3)
        self.ndim = 4
        self.served = 0

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        import torch
        for i in range(self.shape[0]):
            u = torch.from_numpy(self._np.asarray(self._mm[i], dtype=self._np.float32))
            self.served += 1
            yield (u + 0.5) / 65535


def stock_save(frames, fps, out_part, metadata, root):
    """The CreateVideo(images, fps) + SaveVideo(format=auto, codec=prores) encode of add_master, from tree `root`."""
    if root not in sys.path:
        sys.path.insert(0, root)
    from comfy_api.latest import InputImpl, Types
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=None, frame_rate=Fraction(fps)),
                                          bit_depth=8, color_space="sRGB", chroma_subsampling=None)
    video.save_to(out_part, format=Types.VideoContainer("mov"), codec=Types.VideoCodec("prores"), metadata=metadata,
                  crf=None)


def count_packets(path):
    """Video packets with payload (PyAV demux, no decode; ProRes is intra-only: one packet = one frame)."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        return sum(1 for p in c.demux(s) if p.size)


def _say(msg):
    print("%s [finalize %d] %s" % (utc(), os.getpid(), msg), flush=True)


def finalize(job_path):
    """Run one job. Returns the exit code (see RC_*)."""
    d = os.path.dirname(os.path.realpath(job_path))
    lock_p, fail_p = os.path.join(d, LOCK_NAME), os.path.join(d, FAILED_NAME)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, _on_signal)
    lock_fd = os.open(lock_p, os.O_RDWR | os.O_CREAT, 0o644)
    t_lock = time.time()
    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() - t_lock > LOCK_WAIT_S:
                _say("lock %s held by another finalizer for %ds: not touching this job" % (lock_p, LOCK_WAIT_S))
                os.close(lock_fd)
                return RC_BUSY
            time.sleep(0.2)
    job, part, rc, t0 = None, None, RC_ERR, time.time()
    try:
        job = read_json(job_path)
        if not isinstance(job, dict):
            raise RuntimeError("unreadable job file %s" % job_path)
        _say("job %s unit %s" % (job_path, job.get("unit")))
        out, expect = job["out"], int(job["expect_frames"])
        part = out + ".part"
        side = read_json(job["raw_json"])
        if not isinstance(side, dict):
            rc = RC_RAW
            raise RuntimeError("raw sidecar %s missing or unreadable" % job["raw_json"])
        raw, n, h, w = side["raw"], int(side["frames"]), int(side["height"]), int(side["width"])
        if raw != job.get("raw"):
            rc = RC_RAW
            raise RuntimeError("sidecar raw %s != job raw %s" % (raw, job.get("raw")))
        size = os.path.getsize(raw) if os.path.exists(raw) else -1
        if n != expect or size != n * h * w * 6 or int(side.get("frame_bytes", -1)) != h * w * 6:
            rc = RC_RAW
            raise RuntimeError("raw file does not hold the expected master: %d bytes (= %.3f frames of %dx%d), sidecar "
                               "%d frames, expected %d" % (size, size / float(h * w * 6), w, h, n, expect))
        remove(part)
        frames = RawFrames(raw, n, h, w)
        stock_save(frames, float(side["fps"]), part, side.get("metadata"),
                   job.get("comfy_root") or side.get("comfy_root") or comfy_root())
        enc_s = time.time() - t0
        if frames.served != n:
            raise RuntimeError("encoder consumed %d of %d frames" % (frames.served, n))
        fsync_path(part)
        got = count_packets(part)
        if got != expect:
            rc = RC_COUNT
            raise RuntimeError("frame count mismatch: %d packets in %s, expected %d" % (got, part, expect))
        os.replace(part, out)
        part = None
        fsync_path(os.path.dirname(out), directory=True)
        remove(job_path)   # from here on the shot is "missing" until done_json lands (safe: it is redone, never lost)
        done = job.get("done_json")
        if done:
            data = dict(done["data"], encode_seconds=round(enc_s, 1), dump_seconds=side.get("dump_seconds"),
                        finalized_utc=utc(), finalizer=VERSION)
            write_json_atomic(done["path"], data)   # the completion marker of the caller (win.json)
        for p in (raw, job["raw_json"]):
            remove(p)
        remove(fail_p)
        _say("OK %s: %d frames, encode %.1fs, total %.1fs" % (out, got, enc_s, time.time() - t0))
        return RC_OK
    except BaseException as e:  # noqa: BLE001 - every failure ends in ENCODE_FAILED with the raw file kept
        if isinstance(e, _Terminated):
            rc = RC_TERM
        reason = "%s: %s" % (type(e).__name__, e)
        _say("FAILED rc=%d %s\n%s" % (rc, reason, traceback.format_exc()))
        try:
            if part:
                remove(part)
            mark_failed(d, reason, job, rc)
        except BaseException:  # noqa: BLE001
            _say("could not write %s:\n%s" % (fail_p, traceback.format_exc()))
        return rc
    finally:
        os.close(lock_fd)


def main(argv):
    if len(argv) == 3 and argv[1] == "finalize":
        here = os.path.dirname(os.path.realpath(__file__))
        sys.path[:] = [p for p in sys.path if os.path.realpath(p or ".") != here]   # no shadowing from the node dir
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        return finalize(argv[2])
    print("usage: prores_async.py finalize <shot_dir>/finalize.json", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
