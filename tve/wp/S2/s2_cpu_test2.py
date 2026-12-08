# -*- coding: utf-8 -*-
"""S2/S1.4 CPU tests of the redesigned async master (raw dump node + finalizer unit + sr4k.py + verify_masters.py).
No GPU: CUDA_VISIBLE_DEVICES empty; run under `taskset -c 32-35 nice -n 19`; finalizer units get AllowedCPUs=32-35,
Nice=19, CPUWeight=1. Stock encoder imported read-only from /opt/ai/ComfyUI (-B, no bytecode written).
usage (root, venv python): python -B s2_cpu_test2.py WORKDIR
Prints CHECK <name> PASS|FAIL <details> and at the end S2_CPU2 PASS|FAIL k/n.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

S2 = "/data/ep01/ops4k/S2"
S1 = "/data/ep01/ops4k/S1"
NODE = S2 + "/node/prores_async.py"
SR4K = S1 + "/sr4k.py"
VERIFY = S1 + "/verify_masters.py"
COMFY = "/opt/ai/ComfyUI"
VENV = "/data/ai-venv-cu130/bin/python"
RAWT = "/dev/shm/cmp50sr_t2"
REAL = "/data/ep01/sr4k/014/sr.mov"
PROPS = ["Nice=19", "CPUWeight=1", "AllowedCPUs=32-35", "MemoryMax=6G", "RuntimeMaxSec=900", "TimeoutStopSec=20"]
os.environ["CMP50_RAW_ROOTS"] = RAWT
sys.path.insert(0, COMFY)
RES = []


def check(name, ok, detail=""):
    RES.append(bool(ok))
    print("CHECK %-70s %s  %s" % (name, "PASS" if ok else "FAIL", str(detail)[:900]), flush=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pa = load(NODE, "pa_t2")
os.environ["SR4K_RAW_DIR"] = RAWT
sr = load(SR4K, "sr4k_t2")


def real_frames(n):
    import av
    import numpy as np
    import torch
    out = []
    with av.open(REAL) as c:
        for i, f in enumerate(c.decode(video=0)):
            out.append(torch.from_numpy(f.to_ndarray(format="rgb48le").astype(np.float32) / 65535.0))
            if len(out) >= n:
                break
    return torch.stack(out)


def packet_md5s(path):
    import av
    with av.open(path) as c:
        return [hashlib.md5(bytes(p)).hexdigest() for p in c.demux(video=0) if p.size]


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def probe_fields(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=codec_name,profile,codec_tag_string,pix_fmt,width,height,r_frame_rate,color_range,"
                          "color_space,color_transfer,color_primaries,bits_per_raw_sample,nb_read_packets",
                          "-of", "json", path], capture_output=True, text=True).stdout
    return json.loads(out)["streams"][0]


def framemd5(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True, text=True).stdout
    return [ln.split(",")[-1].strip() for ln in out.splitlines() if ln and not ln.startswith("#")]


def stock_save(images, out, md):
    from fractions import Fraction
    from comfy_api.latest import InputImpl, Types
    v = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=None, frame_rate=Fraction(60.0)),
                                      bit_depth=8, color_space="sRGB", chroma_subsampling=None)
    v.save_to(out, format=Types.VideoContainer("mov"), codec=Types.VideoCodec("prores"), metadata=md, crf=None)


def make_job(d, base, side, expect, unit="inline", done=True, launched_ts=None):
    os.makedirs(d, exist_ok=True)
    job = {"version": 1, "key": os.path.basename(d), "gpu": 9, "raw": side["raw"], "raw_json": base + ".json",
           "out": d + "/sr.mov", "expect_frames": expect, "unit": unit, "launched_utc": pa.utc(),
           "launched_ts": time.time() if launched_ts is None else launched_ts, "comfy_root": COMFY,
           "finalizer": NODE, "python": VENV}
    if done:
        job["done_json"] = {"path": d + "/win.json", "data": {"test": True}}
    jp = os.path.join(d, pa.JOB_NAME)
    pa.write_json_atomic(jp, job)
    return jp


def run_inline(jp):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([VENV, "-B", NODE, "finalize", jp], env=env, capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr)[-1500:]


def unit_gone(unit, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pa.unit_state(unit) in ("inactive", "failed", "", "unknown"):
            return True
        time.sleep(0.5)
    return False


def holder(lock_path, seconds):
    """A helper process holding the flock (as a live finalizer would)."""
    code = ("import fcntl,os,time,sys;fd=os.open(sys.argv[1],os.O_RDWR|os.O_CREAT,0o644);"
            "fcntl.flock(fd,fcntl.LOCK_EX);print('HELD',flush=True);time.sleep(float(sys.argv[2]))")
    p = subprocess.Popen([sys.executable, "-c", code, lock_path, str(seconds)], stdout=subprocess.PIPE, text=True)
    p.stdout.readline()
    return p


def main(work):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(RAWT, ignore_errors=True)
    os.makedirs(work)
    os.makedirs(RAWT)
    print("start %s load %s" % (pa.utc(), open("/proc/loadavg").read().strip()), flush=True)
    print("md5 node %s sr4k %s verify %s" % (file_md5(NODE), file_md5(SR4K), file_md5(VERIFY)), flush=True)

    # C1 exact round trip of the finalizer's float frames through the stock quantizer, all 65536 values
    u = torch.arange(65536, dtype=torch.int64).to(torch.float32)
    x = (u + 0.5) / 65535
    back = (x.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
    check("C1 (u+0.5)/65535 -> stock quantizer == u for all 65536 u", bool((back == np.arange(65536)).all()),
          "mismatches %d" % int((back != np.arange(65536)).sum()))
    x0 = u / 65535
    back0 = (x0.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
    print("INFO C1 plain u/65535 (no +0.5): %d of 65536 values change (fact, not a gate)"
          % int((back0 != np.arange(65536)).sum()), flush=True)
    x1 = (u - 0.5) / 65535
    back1 = (x1.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
    check("C1 NEG (u-0.5)/65535 must lose values (the check can fail)", int((back1 != np.arange(65536)).sum()) > 60000,
          "mismatches %d" % int((back1 != np.arange(65536)).sum()))

    # C2 interface / validation
    node = pa.Cmp50ProResRaw()
    it = pa.Cmp50ProResRaw.INPUT_TYPES()
    check("C2 node interface images/fps/path + hidden prompt/extra_pnginfo, output node",
          list(it["required"]) == ["images", "fps", "path"] and pa.Cmp50ProResRaw.OUTPUT_NODE and
          it["hidden"] == {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}, it)
    small = torch.rand(2, 16, 32, 3)
    for bad, why in (("rel/x", "relative"), ("/tmp/x", "outside roots"), (RAWT + "/a b", "bad name")):
        try:
            pa.dump(small, 60, bad)
            check("C2 NEG dump refuses %s path" % why, False, bad)
        except ValueError as e:
            check("C2 NEG dump refuses %s path" % why, True, e)
    try:
        pa.dump(torch.rand(2, 16, 32, 4), 60, RAWT + "/alpha")
        check("C2 NEG dump refuses 4-channel images", False)
    except ValueError as e:
        check("C2 NEG dump refuses 4-channel images", True, e)

    # C3 bit identity: stock SaveVideo encode vs node dump + finalizer, real master frames (19) and random frames
    md = {"workflow": {"t": 1}, "prompt": {"1": {"class_type": "X", "inputs": {}}}}
    sets = {"real19": real_frames(19), "rand6": torch.rand(6, 1440, 2560, 3, generator=torch.Generator().manual_seed(5))}
    keep = {}
    for name, imgs in sets.items():
        d = os.path.join(work, "root", name)
        os.makedirs(d)
        stock = os.path.join(work, name + "_stock.mov")
        t0 = time.time()
        stock_save(imgs, stock, md)
        t_stock = time.time() - t0
        base = os.path.join(RAWT, "t2_" + name)
        res = node.run(imgs, 60.0, base, prompt=md["prompt"], extra_pnginfo={"workflow": md["workflow"]})
        side = pa.read_json(base + ".json")
        check("C3 %s node.run -> sidecar frames %d, metadata as SaveVideo" % (name, imgs.shape[0]),
              side["frames"] == imgs.shape[0] and side["metadata"] == md and res["ui"]["text"][0] == base + ".json",
              {k: side[k] for k in ("frames", "dump_seconds", "dump_s_per_frame", "bytes")})
        jp = make_job(d, base, side, imgs.shape[0])
        rc, log = run_inline(jp)
        out = d + "/sr.mov"
        ok_files = rc == 0 and os.path.exists(out) and not os.path.exists(out + ".part") and \
            not os.path.exists(base + ".rgb48") and not os.path.exists(base + ".json") and \
            not os.path.exists(jp) and not os.path.exists(d + "/ENCODE_FAILED")
        wj = pa.read_json(d + "/win.json") or {}
        check("C3 %s finalizer rc 0: sr.mov, win.json last, raw + job removed" % name,
              ok_files and wj.get("test") is True and "encode_seconds" in wj, "rc=%d win=%s log=%s" % (
                  rc, wj, log[-300:] if rc else ""))
        st = pa.job_state(d)
        check("C3 %s job_state after success = none" % name, st[0] == "none", st)
        if rc != 0:
            continue
        pm_s, pm_n = packet_md5s(stock), packet_md5s(out)
        check("C3 %s bitstream identical (packet md5, %d packets)" % (name, len(pm_s)), pm_s == pm_n and len(pm_s) ==
              imgs.shape[0], [len(pm_s), len(pm_n), sum(a != b for a, b in zip(pm_s, pm_n))])
        fs, fn = probe_fields(stock), probe_fields(out)
        check("C3 %s ffprobe fields identical (pix_fmt, profile, tags, rate)" % name, fs == fn, fn)
        f5s, f5n = framemd5(stock), framemd5(out)
        check("C3 %s decoded frames identical (framemd5)" % name, f5s == f5n and len(f5s) == imgs.shape[0],
              [len(f5s), len(f5n)])
        check("C3 %s whole file md5 identical (same metadata too)" % name, file_md5(stock) == file_md5(out),
              [file_md5(stock)[:12], file_md5(out)[:12], "stock encode %.1fs, finalizer encode %ss" % (
                  t_stock, wj.get("encode_seconds"))])
        keep[name] = (out, imgs)
    # C3 NEG: the comparison sees a 1-LSB change in one frame
    if "rand6" in keep:
        imgs = keep["rand6"][1].clone()
        imgs[3, 100:140, 200:260, :] += 2.0 / 65535
        d = os.path.join(work, "root", "neg")
        base = os.path.join(RAWT, "t2_neg")
        side = pa.dump(imgs, 60.0, base, metadata=md)
        rc, log = run_inline(make_job(d, base, side, 6))
        pm_a, pm_b = packet_md5s(keep["rand6"][0]), packet_md5s(d + "/sr.mov") if rc == 0 else []
        check("C3 NEG altered frame 3 -> exactly that packet differs", rc == 0 and
              [i for i, (a, b) in enumerate(zip(pm_a, pm_b)) if a != b] == [3], [rc, len(pm_b)])

    # C4 dump time per master frame at 2560x1440 (gate: <= 0.08 s/frame), 4 torch threads
    big = keep.get("real19", (None, sets["real19"]))[1]
    imgs = big.repeat(4, 1, 1, 1)[:72].contiguous()
    base = os.path.join(RAWT, "t2_speed")
    t0 = time.time()
    side = pa.dump(imgs, 60.0, base, metadata=md)
    dt = time.time() - t0
    check("C4 dump 72 frames 2560x1440: s/frame <= 0.08", side["dump_s_per_frame"] <= 0.08,
          "dump %.2fs = %.4f s/frame (sidecar %s), %.0f MB/s" % (dt, dt / 72, side["dump_s_per_frame"],
                                                                 side["bytes"] / 1e6 / dt))
    for p in (base + ".rgb48", base + ".json"):
        pa.remove(p)
    del imgs

    # C5 raw dump one frame short -> refused, ENCODE_FAILED, raw kept, no output
    d = os.path.join(work, "root", "short")
    base = os.path.join(RAWT, "t2_short")
    side = pa.dump(sets["rand6"], 60.0, base, metadata=md)
    with open(base + ".rgb48", "r+b") as f:
        f.truncate(5 * side["frame_bytes"])
    jp = make_job(d, base, side, 6)
    rc, log = run_inline(jp)
    fm = pa.read_json(d + "/ENCODE_FAILED") or {}
    check("C5 NEG raw one frame short -> rc 4, ENCODE_FAILED, raw kept, no sr.mov/.part, job kept",
          rc == pa.RC_RAW and fm.get("rc") == pa.RC_RAW and os.path.exists(base + ".rgb48") and
          not os.path.exists(d + "/sr.mov") and not os.path.exists(d + "/sr.mov.part") and os.path.exists(jp),
          "rc=%d reason=%s" % (rc, fm.get("reason")))
    check("C5 job_state = failed", pa.job_state(d)[0] == "failed", pa.job_state(d))

    # C6/C7 kill a running finalizer unit (SIGTERM -> marker by itself; SIGKILL -> dead, marked by the checker)
    long_imgs = sets["rand6"][:1].expand(150, -1, -1, -1)
    for sig in ("SIGTERM", "SIGKILL"):
        d = os.path.join(work, "root", "kill_" + sig)
        base = os.path.join(RAWT, "t2_kill_" + sig)
        side = pa.dump(long_imgs, 60.0, base, metadata=md)
        unit = "sr4kfin-t2-%s-%d" % (sig.lower(), int(time.time() * 1000))
        jp = make_job(d, base, side, 150, unit=unit, launched_ts=time.time() - 300)
        pa.launch(jp, unit, VENV, NODE, props=PROPS)
        part, grown, t0 = d + "/sr.mov.part", False, time.time()
        while time.time() - t0 < 90:
            if os.path.exists(part) and os.path.getsize(part) > 20e6:
                grown = True
                break
            time.sleep(0.25)
        st_run = pa.job_state(d)
        subprocess.run(["systemctl", "kill", "--signal=" + sig, unit])
        gone = unit_gone(unit)
        fm = pa.read_json(d + "/ENCODE_FAILED")
        common = grown and gone and os.path.exists(base + ".rgb48") and not os.path.exists(d + "/sr.mov") and \
            (sig == "SIGKILL" or not os.path.exists(part))
        if sig == "SIGTERM":
            check("C6 NEG SIGTERM mid-encode -> ENCODE_FAILED rc 143 by the finalizer, raw kept, no sr.mov/.part",
                  common and fm is not None and fm.get("rc") == pa.RC_TERM,
                  "running state %s; grown=%s gone=%s marker=%s" % (st_run[0], grown, gone, fm and fm.get("reason")))
            check("C6 job_state while running = active, after = failed", st_run[0] == "active" and
                  pa.job_state(d)[0] == "failed", [st_run[0], pa.job_state(d)[0]])
        else:
            st = pa.job_state(d)
            check("C7 NEG SIGKILL mid-encode -> no marker, job_state dead, raw kept, no sr.mov (.part left)",
                  common and fm is None and st[0] == "dead", "running %s; after %s; part %s" % (
                      st_run[0], st[:1], os.path.exists(part)))
            buf = []
            orig = print

            def cap(*a, **k):
                buf.append(" ".join(str(x) for x in a))
            sr.print = cap
            busy = sr.async_state("901", d, pa)
            sr.print = orig
            check("C7 sr4k.async_state on the dead job: render (None), warned, marker+job+raw cleaned",
                  busy is None and any("ENCODE_FAILED" in b for b in buf) and not os.path.exists(base + ".rgb48")
                  and not os.path.exists(jp) and not os.path.exists(d + "/ENCODE_FAILED") and
                  not os.path.exists(part), buf)

    # C8 a shot with a live finalizer: sr4k says "in progress" and does not render (also in sync mode)
    d = os.path.join(work, "root", "inprog", "040")
    os.makedirs(d)
    pa.write_json_atomic(d + "/finalize.json", {"unit": "sr4kfin-nonexistent-1", "launched_ts": time.time() - 999})
    h = holder(d + "/finalize.lock", 60)
    busy = sr.async_state("040", d, pa)
    check("C8 async_state with the lock held -> in progress", busy is not None and "lock held" in busy, busy)
    fake = os.path.join(work, "faketree", "custom_nodes", "cmp50_turing")
    os.makedirs(fake)
    shutil.copy2(NODE, fake + "/prores_async.py")
    for mode in ("async", "sync"):
        env = dict(os.environ, SR4K_ROOT=os.path.join(work, "root", "inprog"), SR4K_MASTER=mode,
                   SR4K_COMFY_ROOT=os.path.join(work, "faketree"), SR4K_CHUNK="21/1", CUDA_VISIBLE_DEVICES="")
        r = subprocess.run(["python3", "-B", SR4K, "2", "7b", "1024", "40"], env=env, capture_output=True, text=True,
                           timeout=120)
        o = r.stdout + r.stderr
        check("C8 sr4k.py %s on a shot with a live finalizer -> 'SKIP 040 in progress', no graph" % mode,
              r.returncode == 0 and "SKIP 040 in progress" in o and "SR4K_DONE" in o and "CHUNKS" not in o, o[-400:])
    h.kill()
    h.wait()
    st = pa.job_state(d)
    check("C8 NEG same shot after the holder died (old launch, no unit) -> dead", st[0] == "dead", st)

    # C9 verify_masters: good shot passes; dropped frame, marker, live job, leftover raw each fail
    vroot, vwan = os.path.join(work, "vroot"), os.path.join(work, "vwan")
    os.makedirs(os.path.join(vwan, "901"))
    open(os.path.join(vwan, "901", "master.mov"), "w").write("x")
    plan_p = os.path.join(work, "vplan.json")
    json.dump({"901": [4, 6]}, open(plan_p, "w"))
    vd = os.path.join(vroot, "901")
    os.makedirs(vd)
    shutil.copy2(keep["real19"][0], vd + "/sr.mov")
    win = {"plan": [4, 6], "src": [0, 7], "model": "7b", "tile": "1024", "chunk": "21/1",
           "master_mtime": os.path.getmtime(os.path.join(vwan, "901", "master.mov"))}
    json.dump(win, open(vd + "/win.json", "w"))
    shutil.rmtree(RAWT)
    os.makedirs(RAWT)

    def verify(*extra):
        r = subprocess.run(["python3", "-B", VERIFY, "--shots", "901", "--root", vroot, "--plan", plan_p, "--wan", vwan,
                            "--chunk", "21/1", "--raw-dir", RAWT, "--comfy-root", os.path.join(work, "faketree")]
                           + list(extra), capture_output=True, text=True, timeout=120)
        return r.returncode, (r.stdout + r.stderr).strip()

    rc, o = verify()
    check("C9 verify_masters on a complete shot -> PASS rc 0", rc == 0 and "VERIFY PASS" in o, o[-300:])
    import av
    with av.open(vd + "/sr.mov") as src, av.open(vd + "/drop.mov", "w", format="mov") as dst:
        s_in = src.streams.video[0]
        s_out = dst.add_stream_from_template(template=s_in)
        for i, pkt in enumerate(p for p in src.demux(s_in) if p.size):
            if i == 9:
                continue
            pkt.stream = s_out
            dst.mux(pkt)
    os.replace(vd + "/sr.mov", vd + "/sr.good")
    os.replace(vd + "/drop.mov", vd + "/sr.mov")
    rc, o = verify()
    check("C9 NEG master with one frame dropped -> FAIL", rc == 1 and "18 frames" in o, o[-300:])
    os.replace(vd + "/sr.good", vd + "/sr.mov")
    pa.write_json_atomic(vd + "/ENCODE_FAILED", {"reason": "test"})
    rc, o = verify()
    check("C9 NEG ENCODE_FAILED marker -> FAIL", rc == 1 and "failed" in o, o[-300:])
    os.remove(vd + "/ENCODE_FAILED")
    pa.write_json_atomic(vd + "/finalize.json", {"unit": "x", "launched_ts": time.time() - 999})
    h = holder(vd + "/finalize.lock", 30)
    rc, o = verify()
    check("C9 NEG live finalizer (lock held) -> FAIL", rc == 1 and "active" in o, o[-300:])
    h.kill()
    h.wait()
    rc, o = verify()
    check("C9 NEG dead job (no marker) -> FAIL (reported dead)", rc == 1 and "dead" in o, o[-300:])
    rc, o = verify("--mark-dead")
    check("C9 --mark-dead writes ENCODE_FAILED for the dead job", rc == 1 and os.path.exists(vd + "/ENCODE_FAILED"),
          o[-200:])
    for x in ("finalize.json", "finalize.lock", "ENCODE_FAILED"):
        pa.remove(os.path.join(vd, x))
    open(os.path.join(RAWT, "orphan.rgb48"), "wb").write(b"0" * 10)
    rc, o = verify()
    check("C9 NEG leftover raw file in the raw dir -> FAIL (global)", rc == 1 and "not empty" in o, o[-300:])
    os.remove(os.path.join(RAWT, "orphan.rgb48"))
    rc, o = verify()
    check("C9 clean again -> PASS", rc == 0 and "VERIFY PASS" in o, o[-200:])

    # C10 back-pressure before a shot (sr4k.wait_for_shm)
    sr.RAW_DIR, sr.RAW_MAX, sr.WAIT_MAX = RAWT, 10 ** 9, 6
    with open(os.path.join(RAWT, "fake.rgb48"), "wb") as f:
        f.truncate(int(1.5e9))
    others = pa.active_units()
    why = sr.wait_for_shm("901", 10 ** 6, pa)
    check("C10 over the byte limit, no finalizer active -> sync fallback at once", others == [] and why and
          "no active finalizer" in why, [others, why])
    dummy = "sr4kfin-t2dummy-%d" % int(time.time() * 1000)
    subprocess.run(["systemd-run", "--unit=" + dummy, "--collect", "--quiet", "-p", "AllowedCPUs=35", "sleep", "40"])
    t0 = time.time()
    why = sr.wait_for_shm("901", 10 ** 6, pa)
    check("C10 over the limit with a finalizer active -> waits WAIT_MAX then sync", why and "waited 6s" in why and
          5.5 < time.time() - t0 < 12, [why, round(time.time() - t0, 1)])
    threading.Timer(3.0, lambda: os.remove(os.path.join(RAWT, "fake.rgb48"))).start()
    sr.WAIT_MAX = 60
    t0 = time.time()
    why = sr.wait_for_shm("901", 10 ** 6, pa)
    check("C10 raw freed while waiting -> goes on async (None) after ~3 s", why is None and 2.5 < time.time() - t0 < 8,
          [why, round(time.time() - t0, 1)])
    t0 = time.time()
    why = sr.wait_for_shm("901", 40 * 10 ** 9, pa)
    check("C10 free /dev/shm < 2 x shot dump -> waits (finalizer active) then sync", why and "need 2 x 40.0" in why,
          [why, round(time.time() - t0, 1)])
    subprocess.run(["systemctl", "stop", dummy])

    # C11 a second finalizer on the same job gives up on the lock without touching the job
    d = os.path.join(work, "root", "busy")
    base = os.path.join(RAWT, "t2_busy")
    side = pa.dump(sets["rand6"], 60.0, base, metadata=md)
    jp = make_job(d, base, side, 6)
    h = holder(d + "/finalize.lock", 40)
    t0 = time.time()
    rc, log = run_inline(jp)
    h.kill()
    h.wait()
    check("C11 NEG lock held by another finalizer -> rc 75 after ~15 s, no marker, job + raw untouched",
          rc == pa.RC_BUSY and not os.path.exists(d + "/ENCODE_FAILED") and os.path.exists(jp) and
          os.path.exists(base + ".rgb48"), "rc=%d %.1fs" % (rc, time.time() - t0))
    rc, log = run_inline(jp)
    check("C11 same job after the holder is gone -> rc 0", rc == 0 and os.path.exists(d + "/sr.mov"), rc)

    left = sorted(os.listdir(RAWT))
    check("C12 raw test dir empty at the end (no leaks from finalizers)", left == [], left)
    shutil.rmtree(RAWT, ignore_errors=True)
    n_ok = sum(RES)
    print("S2_CPU2 %s %d/%d" % ("PASS" if n_ok == len(RES) else "FAIL", n_ok, len(RES)), flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
