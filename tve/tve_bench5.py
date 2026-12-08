"""TVE v5 gate (K1) and ablation ladder. One free GPU, ComfyUI venv, as root inside a GPU window.

usage:
  tve_bench5.py gate   V4_DIR V5_DIR CUBIN_DIR [--deadline SEC] [--reps N]
  tve_bench5.py ladder V4_DIR V5_DIR LADDER_CUBIN [--reps N]          (speed only; after the EP01 run)
  V4_DIR    v4 runtime: tve.py + tve_conv.cubin (/home/lmserver/tve4 = the installed prod binary, md5 8c72467b)
  V5_DIR    v5 runtime: tve.py + tve_conv_v5.cubin
  CUBIN_DIR gate-only cubins: v5_order0.cubin (positive control), v5_kswap.cubin (negative control)

gate - the 10 decoder shapes of tve_bench4.py (two of them ragged: 37x101, 45x77), every variant ("", e, w, we) and
both rasters; bit equality = torch.equal against the v4 output of the same variant and raster:
  D0  v4 twice -> equal (determinism; without it nothing below means anything)
  E1  v5 tve5c_* (channels_last filter, the prod default path) == v4
  E2  v5 tve5_* (K-2 table, prebuilt) == v4;  E3  v5 auto path with the cache on (2nd call reads the cached table) == v4
  P1  order-0 cubin (tve5c_ = v4 source order, tve5_ = K-2 only) == v4
  R1  fp32 reference on the small shapes: rms error of v4 = of v5 (sanity: the outputs are a convolution at all)
  N1  NEG kswap cubin (k 8-15 before k 0-7), both families -> != v4
  N2  NEG K-2 table with two 32-channel slices of one tap row swapped -> != v4
  N3  NEG one tap dropped from the filter -> != v4;  N4 NEG input shifted by one pixel -> != v4
  N5  NEG a frame / out / table view 2 bytes off -> ValueError (no launch), then a normal call still == v4
  N6  NEG the v4 cubin given to the v5 runtime -> RuntimeError (kernel names differ)
  S*  speed per shape, default raster, variant e: v4 | v5 tve5c | v5 K-2 prebuilt table | v5 K-2 with a permute per
      call; REPS (default 3) interleaved repeats, TF median and spread (max-min)/median. Gate: tve5c (same
      instructions as v4) within the measured spread of v4 or 3 % whichever is larger; K-2 reported, not gated.
ladder - REVIEW-LEAD 1.2 R0..R5 on 128->128 3x3x3 1440x2560 and 512->512 3x3x3 360x640, next to the real v4 "e" and
v5 tve5c_e / tve5_e kernels; R5 (= v4 e) must run at the real v4 e speed +-5 %, else the ladder measures something else.
Prints lines "GATE <id> PASS|FAIL ..." / "LADDER ..." and a final K1_GATE ALL_PASS / SOME_FAIL.
"""
import ctypes
import importlib.util
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
T0 = time.time()
MODE = sys.argv[1]
A = [a for a in sys.argv[2:] if not a.startswith("--")]


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


DEADLINE = opt("--deadline", 1e9)
REPS = opt("--reps", 3)
DRY = "--cpu-dry" in sys.argv  # no GPU: fake driver, the "kernel" is a CPU conv read from the raw pointers (harness test)
dev = torch.device("cpu" if DRY else "cuda")
CL = torch.channels_last_3d
RESULTS = []


def check(gid, ok, detail=""):
    RESULTS.append((gid, bool(ok)))
    print("GATE %-58s %s  %s" % (gid, "PASS" if ok else "FAIL", detail), flush=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V4 = load(os.path.join(A[0], "tve.py"), "tve4_rt")
V5 = load(os.path.join(A[1], "tve.py"), "tve5_rt")
if DRY:  # the fake driver lives in the K1 work dir (tve/wp/K1/tve_fake.py, server /data/ep01/ops4k/K1/)
    tve_fake = load(os.environ.get("TVE_FAKE", "/data/ep01/ops4k/K1/tve_fake.py"), "tve_fake")
    tve_fake.install(V4, V5, torch)
    torch.cuda.synchronize = lambda *a: None
    torch.cuda.empty_cache = lambda *a: None
    torch.cuda.max_memory_allocated = lambda *a: 0
    torch.cuda.current_stream = lambda *a: tve_fake.STREAM
print("torch", torch.__version__, "CPU DRY RUN" if DRY else torch.cuda.get_device_name(0), "| v4", V4.__file__,
      "| v5", V5.__file__, "| v5 K2 budget", V5.K2_CACHE_BYTES, flush=True)
if not DRY:
    free, total = torch.cuda.mem_get_info()
    print("GPU used at start %.2f GiB of %.2f" % ((total - free) / 2 ** 30, total / 2 ** 30), flush=True)


def timeit(fn, reps):
    if DRY:
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t) * 1000 / reps
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def frames_padded(c, kt, h, w):
    x = torch.zeros(1, c, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = torch.randn(1, c, kt, h, w, device=dev).to(torch.float16)
    return x


SHAPES = [  # Cin, Cout, KT, H, W, residual (= tve_bench4.py)
    (128, 128, 1, 256, 384, True),
    (512, 512, 3, 96, 160, False),
    (256, 256, 1, 720, 1280, True),
    (128, 128, 1, 1440, 2560, False),
    (128, 128, 1, 1440, 2560, True),
    (512, 512, 3, 360, 640, True),
    (512, 512, 1, 360, 640, False),
    (256, 128, 1, 1440, 2560, False),
    (128, 128, 1, 37, 101, True),
    (256, 256, 3, 45, 77, True),
]
VARS = ["", "e", "w", "we"]
if DRY:  # same channel configurations, small frames (the fake kernel is a CPU conv)
    SHAPES = [(ci, co, kt, h, w, r) for (ci, co, kt, _, _, r), (h, w) in
              zip(SHAPES, [(12, 20), (6, 10), (9, 16), (14, 26), (14, 26), (6, 10), (6, 10), (14, 26), (5, 13),
                           (5, 7)])]


def offset_view(t):
    """same shape and strides, data_ptr 2 bytes past a 16-byte boundary"""
    span = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
    buf = torch.empty(span + 64, dtype=t.dtype, device=t.device)
    v = buf.as_strided(t.shape, t.stride(), storage_offset=1)
    v.copy_(t)
    return v


def gate():
    cub = A[2]
    order0, kswap = os.path.join(cub, "v5_order0.cubin"), os.path.join(cub, "v5_kswap.cubin")
    torch.manual_seed(4321)
    tot = {k: [0, 0] for k in ("D0", "E1", "E2", "E3", "P1", "N1", "N2", "N3", "N4")}
    speed_inputs = []
    for cin, cout, kt, h, w, use_res in SHAPES:
        tag = "%d->%d kt%d %dx%d%s" % (cin, cout, kt, h, w, " +res" if use_res else "")
        x = frames_padded(cin, kt, h, w)
        wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
        wcl = wt.contiguous(memory_format=CL)
        b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
        res = ((torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL)
               if use_res else None)
        fr = [x[:, :, i:i + 1] for i in range(kt)]
        tb = V5.table_from(wcl)
        ref4 = {}
        bad = []

        def cnt(key, ok, what):
            tot[key][0] += int(bool(ok))
            tot[key][1] += 1
            if not ok:
                bad.append("%s:%s" % (key, what))

        for v in VARS:
            for r in (0, 1):
                y4 = V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, raster=r, variant=v)
                y4b = V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, raster=r, variant=v)
                cnt("D0", torch.equal(y4, y4b), "%s/r%d" % (v or "v3", r))
                del y4b
                kw = dict(residual=res, filter_cl=wcl, raster=r, variant=v)
                cnt("E1", torch.equal(V5.conv3x3(fr, wt, b, k2=False, **kw), y4), "%s/r%d" % (v or "v3", r))
                cnt("E2", torch.equal(V5.conv3x3(fr, wt, b, filter_k2=tb, **kw), y4), "%s/r%d" % (v or "v3", r))
                cnt("P1", torch.equal(V5.conv3x3(fr, wt, b, k2=False, cubin=order0, **kw), y4)
                    and torch.equal(V5.conv3x3(fr, wt, b, filter_k2=tb, cubin=order0, **kw), y4),
                    "%s/r%d" % (v or "v3", r))
                if (v, r) == ("e", 0):
                    ref4[(v, r)] = y4
        # the default path with the K-2 cache on: 1st call tve5c (seen), 2nd call admits and reads the cached table
        saved = (V5.K2_CACHE_BYTES, V5.K2_R1_GAIN)
        V5.K2_CACHE_BYTES, V5.K2_R1_GAIN = 1 << 30, 1.0
        y4e = V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl)
        a1 = V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl)
        a2 = V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl)
        info = V5.k2_cache_info()
        cnt("E3", torch.equal(a1, y4e) and torch.equal(a2, y4e) and info["entries"] == 1, "cache %s" % info)
        V5.clear_cache()
        V5.K2_CACHE_BYTES, V5.K2_R1_GAIN = saved
        del a1, a2
        # negative controls against v4 "e" with the default raster
        nk = [V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, k2=False, cubin=kswap),
              V5.conv3x3(fr, wt, b, residual=res, filter_k2=tb, cubin=kswap)]
        cnt("N1", not torch.equal(nk[0], y4e) and not torch.equal(nk[1], y4e), "kswap equal to v4")
        tbs = tb.clone()
        tbs[:, 0, 0, [0, 1]] = tbs[:, 0, 0, [1, 0]]
        cnt("N2", not torch.equal(V5.conv3x3(fr, wt, b, residual=res, filter_k2=tbs), y4e), "swapped table equal")
        wbad = wcl.clone()
        wbad[:, :, 0, 1, 1] = 0
        cnt("N3", not torch.equal(V5.conv3x3(fr, wbad, b, residual=res, filter_cl=wbad), y4e), "dropped tap equal")
        xs = torch.roll(x, shifts=1, dims=4).contiguous(memory_format=CL)
        cnt("N4", not torch.equal(V5.conv3x3([xs[:, :, i:i + 1] for i in range(kt)], wt, b, residual=res,
                                             filter_cl=wcl), y4e), "shifted equal")
        del nk, tbs, wbad, xs
        line = "%-30s D0 E1 E2 E3 P1 N1-4 %s" % (tag, "ok" if not bad else "BAD " + " ".join(bad[:6]))
        if h * w <= 40000:  # R1 sanity on the small shapes: both are a convolution
            ref = F.conv3d(x.float(), wt.float(), b.float())
            if use_res:
                ref += res.float()
            e4 = ((ref4[("e", 0)].float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            e5 = ((V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, raster=0).float() - ref).pow(2).mean().sqrt()
                  / ref.pow(2).mean().sqrt()).item()
            check("R1 %s fp32 ref rms v4 = v5, < 1e-3" % tag, e4 == e5 and e4 < 1e-3, "rms %.3e / %.3e" % (e4, e5))
            del ref
        print(line, flush=True)
        speed_inputs.append((tag, cin, cout, kt, h, w, use_res))
        del x, wt, wcl, b, res, fr, tb, ref4, y4, y4e
        torch.cuda.empty_cache()
    for k, name in (("D0", "v4 twice equal (determinism)"), ("E1", "v5 tve5c == v4 (all variants, rasters)"),
                    ("E2", "v5 tve5 K-2 table == v4 (all variants, rasters)"),
                    ("E3", "v5 auto path, cache on, cached table == v4"),
                    ("P1", "order-0 cubin (v4 order) == v4, both families"),
                    ("N1", "NEG kswap cubin != v4 (both families)"), ("N2", "NEG swapped table slices != v4"),
                    ("N3", "NEG dropped tap != v4"), ("N4", "NEG one-pixel shift != v4")):
        check("%s %s" % (k, name), tot[k][0] == tot[k][1], "%d/%d" % tuple(tot[k]))

    # N5 alignment + N6 cubin isolation on one small shape
    x = frames_padded(128, 1, 37, 101)
    wt = (torch.randn(128, 128, 1, 3, 3, device=dev) * 0.03).to(torch.float16).contiguous(memory_format=CL)
    fr = [x[:, :, :1]]
    msgs = []
    for what in ("frame", "out", "table"):
        try:
            if what == "frame":
                V5.conv3x3([offset_view(fr[0])], wt, filter_cl=wt)
            elif what == "out":
                V5.conv3x3(fr, wt, filter_cl=wt, out=offset_view(torch.empty(1, 128, 1, 37, 101, device=dev,
                                                                            dtype=torch.float16,
                                                                            memory_format=CL)))
            else:
                V5.conv3x3(fr, wt, filter_k2=offset_view(V5.table_from(wt)))
            msgs.append("%s: no error" % what)
        except ValueError as e:
            msgs.append("%s: ValueError" % what if "aligned" in str(e) else "%s: other ValueError %s" % (what, e))
    torch.cuda.synchronize()
    alive = torch.equal(V5.conv3x3(fr, wt, filter_cl=wt), V4.conv3x3(fr, wt, filter_cl=wt))
    check("N5 NEG 2-byte-offset frame/out/table -> ValueError, process alive", all(m.endswith(": ValueError")
                                                                                for m in msgs) and alive,
          "; ".join(msgs) + "; next call == v4: %s" % alive)
    try:
        V5.conv3x3(fr, wt, filter_cl=wt, cubin=os.path.join(A[0], "tve_conv.cubin"))
        check("N6 NEG v4 cubin in the v5 runtime -> RuntimeError", False, "no error")
    except RuntimeError as e:
        check("N6 NEG v4 cubin in the v5 runtime -> RuntimeError", "cuModuleGetFunction" in str(e), str(e)[:90])
    del x, wt, fr
    torch.cuda.empty_cache()

    # speed
    print("SPEED per shape (TF, default raster, variant e): median of %d interleaved repeats, spread=(max-min)/med"
          % REPS, flush=True)
    torch.manual_seed(99)
    worst = []
    for tag, cin, cout, kt, h, w, use_res in speed_inputs:
        if time.time() - T0 > DEADLINE:
            check("S %s" % tag, False, "NOT RUN: deadline %.0f s reached" % DEADLINE)
            continue
        x = frames_padded(cin, kt, h, w)
        wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
        wcl = wt.contiguous(memory_format=CL)
        b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
        res = ((torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL)
               if use_res else None)
        fr = [x[:, :, i:i + 1] for i in range(kt)]
        tb = V5.table_from(wcl)
        fl = 2.0 * cout * cin * kt * 9 * h * w
        n = max(3, min(50, int(0.15 / max(fl / 55e12, 1e-6))))  # ~150 ms per measurement at ~55 TF
        runs = {"v4": lambda: V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl),
                "v5c": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, k2=False),
                "k2": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, filter_k2=tb),
                "k2+perm": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, k2=True)}
        tf = {k: [] for k in runs}
        for _ in range(REPS):
            for k, fn in runs.items():
                tf[k].append(fl / timeit(fn, n) / 1e9)
        med = {k: statistics.median(v) for k, v in tf.items()}
        spr = {k: (max(v) - min(v)) / med[k] for k, v in tf.items()}
        tol = max(0.03, spr["v4"], spr["v5c"])
        ok = med["v5c"] >= med["v4"] * (1 - tol)
        worst.append(med["v5c"] / med["v4"])
        detail = ("x%d | v4 %.1f (%.1f%%) | v5c %.1f (%.1f%%) | k2 %.1f (%.1f%%) x%.3f | k2+perm %.1f (%.1f%%) x%.3f"
                  % (n, med["v4"], 100 * spr["v4"], med["v5c"], 100 * spr["v5c"], med["k2"], 100 * spr["k2"],
                     med["k2"] / med["v4"], med["k2+perm"], 100 * spr["k2+perm"], med["k2+perm"] / med["v4"]))
        if DRY:  # CPU timings of the fake kernel say nothing about the GPU: shown, not gated
            print("INFO S %-56s (dry, not gated)  %s" % (tag, detail), flush=True)
        else:
            check("S %s" % tag, ok, detail)
        del x, wt, wcl, b, res, fr, tb
        torch.cuda.empty_cache()
    if worst:
        print("SPEED v5c/v4 ratios: %s" % " ".join("%.3f" % r for r in worst), flush=True)


class LadderParams(ctypes.Structure):
    _fields_ = V4._Params._fields_ + [("amask", ctypes.c_int), ("bmask", ctypes.c_int)]


def ladder():
    path = A[2]
    lib = V5._driver()
    names = ["ladder_r0", "ladder_r0b", "ladder_r1", "ladder_r2", "ladder_r3", "ladder_r4a", "ladder_r4b",
             "ladder_r5"]
    torch.manual_seed(7)
    for cin, cout, kt, h, w in ((128, 128, 3, 1440, 2560), (512, 512, 3, 360, 640)):
        x = frames_padded(cin, kt, h, w)
        wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * 0.02).to(torch.float16)
        wcl = wt.contiguous(memory_format=CL)
        fr = [x[:, :, i:i + 1] for i in range(kt)]
        out = torch.empty(1, cout, 1, h, w, device=dev, dtype=torch.float16, memory_format=CL)
        m = h * w
        raster = 1 if cout * cin * kt * 9 * 2 > V5.RASTER_WEIGHT_BYTES else 0
        p = LadderParams()
        p.in0, p.in1, p.in2 = fr[0].data_ptr(), fr[1].data_ptr(), fr[2].data_ptr()
        p.w, p.bias, p.res, p.out = wcl.data_ptr(), 0, 0, out.data_ptr()
        p.in_zstride, p.out_zstride = fr[0].stride(2), m * cout
        p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, w + 2, cin, cout, kt, m, raster
        p.amask = p.bmask = 0
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
        gx, gy = (-(-m // 128), cout // 128) if raster else (cout // 128, -(-m // 128))
        fl = 2.0 * cout * cin * kt * 9 * h * w
        n = max(3, min(50, int(0.2 / (fl / 55e12))))
        stream = torch.cuda.current_stream().cuda_stream
        runs = {}
        for nm in names:
            fn = V5._function(nm, dev, path)
            runs[nm] = (lambda f=fn: V5._check(lib.cuLaunchKernel(f, gx, gy, 1, 128, 1, 1, 0, stream, args, None),
                                                "ladder launch"))
        runs["real_v4_e"] = lambda: V4.conv3x3(fr, wt, filter_cl=wcl, out=out)
        runs["real_v5c_e"] = lambda: V5.conv3x3(fr, wt, filter_cl=wcl, out=out, k2=False)
        tb = V5.table_from(wcl)
        runs["real_v5k2_e"] = lambda: V5.conv3x3(fr, wt, filter_cl=wcl, out=out, filter_k2=tb)
        tf = {k: [] for k in runs}
        for _ in range(REPS):
            for k, fn in runs.items():
                tf[k].append(fl / timeit(fn, n) / 1e9)
        med = {k: statistics.median(v) for k, v in tf.items()}
        tag = "%d->%d kt%d %dx%d raster %d" % (cin, cout, kt, h, w, raster)
        for k in runs:
            print("LADDER %-34s %-12s %6.1f TF  spread %4.1f%%" % (tag, k, med[k],
                                                                  100 * (max(tf[k]) - min(tf[k])) / med[k]), flush=True)
        r5 = med["ladder_r5"] / med["real_v4_e"]
        check("L %s R5 == real v4 e +-5%%" % tag, abs(r5 - 1) <= 0.05, "R5/v4e %.3f" % r5)
        check("L %s R5 in the known 52-62 TF band (+-10%%)" % tag, 46.8 <= med["ladder_r5"] <= 68.2,
              "%.1f TF" % med["ladder_r5"])
        del x, wt, wcl, fr, out, tb
        torch.cuda.empty_cache()


if MODE == "gate":
    gate()
elif MODE == "ladder":
    ladder()
else:
    sys.exit("mode gate|ladder")
fails = [g for g, ok in RESULTS if not ok]
print("peak alloc %.2f GB, %.1f s" % (torch.cuda.max_memory_allocated() / 1e9, time.time() - T0), flush=True)
print("K1_%s %s (%d checks, %d failed)" % ("GATE" if MODE == "gate" else "LADDER",
                                          "ALL_PASS" if not fails else "SOME_FAIL", len(RESULTS), len(fails)),
      flush=True)
