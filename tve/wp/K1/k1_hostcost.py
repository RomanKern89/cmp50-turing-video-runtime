"""Host (Python) cost per TVE call, v4 vs v5, on the CPU only (no CUDA, no GPU).

Answers "how much do the v5 host checks cost per call" with numbers. The kernel launch is a no-op, torch.cuda.device is a
null context and current_stream/current_device are constants, so the timings cover the Python argument checks, the
parameter block, the filter/K-2 dispatch and the kernel lookup - everything except the CUDA driver/runtime calls (the
device guard and the launch itself), which need a GPU and are NOT measured here.

Also times "v5f": the v5 conv3x3 with five protection-preserving shortcuts (prototype, defined here only; tve.py is not
changed): one OR over the pointers already read for the parameter block instead of the per-tensor alignment loop
(the slow loop still names the offender when the OR fails), the kernel lookup keyed by the raw cubin argument (no
os.path.abspath per call), no K-2 scoring when the K-2 cache is off, the bias cast only when needed, the device guard
only when the frames are not on the current device.

usage: python k1_hostcost.py V4_TVE_PY V5_TVE_PY [calls]
"""
import contextlib
import gc
import importlib.util
import os
import statistics
import sys
import time
import types

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch  # noqa: E402

V4_PATH, V5_PATH = sys.argv[1], sys.argv[2]
CALLS = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
ROUNDS = 7
torch.set_num_threads(1)

# CUDA stand-ins: the same objects for both runtimes, so the comparison stays fair
_NULL = contextlib.nullcontext()
STREAM = types.SimpleNamespace(cuda_stream=0)
torch.cuda.device = lambda d: _NULL
torch.cuda.current_stream = lambda d=None: STREAM
torch.cuda.current_device = lambda: 0


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V4 = load(V4_PATH, "tve_v4_hc")
V5 = load(V5_PATH, "tve_v5_hc")


class NoLaunch:
    n = 0

    @staticmethod
    def cuLaunchKernel(*a):
        NoLaunch.n += 1
        return 0


def view_ok(t):  # the runtimes' _frame_view_ok without "and t.is_cuda" (CPU tensors here)
    b, c, z, hp, wp = t.shape
    st = t.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == wp * c and t.dtype == torch.float16


for m in (V4, V5):
    m._lib = NoLaunch()
    m._frame_view_ok = view_ok
for v, (fname, _bm, _nt) in V4.VARIANTS.items():
    V4._fn[(0, fname)] = ("fake", b"")
for v, (suffix, _bm, _nt) in V5.VARIANTS.items():
    for fam in V5.FAMILY.values():
        V5._fn[(0, os.path.abspath(V5._CUBIN), fam + suffix)] = ("fake", None, None)

FAST_SRC = '''
_fn_raw = {}


def _function_fast(name, device, cubin=None):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, cubin, name)
    hit = _fn_raw.get(key)
    if hit is not None:
        return hit
    fn = _function(name, device, cubin)
    if cubin is None or os.path.isabs(cubin):  # a relative path may name another file after a chdir
        _fn_raw[key] = fn
    return fn


def conv3x3_fast(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None,
                 filter_k2=None, cubin=None, k2=None):
    kt = len(frames)
    n, c = weight.shape[0], weight.shape[1]
    if weight.shape[2] != kt or weight.shape[3:] != (3, 3):
        raise ValueError("TVE: weight %s does not match %d frames" % (tuple(weight.shape), kt))
    f0 = frames[0]
    dev = f0.device
    _, c_in, z, hp, wp = f0.shape
    if c_in != c or not supported(c, n, kt):
        raise ValueError("TVE: unsupported conv C=%d N=%d KT=%d" % (c, n, kt))
    for f in frames:
        if f.shape != f0.shape or not _frame_view_ok(f) or f.device != dev:
            raise ValueError("TVE: frame view %s strides %s not NDHWC fp16" % (tuple(f.shape), f.stride()))
        if f.stride(2) != f0.stride(2):
            raise ValueError("TVE: frames must share the output-frame stride")
        if (hp * wp * c) >= 2 ** 31:
            raise ValueError("TVE: frame too large for 32-bit offsets")
    if z > 1 and f0.stride(2) % 8:
        raise ValueError("TVE: output-frame stride %d is not a multiple of 16 bytes" % f0.stride(2))
    h, w = hp - 2, wp - 2
    m = h * w
    if raster is None:
        raster = 1 if n * c * kt * 9 * 2 > RASTER_WEIGHT_BYTES else 0
    raster = int(raster)
    if filter_k2 is not None:
        wk = filter_k2
        if (wk.dtype != torch.float16 or wk.device != dev or tuple(wk.shape) != (n, kt, c // 32, 9, 32)
                or not wk.is_contiguous()):
            raise ValueError("TVE: filter_k2 must be a contiguous fp16 (N, KT, C/32, 9, 32) table on the frames' device")
        use_k2 = True
    else:
        src = filter_cl if filter_cl is not None else weight
        if src.dtype != torch.float16 or src.device != dev or tuple(src.shape) != tuple(weight.shape):
            raise ValueError("TVE: filter must be fp16 %s on the frames' device" % (tuple(weight.shape),))
        if filter_cl is not None and not filter_cl.is_contiguous(memory_format=_CL):
            raise ValueError("TVE: filter_cl must be channels_last_3d")
        if k2 is None:
            wk = _k2_lookup(src, k2_score(m, z, raster)) if K2_CACHE_BYTES > 0 else None
        else:
            wk = filter_table(src) if k2 else None
        use_k2 = wk is not None
        if not use_k2:
            wk = filter_cl if filter_cl is not None else weight.contiguous(memory_format=_CL)
    if out is None:
        out = torch.empty((1, n, z, h, w), dtype=torch.float16, device=dev, memory_format=_CL)
    if not (out.is_contiguous(memory_format=_CL) and out.shape == (1, n, z, h, w) and out.dtype == torch.float16
            and out.device == dev):
        raise ValueError("TVE: out must be fp16 channels_last_3d (1, N, Z, H, W) on the frames' device")
    if residual is not None and not (residual.shape == out.shape and residual.is_contiguous(memory_format=_CL)
                                     and residual.dtype == torch.float16 and residual.device == dev):
        raise ValueError("TVE: residual must match out")
    if bias is not None:
        if bias.dtype != torch.float16 or not bias.is_contiguous():
            bias = bias.to(torch.float16).contiguous()
        if bias.device != dev or bias.numel() != n:
            raise ValueError("TVE: bias must have N=%d elements on the frames' device" % n)
    a0 = frames[0].data_ptr()
    a1 = frames[1].data_ptr() if kt > 1 else 0
    a2 = frames[2].data_ptr() if kt > 2 else 0
    aw = wk.data_ptr()
    ab = bias.data_ptr() if bias is not None else 0
    ar = residual.data_ptr() if residual is not None else 0
    ao = out.data_ptr()
    p = _Params()  # c_void_p fields read back None for 0, so the OR uses the ints
    p.in0, p.in1, p.in2, p.w, p.bias, p.res, p.out = a0, a1, a2, aw, ab, ar, ao
    if (a0 | a1 | a2 | aw | ar | ao) & 15 or ab & 3:
        if bias is not None:
            _check_aligned((("bias", bias),), 4)
        _check_aligned([("frame%d" % i, f) for i, f in enumerate(frames)] + [("filter", wk), ("out", out)]
                       + ([("residual", residual)] if residual is not None else []))
        raise ValueError("TVE: pointer not aligned")  # not reached: the loop above names the offender
    p.in_zstride = f0.stride(2)
    p.out_zstride = m * n
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, m, raster
    suffix, bm, nt = VARIANTS[DEFAULT_VARIANT if variant is None else variant]
    fn = _function_fast(FAMILY[use_k2] + suffix, dev, cubin)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    gx, gy = (-(-m // bm), n // 128) if raster else (n // 128, -(-m // bm))
    if dev.index is None or dev.index == torch.cuda.current_device():
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, stream, args, None), "cuLaunchKernel")
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, stream, args, None), "cuLaunchKernel")
    return out
'''
exec(compile(FAST_SRC, "<v5f>", "exec"), V5.__dict__)
CL = torch.channels_last_3d


def case(cin, cout, kt, h, w, use_res):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, cin, kt, h + 2, w + 2, generator=g).to(torch.float16).contiguous(memory_format=CL)
    wt = (torch.randn(cout, cin, kt, 3, 3, generator=g) * 0.05).to(torch.float16)
    wcl = wt.contiguous(memory_format=CL)
    b = (torch.randn(cout, generator=g) * 0.1).to(torch.float16)
    res = (torch.randn(1, cout, 1, h, w, generator=g).to(torch.float16).contiguous(memory_format=CL)
           if use_res else None)
    fr = [x[:, :, i:i + 1] for i in range(kt)]
    return {"v4": lambda: V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl),
            "v5c": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl, k2=False),
            "v5auto": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl),
            "v5f": lambda: V5.conv3x3_fast(fr, wt, b, residual=res, filter_cl=wcl)}


def per_call_us(fn, n):
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) * 1e6 / n


def micro(fn, n=CALLS * 4):
    return per_call_us(fn, n)


print("torch %s | python %s | cpu threads 1 | calls %d x %d rounds | K2 budget %d B"
      % (torch.__version__, sys.version.split()[0], CALLS, ROUNDS, V5.K2_CACHE_BYTES), flush=True)
print("v4 %s\nv5 %s" % (V4_PATH, V5_PATH), flush=True)
gc.disable()
for spec in ((128, 128, 1, 37, 101, True), (512, 512, 3, 68, 96, False)):
    runs = case(*spec)
    for fn in runs.values():  # warm-up and a first-call check: every variant launches exactly once per call
        n0 = NoLaunch.n
        fn()
        assert NoLaunch.n == n0 + 1
    res = {k: [] for k in runs}
    for _ in range(ROUNDS):
        for k, fn in runs.items():
            res[k].append(per_call_us(fn, CALLS))
    med = {k: statistics.median(v) for k, v in res.items()}
    spr = {k: (max(v) - min(v)) / med[k] for k, v in res.items()}
    tag = "%d->%d kt%d %dx%d%s" % (spec[0], spec[1], spec[2], spec[3], spec[4], " +res" if spec[5] else "")
    print("HOST %-26s " % tag + " | ".join("%s %.2f us (%.0f%%)" % (k, med[k], 100 * spr[k]) for k in runs)
          + " | v5c-v4 %+.2f, v5auto-v4 %+.2f, v5f-v4 %+.2f us" % (med["v5c"] - med["v4"], med["v5auto"] - med["v4"],
                                                                 med["v5f"] - med["v4"]), flush=True)

# parts of the v5 extra cost, timed alone
x = torch.zeros(1, 128, 1, 39, 103, dtype=torch.float16).contiguous(memory_format=CL)
o = torch.zeros(1, 128, 1, 37, 101, dtype=torch.float16).contiguous(memory_format=CL)
wq = torch.zeros(128, 128, 1, 3, 3, dtype=torch.float16).contiguous(memory_format=CL)
bq = torch.zeros(128, dtype=torch.float16)
lst = lambda: [("frame%d" % i, f) for i, f in enumerate([x])] + [("filter", wq), ("out", o)] + [("residual", o)]
parts = {
    "os.path.abspath(cubin)": lambda: os.path.abspath(V5._CUBIN),
    "alignment list build": lst,
    "_check_aligned(4 tensors)+bias": lambda: (V5._check_aligned(lst()), V5._check_aligned((("bias", bq),), 4)),
    "OR of 7 ints": lambda: (1 | 2 | 3 | 4 | 5 | 6) & 15 or 7 & 3,
    "k2_score+_k2_lookup (off)": lambda: V5._k2_lookup(wq, V5.k2_score(3737, 1, 0)),
    "bias.to(fp16).contiguous()": lambda: bq.to(torch.float16).contiguous(),
    "tensor.data_ptr()": lambda: x.data_ptr(),
}
for k, fn in parts.items():
    print("PART %-32s %.3f us" % (k, statistics.median(micro(fn) for _ in range(3))), flush=True)
print("NOT MEASURED (needs CUDA): torch.cuda.device guard enter/exit, current_stream(dev), the ctypes driver call",
      flush=True)
print("HOSTCOST DONE launches %d" % NoLaunch.n, flush=True)
