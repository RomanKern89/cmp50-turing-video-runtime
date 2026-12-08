"""Ablation of the v5 host cost (CPU only, no CUDA): v5 conv3x3 with ONE piece taken out at a time, timed against v5 and
v4 on the 37x101 bench call. Same stand-ins as k1_hostcost.py (imported from it, which also runs its own timings first
only if run directly - here we import its setup by executing it with a tiny call count)."""
import inspect
import statistics
import sys
import time

sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "200"]
import k1_hostcost as H  # noqa: E402  (runs its short self-timing, sets up the stand-ins and V4/V5)

V5 = H.V5
SRC = inspect.getsource(V5.conv3x3)
ALIGN = ('        _check_aligned((("bias", bias),), 4)  # read as half2\n'
         '    _check_aligned([("frame%d" % i, f) for i, f in enumerate(frames)] + [("filter", wk), ("out", out)]\n'
         '                   + ([("residual", residual)] if residual is not None else []))\n')
GUARD = ('    with torch.cuda.device(dev):\n'
         '        stream = torch.cuda.current_stream(dev).cuda_stream\n'
         '        _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, stream, args, None), "cuLaunchKernel")\n')
CUTS = {
    "no alignment checks": (ALIGN, '        pass\n'),
    "lookup without abspath": ("fn = _function(FAMILY[use_k2] + suffix, dev, cubin)",
                               "fn = _function_fast(FAMILY[use_k2] + suffix, dev, cubin)"),
    "no device guard": (GUARD, '    stream = torch.cuda.current_stream(dev).cuda_stream\n'
                               '    _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, stream, args, None), "x")\n'),
    "no k2 scoring": ("wk = _k2_lookup(src, k2_score(m, z, raster))", "wk = None"),
    "no out dtype/device": (" and out.dtype == torch.float16\n            and out.device == dev)", ")"),
    "no bias device/numel": ("        if bias.device != dev or bias.numel() != n:\n"
                             '            raise ValueError("TVE: bias must have N=%d elements on the frames\' device" % n)\n',
                             ""),
}
fns = {}
for k, (old, new) in CUTS.items():
    assert SRC.count(old) == 1, k
    ns = {}
    exec(compile(SRC.replace(old, new).replace("def conv3x3(", "def conv3x3_cut("), "<cut>", "exec"), V5.__dict__, ns)
    fns[k] = ns["conv3x3_cut"]

runs = H.case(128, 128, 1, 37, 101, True)
fr, wt, b, res, wcl = None, None, None, None, None
g = H.torch.Generator().manual_seed(1)
CL = H.CL
x = H.torch.randn(1, 128, 1, 39, 103, generator=g).to(H.torch.float16).contiguous(memory_format=CL)
wt = (H.torch.randn(128, 128, 1, 3, 3, generator=g) * 0.05).to(H.torch.float16)
wcl = wt.contiguous(memory_format=CL)
b = (H.torch.randn(128, generator=g) * 0.1).to(H.torch.float16)
res = H.torch.randn(1, 128, 1, 37, 101, generator=g).to(H.torch.float16).contiguous(memory_format=CL)
fr = [x[:, :, 0:1]]
calls = {"v4": lambda: H.V4.conv3x3(fr, wt, b, residual=res, filter_cl=wcl),
         "v5auto": lambda: V5.conv3x3(fr, wt, b, residual=res, filter_cl=wcl),
         "v5f": lambda: V5.conv3x3_fast(fr, wt, b, residual=res, filter_cl=wcl)}
for k, f in fns.items():
    calls[k] = (lambda f=f: f(fr, wt, b, residual=res, filter_cl=wcl))
for f in calls.values():
    n0 = H.NoLaunch.n
    f()
    assert H.NoLaunch.n == n0 + 1
N = int(H.os.environ.get("ABL_CALLS", "5000"))
res_t = {k: [] for k in calls}
for _ in range(7):
    for k, f in calls.items():
        res_t[k].append(H.per_call_us(f, N))
med = {k: statistics.median(v) for k, v in res_t.items()}
for k in calls:
    print("ABL %-26s %.2f us  (v5auto minus this: %+.2f us)" % (k, med[k], med["v5auto"] - med[k]), flush=True)
print("ABL DONE", flush=True)
