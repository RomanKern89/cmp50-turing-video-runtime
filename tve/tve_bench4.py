"""TVE v4 variants: G1 (exactness, same gate as tve_test.py) + G2 (speed) for every kernel variant on the decoder's
real conv shapes. usage (root, ComfyUI venv, one free GPU): tve_bench4.py [quick]
Variants (tve.VARIANTS): "" = v3 (128 px, fragment epilogue), "e" = staged coalesced epilogue, "w" = 256 px / 8 warps,
"we" = both. Each variant is timed with raster 0 and 1; the gate is checked for both rasters.
Negative controls per shape (must FAIL): one tap dropped, one-pixel shift (variant "we", the most changed one).
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tve  # noqa: E402

dev = torch.device("cuda")
CL = torch.channels_last_3d
torch.manual_seed(4321)
QUICK = "quick" in sys.argv
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)


def frames_padded(c, kt, h, w):
    x = torch.zeros(1, c, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = torch.randn(1, c, kt, h, w, device=dev).to(torch.float16)
    return x


def err(a, ref):
    d = (a.float() - ref).abs()
    return d.max().item(), (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def timeit(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


SHAPES = [  # Cin, Cout, KT, H, W, residual
    (128, 128, 1, 256, 384, True),
    (512, 512, 3, 96, 160, False),
    (256, 256, 1, 720, 1280, True),
    (128, 128, 1, 1440, 2560, False),
    (128, 128, 1, 1440, 2560, True),
    (512, 512, 3, 360, 640, True),
    (512, 512, 1, 360, 640, False),
    (256, 128, 1, 1440, 2560, False),
    (128, 128, 1, 37, 101, True),   # ragged tail: M not a multiple of 128 or 256
    (256, 256, 3, 45, 77, True),    # ragged, 3 frames, M < 256*? tiles
]
if QUICK:
    SHAPES = SHAPES[:2] + SHAPES[-2:]
VARS = ["", "e", "w", "we"]

ok_all = True
best = {}
for cin, cout, kt, h, w, use_res in SHAPES:
    x = frames_padded(cin, kt, h, w)
    wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
    wcl = wt.contiguous(memory_format=CL)
    b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
    res = (torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL) if use_res else None
    frames = [x[:, :, i:i + 1] for i in range(kt)]
    ref = F.conv3d(x.float(), wt.float(), b.float())
    if use_res:
        ref += res.float()

    def run_cudnn():
        y = F.conv3d(x, wcl, b)
        if use_res:
            y += res
        return y

    ec = err(run_cudnn(), ref)
    fl = 2.0 * cout * cin * kt * 9 * h * w
    tc = timeit(run_cudnn)
    line = "%3d->%3d kt=%d %4dx%4d res=%d | cudnn %.1f TF rms %.2e |" % (cin, cout, kt, h, w, use_res, fl / tc / 1e9, ec[1])
    shape_ok = True
    rates = {}
    for v in VARS:
        for r in (0, 1):
            y = tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl, raster=r, variant=v)
            torch.cuda.synchronize()
            e = err(y, ref)
            g = e[1] <= 1.10 * ec[1] and e[0] <= 1.5 * ec[0] + 1e-3
            shape_ok &= g
            t = timeit(lambda: tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl, raster=r, variant=v))
            rates[(v, r)] = fl / t / 1e9
            if not g:
                line += " [%s/r%d FAIL rms %.2e max %.4f]" % (v or "v3", r, e[1], e[0])
            del y
    # negative controls on the most changed variant
    wbad = wt.clone()
    wbad[:, :, 0, 1, 1] = 0
    nb = err(tve.conv3x3(frames, wbad, b, residual=res, variant="we"), ref)
    xs = torch.roll(x, shifts=1, dims=4).contiguous(memory_format=CL)
    ns = err(tve.conv3x3([xs[:, :, i:i + 1] for i in range(kt)], wt, b, residual=res, filter_cl=wcl, variant="we"), ref)
    neg_ok = nb[1] > 1.10 * ec[1] and ns[1] > 1.10 * ec[1]
    ok = shape_ok and neg_ok
    ok_all &= ok
    for v in VARS:
        line += " %s %.1f/%.1f" % (v or "v3", rates[(v, 0)], rates[(v, 1)])
    bv = max(rates, key=rates.get)
    best[(cin, cout, kt, h, w)] = (bv, rates[bv], fl / tc / 1e9)
    line += " | best %s r%d %.1f TF x%.2f vs cudnn | neg %.1e/%.1e | %s" % (
        bv[0] or "v3", bv[1], rates[bv], rates[bv] / (fl / tc / 1e9), nb[1], ns[1], "PASS" if ok else "FAIL")
    print(line, flush=True)
    del x, wt, wcl, ref, xs, res, wbad
    torch.cuda.empty_cache()
print("ALL_PASS" if ok_all else "SOME_FAIL")
print("TVE_BENCH4_DONE")
