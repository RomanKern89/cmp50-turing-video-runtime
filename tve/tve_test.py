"""TVE gates G1 (exactness) + G2 (speed) for the K1 kernel on the decoder's real conv shapes.
usage (root, ComfyUI venv, one free GPU): tve_test.py [quick]
For each shape: zero-bordered NDHWC input frames (as the VAE's padded buffers), fp16 weight/bias/residual.
  ref32  = fp32 conv (cuDNN fp32) + bias + residual          - the truth
  cudnn  = the production path: F.conv3d fp16 (+ residual added after, fp16)
  tve    = our kernel, all KT frames from separate pointers, bias + residual fused
Error = max |x - ref32| and RMS relative to RMS(ref32). G1 passes when tve RMS <= 1.10 * cudnn RMS and max <= 1.5x.
Negative controls (must FAIL the same gate): one temporal/spatial tap dropped; input shifted by one pixel.
Speed: CUDA events, 5 reps after warm-up, dense FLOP / time.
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
torch.manual_seed(1234)
QUICK = "quick" in sys.argv
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)


def frames_padded(c, kt, h, w, scale=1.0):
    """(1, C, KT, H+2, W+2) channels_last_3d with a zero spatial border, like the VAE's conv buffer."""
    x = torch.zeros(1, c, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = (torch.randn(1, c, kt, h, w, device=dev) * scale).to(torch.float16)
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
    (512, 512, 3, 360, 640, True),
    (512, 512, 1, 360, 640, False),
    (256, 128, 1, 1440, 2560, False),
    (128, 128, 1, 37, 101, True),  # ragged tail: M not a multiple of 128
]
if QUICK:
    SHAPES = SHAPES[:2] + SHAPES[-1:]

ok_all = True
for cin, cout, kt, h, w, use_res in SHAPES:
    x = frames_padded(cin, kt, h, w)
    wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
    wcl = wt.contiguous(memory_format=CL)
    b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
    res = (torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL) if use_res else None
    frames = [x[:, :, i:i + 1] for i in range(kt)]

    # truth in fp32 (cuDNN fp32 has no tensor cores on Turing: exact fp32 FMA)
    ref = F.conv3d(x.float(), wt.float(), b.float())
    if use_res:
        ref += res.float()

    def run_cudnn():
        y = F.conv3d(x, wcl, b)
        if use_res:
            y += res
        return y

    def run_tve():
        return tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl)

    yc, yt = run_cudnn(), run_tve()
    torch.cuda.synchronize()
    ec, et = err(yc, ref), err(yt, ref)
    g1 = et[1] <= 1.10 * ec[1] and et[0] <= 1.5 * ec[0] + 1e-3

    # negative controls: they must fail the same gate
    wbad = wt.clone()
    wbad[:, :, 0, 1, 1] = 0  # one tap of the first temporal frame dropped
    nb = err(tve.conv3x3(frames, wbad, b, residual=res), ref)
    xs = torch.roll(x, shifts=1, dims=4).contiguous(memory_format=CL)  # one-pixel shift
    ns = err(tve.conv3x3([xs[:, :, i:i + 1] for i in range(kt)], wt, b, residual=res, filter_cl=wcl), ref)
    neg_ok = not (nb[1] <= 1.10 * ec[1]) and not (ns[1] <= 1.10 * ec[1])

    fl = 2.0 * cout * cin * kt * 9 * h * w
    tc, tt = timeit(run_cudnn), timeit(run_tve)
    t0 = timeit(lambda: tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl, raster=0))
    t1 = timeit(lambda: tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl, raster=1))
    e1r = err(tve.conv3x3(frames, wt, b, residual=res, filter_cl=wcl, raster=1), ref)
    g1 = g1 and e1r[1] <= 1.10 * ec[1]
    ok = g1 and neg_ok
    ok_all &= ok
    print("%3d->%3d kt=%d %4dx%4d res=%d | err max/rms cudnn %.4f/%.2e tve %.4f/%.2e | neg drop %.2e shift %.2e | "
          "cudnn %.2f ms %.1f TF  tve %.2f ms %.1f TF  x%.2f | %s" % (
              cin, cout, kt, h, w, use_res, ec[0], ec[1], et[0], et[1], nb[1], ns[1],
              tc, fl / tc / 1e9, tt, fl / tt / 1e9, tc / tt, "PASS" if ok else "FAIL"), flush=True)
    print("        raster0 %.1f TF  raster1 %.1f TF" % (fl / t0 / 1e9, fl / t1 / 1e9), flush=True)
    del x, wt, wcl, ref, yc, yt, xs, res
    torch.cuda.empty_cache()
print("ALL_PASS" if ok_all else "SOME_FAIL")
print("TVE_TEST_DONE")
