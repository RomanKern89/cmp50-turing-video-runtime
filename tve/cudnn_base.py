"""TVE gate G2 baseline: cuDNN fp16 conv3d rate on the SeedVR2 decoder's real per-frame shapes (free GPU).
usage (ComfyUI venv, GPU via CUDA_VISIBLE_DEVICES): cudnn_base.py [bench]
Shapes are the _ck_buffered / _ck_taps calls: pre-padded NDHWC input (1, C, KT, H+2, W+2), no conv padding, one output
frame. 'bench' also runs with cudnn.benchmark=True (the best cuDNN can pick). Rates are dense FLOP / wall time.
"""
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
dev = torch.device("cuda")
CL = torch.channels_last_3d
print(torch.__version__, "cudnn", torch.backends.cudnn.version(), torch.cuda.get_device_name(0), flush=True)

# (Cin, Cout, KT, H, W): decoder stages for a 2560x1440 output frame (tile 1024 runs 1024x1024-ish pieces)
SHAPES = [
    (128, 128, 1, 1440, 2560),
    (128, 128, 1, 1152, 1152),
    (256, 256, 1, 720, 1280),
    (256, 128, 1, 1440, 2560),
    (512, 512, 3, 360, 640),
    (512, 512, 1, 360, 640),
    (512, 256, 1, 720, 1280),
]


def rate(cin, cout, kt, h, w, reps):
    x = torch.randn(1, cin, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    wt = (torch.randn(cout, cin, kt, 3, 3, device=dev, dtype=torch.float16) * 0.02).contiguous(memory_format=CL)
    b = torch.randn(cout, device=dev, dtype=torch.float16)
    for _ in range(2):
        y = F.conv3d(x, wt, b)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        y = F.conv3d(x, wt, b)
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / reps
    fl = 2.0 * cout * cin * kt * 9 * h * w
    del x, wt, y
    torch.cuda.empty_cache()
    return ms, fl / ms / 1e9


modes = [False, True] if "bench" in sys.argv else [False]
for bm in modes:
    torch.backends.cudnn.benchmark = bm
    for cin, cout, kt, h, w in SHAPES:
        ms, tf = rate(cin, cout, kt, h, w, 5)
        print("cudnn bench=%d %3d->%3d kt=%d %4dx%4d: %8.2f ms %6.1f TFLOPS" % (bm, cin, cout, kt, h, w, ms, tf), flush=True)
print("CUDNN_BASE_DONE")
