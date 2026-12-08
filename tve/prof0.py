"""TVE gate G0: where does SeedVR2 VAE time go on the production path (VAEEncodeTiled / VAEDecodeTiled nodes).
usage (root, ComfyUI venv, one GPU via CUDA_VISIBLE_DEVICES): prof0.py MODE TILE [FRAMES]
  MODE  base     - as in production (caches offloaded to host RAM when RAM allows, int8 packing >= 64 MiB)
        resident - caches stay on the GPU and are never packed (runtime monkeypatch, no file change)
  TILE  1024 | full   (full = one tile per 2560x1440 frame)
Per pass: wall time without profiler, then one profiled pass: GPU busy (union of all device intervals) vs wall,
device time by category (conv / norm / copy H2D / copy D2H / copy D2D / pack / elementwise / other), top kernels.
Synthetic smooth content (speed does not depend on pixels); the quality gates use real frames separately.
"""
import collections
import math
import sys
import time

import torch

sys.path.insert(0, "/opt/ai/ComfyUI")
MODE, TILE = sys.argv[1], sys.argv[2]
FR = int(sys.argv[3]) if len(sys.argv) > 3 else 25
NOPROF = "noprof" in sys.argv
AB = "ab" in sys.argv  # same process: cuDNN path vs TVE path (V._TVE_ON toggled), times x2 + PSNR
sys.argv = [sys.argv[0]]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy.ldm.seedvr.vae as V  # noqa: E402
import nodes  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

if MODE == "resident":
    V._offload_caches_for = lambda frame_pixels: False
    V.SEEDVR2_VAE_CACHE_QUANT_BYTES = 1 << 62
elif MODE != "base":
    raise SystemExit("MODE base|resident")

W, H = 2560, 1440
tile = (-(-max(W, H) // 32) * 32) if TILE == "full" else int(TILE)
print("torch", torch.__version__, torch.cuda.get_device_name(0), "mode", MODE, "tile", tile, "frames", FR, flush=True)

sd = comfy.utils.load_torch_file("/data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors")
vae = comfy.sd.VAE(sd=sd)
print("vae dtype", vae.vae_dtype, "device", vae.device, flush=True)

# smooth synthetic video: moving gradients + mid-frequency texture, values in [0, 1]
yy = torch.linspace(0, 1, H)[:, None]
xx = torch.linspace(0, 1, W)[None, :]
frames = []
for t in range(FR):
    r = 0.5 + 0.4 * torch.sin(6.0 * xx + 0.2 * t) * torch.cos(4.0 * yy)
    g = 0.5 + 0.4 * torch.sin(9.0 * yy + 0.15 * t + 3.0 * xx)
    b = 0.5 + 0.3 * torch.cos(40.0 * xx * yy + 0.1 * t)
    frames.append(torch.stack([r, g, b], dim=-1))
pixels = torch.stack(frames).float().clamp(0, 1).unsqueeze(0)  # (1, T, H, W, 3): SeedVR2Preprocess output form
del frames
enc_node, dec_node = nodes.VAEEncodeTiled(), nodes.VAEDecodeTiled()

CATS = (("conv", ("xmma", "implicit_gemm", "conv", "fprop", "cudnn", "sm75_", "fp16_conv3d")),
        ("norm", ("group_norm", "groupnorm", "norm")),
        ("pack", ("quant", "pack", "convrot", "int8")),
        ("copyH2D", ("htod", "memcpy htod")),
        ("copyD2H", ("dtoh", "memcpy dtoh")),
        ("copyD2D", ("dtod", "memcpy dtod", "copy_kernel", "direct_copy")),
        ("elementwise", ("elementwise", "vectorized", "unrolled", "reduce", "cat", "fill", "silu", "add", "mul")))


def cat_of(name):
    n = name.lower()
    for c, keys in CATS:
        if any(k in n for k in keys):
            return c
    return "other"


def busy_union(evts):
    iv = sorted(evts)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def analyse(tag, prof, wall):
    by_cat = collections.Counter()
    by_k = collections.Counter()
    cnt = collections.Counter()
    iv = []
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        d = e.time_range.end - e.time_range.start
        if d <= 0:
            continue
        iv.append((e.time_range.start, e.time_range.end))
        c = cat_of(e.name)
        by_cat[c] += d
        by_k[e.name[:110]] += d
        cnt[e.name[:110]] += 1
    busy = busy_union(iv) / 1e6
    total = sum(by_cat.values()) / 1e6
    print("== %s: wall(profiled) %.2f s, GPU busy %.2f s (%.0f %%), device-time sum %.2f s" % (
        tag, wall, busy, 100 * busy / wall, total), flush=True)
    for c, v in by_cat.most_common():
        print("   %-12s %8.2f s  %5.1f %%" % (c, v / 1e6, 100 * v / 1e6 / max(total, 1e-9)))
    print("   top kernels:")
    for k, v in by_k.most_common(14):
        print("     %8.3f s  n=%5d  %s" % (v / 1e6, cnt[k], k))


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():  # as ComfyUI runs every node
        out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0


enc = lambda: enc_node.encode(vae, pixels, tile, 128, 64, 8)[0]  # noqa: E731
if AB:
    if not hasattr(V, "_TVE_ON"):
        raise SystemExit("vae.py has no TVE patch")
    te, lats = {False: [], True: []}, {}
    for rnd in range(2):
        for on in (False, True):
            V._TVE_ON = on
            lt, t = timed(enc)
            te[on].append(t)
            if rnd == 0:
                lats[on] = lt
            del lt
    a, b = lats[False]["samples"].float(), lats[True]["samples"].float()
    print("AB encode cudnn %s s  tve %s s  latent rel rms diff %.2e" % (
        ["%.2f" % x for x in te[False]], ["%.2f" % x for x in te[True]],
        ((a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt()).item()), flush=True)
    del a, b
    td, imgs = {False: [], True: []}, {}
    for rnd in range(2):
        for on in (False, True):
            V._TVE_ON = on
            torch.cuda.reset_peak_memory_stats()
            img, t = timed(lambda: dec_node.decode(vae, lats[False], tile, 128, 64, 8)[0])
            print("AB decode run %d tve=%s %.2f s  peak alloc %.2f GB  peak reserved %.2f GB" % (
                rnd, on, t, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9),
                flush=True)
            td[on].append(t)
            if rnd == 0:
                imgs[on] = img
            del img
    ps, mx = [], 0.0
    for i in range(imgs[False].shape[0]):
        x0 = imgs[False][i].to("cuda", torch.float32)
        x1 = imgs[True][i].to("cuda", torch.float32)
        mse = (x0 - x1).pow(2).mean().item()
        ps.append(99.0 if mse == 0 else 10.0 * __import__("math").log10(1.0 / mse))
        mx = max(mx, (x0 - x1).abs().max().item())
    print("AB decode cudnn %s s  tve %s s  PSNR tve vs cudnn min %.2f mean %.2f dB  max abs %.4f  frames %d" % (
        ["%.2f" % x for x in td[False]], ["%.2f" % x for x in td[True]], min(ps), sum(ps) / len(ps), mx,
        len(ps)), flush=True)
    print("AB tve counters", getattr(V, "_tve_n", None), "peak alloc %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9),
          flush=True)
    print("PROF0_DONE")
    raise SystemExit(0)
lat, t_enc = timed(enc)
print("encode wall %.2f s (%.2f s/frame)  latent %s" % (t_enc, t_enc / FR, tuple(lat["samples"].shape)), flush=True)
dec = lambda: dec_node.decode(vae, lat, tile, 128, 64, 8)[0]  # noqa: E731
img, t_dec = timed(dec)
print("decode wall %.2f s (%.2f s/frame)  image %s" % (t_dec, t_dec / FR, tuple(img.shape)), flush=True)
print("peak alloc %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
if hasattr(V, "_tve_n"):
    print("tve on", V._TVE_ON, "counters", V._tve_n, flush=True)
del img
for tag, fn in (() if NOPROF else (("decode", dec), ("encode", enc))):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        _, w = timed(fn)
    analyse("%s %s tile %s" % (tag, MODE, tile), prof, w)
    del prof
print("PROF0_DONE")
