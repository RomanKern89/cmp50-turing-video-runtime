"""RT6 / V2: fp16 behaviour of the fold on REAL decoder activations (CPU only).
1. a short real video: crops of a real still image panned 3 px per frame (smooth natural content), [-1, 1]
2. encode it with the real VAE (fp32, real vae.py transformed by fold_patch.py), decode the latent (fp32, folded torch
   path) recording the inputs of each upsampler
3. per upsampler, on a central crop of a recorded input (fp16-rounded, as the GPU path sees it): fold_test.fp16_analysis
   = module output of the unfolded fp16 path (fp16 expansion, fp32-accumulated conv, fp16 out) and of the folded fp16
   path with composite rounding 'rn' and 'sum', each against the fp64 value of the same fp16 weights and input
   (rel RMS, 2x2 phase-locked pattern RMS, max, PSNR).
usage: fold_real.py IMAGE [--hw 256x448] [--frames 5] [--crop 24x40] [--out DIR]
Writes OUT/fold_real.json and OUT/up_inputs_real.pt; last line FOLD_REAL_DONE.
"""
import importlib.util
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


RT6 = os.path.dirname(os.path.abspath(__file__))
IMAGE = sys.argv[1]
COMFY = _arg("--comfy", "/opt/ai/ComfyUI")
VAE_SRC = _arg("--vae", "/opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py")
WEIGHTS = _arg("--weights", "/data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors")
UPW = _arg("--upw", "/data/ep01/ops4k/RT6/up_weights.safetensors")
OUT = _arg("--out", "/data/ep01/ops4k/RT6")
HW = tuple(int(v) for v in _arg("--hw", "256x448").split("x"))
FRAMES = int(_arg("--frames", "5"))
CROP = tuple(int(v) for v in _arg("--crop", "24x40").split("x"))

sys.path.insert(0, RT6)
sys.path.insert(0, COMFY)
sys.argv = [sys.argv[0]]
os.environ["CMP50_TVE_UPFOLD"] = "1"
os.environ.pop("CMP50_TVE", None)
os.environ["CMP50_TVE_UPFOLD_KERNEL"] = "0"

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.model_management  # noqa: E402

assert comfy.model_management.get_torch_device().type == "cpu"
import fold_patch  # noqa: E402
import fold_test as T  # noqa: E402
import tve_upfold  # noqa: E402
import comfy.ldm.seedvr as P  # noqa: E402

sys.modules["comfy.ldm.seedvr.tve_upfold"] = tve_upfold
P.tve_upfold = tve_upfold
text, done = fold_patch.transform(open(VAE_SRC, "rb").read().decode("utf-8"))
vpath = os.path.join(OUT, "vae_upfold_real.py")
open(vpath, "wb").write(text.encode("utf-8"))
spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", vpath)
V = importlib.util.module_from_spec(spec)
sys.modules["comfy.ldm.seedvr.vae"] = V
spec.loader.exec_module(V)
P.vae = V
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from PIL import Image  # noqa: E402

assert not torch.cuda.is_available()
V._offload_caches_for = lambda frame_pixels: False
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(WEIGHTS))
model = next(m for m in [vae.first_stage_model] + list(vae.first_stage_model.modules())
             if hasattr(m, "slicing_decode") and hasattr(m, "decoder"))
model.to(torch.float32)
ups = [m for m in model.decoder.modules() if isinstance(m, V.Upsample3D)]

img = Image.open(IMAGE).convert("RGB")
scale = (HW[0] + 8) / img.height
img = img.resize((max(int(img.width * scale), HW[1] + 3 * FRAMES + 8), HW[0] + 8), Image.LANCZOS)
a = torch.from_numpy(__import__("numpy").asarray(img).copy()).float().div(255.0)   # (H, W, 3)
x0 = (a.shape[1] - HW[1] - 3 * FRAMES) // 2
vid = torch.stack([a[4:4 + HW[0], x0 + 3 * t:x0 + 3 * t + HW[1]] for t in range(FRAMES)])   # (T, H, W, 3)
x = vid.permute(3, 0, 1, 2)[None].contiguous() * 2 - 1
print("video", tuple(x.shape), "from", IMAGE, img.size, flush=True)

t0 = time.time()
with torch.no_grad():
    model.device = torch.device("cpu")
    z = model.slicing_encode(x).chunk(2, dim=1)[0]
print("latent", tuple(z.shape), "encode %.0fs" % (time.time() - t0), flush=True)

caught = {id(u): [] for u in ups}
orig_run, orig_frames = tve_upfold.run, tve_upfold.frames


def run_cap(up, source, ms, mc):
    caught[id(up)].append((source[0].detach().clone(), ms.name, "run"))
    return orig_run(up, source, ms, mc)


def frames_cap(up, source, ms, mc):
    caught[id(up)].append((source[0].detach().clone(), ms.name, "frames"))
    return orig_frames(up, source, ms, mc)


tve_upfold.run, tve_upfold.frames = run_cap, frames_cap
t0 = time.time()
with torch.no_grad():
    y = model.slicing_decode(z)
tve_upfold.run, tve_upfold.frames = orig_run, orig_frames
psnr_rt = float(10 * torch.log10(4.0 / (y.clamp(-1, 1) - x).pow(2).mean()))
print("decode %.0fs, out %s, round-trip PSNR %.1f dB (sanity: real content survives the VAE)" % (
    time.time() - t0, tuple(y.shape), psnr_rt), flush=True)
torch.save({k: [(xx[:, :, :, :, :], st, how) for xx, st, how in caught[id(u)][:3]] for k, u in enumerate(ups)},
           os.path.join(OUT, "up_inputs_real.pt"))

rw = T.real_weights(UPW)
rows = []
for k, u in enumerate(ups):
    xs = caught[id(u)]
    # the first ACTIVE input with the most frames (steady state), else the first one
    pick = max(xs, key=lambda e: (e[1] == "ACTIVE", e[0].shape[2]))
    xi = pick[0][0]                       # (C, F, h, w)
    c, f, h, w = xi.shape
    ch, cw = min(CROP[0], h), min(CROP[1], w)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    xc = xi[:, :, y0:y0 + ch, x0:x0 + cw].to(torch.float16)
    stdv = float(xi.std())
    print("up_blocks.%d input %s state %s via %s, std %.3f, crop %s" % (k, tuple(xi.shape), pick[1], pick[2], stdv,
                                                                       tuple(xc.shape)), flush=True)
    row = T.fp16_analysis("REAL-ACT up_blocks.%d" % k, rw[k], xc)
    row["input_std"] = stdv
    row["state"], row["via"] = pick[1], pick[2]
    rows.append(row)

res = {"image": IMAGE, "video": list(x.shape), "latent": list(z.shape), "roundtrip_psnr_db": psnr_rt, "rows": rows}
tmp = os.path.join(OUT, "fold_real.json.tmp")
open(tmp, "w").write(json.dumps(res, indent=1, default=float))
os.replace(tmp, os.path.join(OUT, "fold_real.json"))
print("FOLD_REAL_DONE", flush=True)
