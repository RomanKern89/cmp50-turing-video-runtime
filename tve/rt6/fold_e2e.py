"""RT6 / V2 end-to-end CPU proof: the REAL vae.py (read from the ComfyUI tree, transformed in memory by fold_patch.py,
loaded as comfy.ldm.seedvr.vae) with the real SeedVR2 VAE weights, whole decoder in float64:
  original Upsample3D (V._TVE_UPFOLD = None, i.e. the unchanged code path of the patched file)
  vs folded (V._TVE_UPFOLD = tve_upfold, torch path) on the same latent:
  E1 slicing_decode, T latent frames (first slice INITIALIZING with 2 frames, then ACTIVE one frame each: exercises
     up_blocks.0 run() multi-frame, up_blocks.1 frames() phase by phase, up_blocks.2 run() one frame, the causal rings
     in CausalMemoryCache across slices)
  E2 a 2-frame latent: one _decode call, MemoryState.DISABLED (no cache)
  negative controls on a 3-frame latent: ring_tag (temporal phase of the stored ring flipped), swap_phase, no_edge -
     each must diverge.
  --capture N: also an fp32 decode of the latent given by --latent (or the random one) recording up to N inputs of
     each upsampler (for the fp16 rounding analysis), saved to OUT/up_inputs.pt
CPU only (run with CUDA_VISIBLE_DEVICES= , nice, 4 threads). Writes OUT/fold_e2e.json; last line E2E_PASS / E2E_FAIL.
usage: fold_e2e.py [--comfy DIR] [--vae FILE] [--weights FILE] [--out DIR] [--hw 5x7] [--frames 7] [--capture N]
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
        i = sys.argv.index(name)
        return sys.argv[i + 1]
    return default


RT6 = os.path.dirname(os.path.abspath(__file__))
COMFY = _arg("--comfy", "/opt/ai/ComfyUI")
VAE_SRC = _arg("--vae", "/opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py")
WEIGHTS = _arg("--weights", "/data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors")
OUT = _arg("--out", "/data/ep01/ops4k/RT6")
HW = tuple(int(v) for v in _arg("--hw", "5x7").split("x"))
FRAMES = int(_arg("--frames", "7"))
CAPTURE = int(_arg("--capture", "0"))
LATENT = _arg("--latent")
GATE = 1e-10

sys.path.insert(0, RT6)
sys.path.insert(0, COMFY)
sys.argv = [sys.argv[0]]
os.environ["CMP50_TVE_UPFOLD"] = "1"
os.environ.pop("CMP50_TVE", None)
os.environ["CMP50_TVE_UPFOLD_KERNEL"] = "0"

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
import fold_patch  # noqa: E402
import tve_upfold  # noqa: E402
import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True   # model_management picks its device at import: CPU, before anything imports it
import comfy.model_management  # noqa: E402

assert comfy.model_management.get_torch_device().type == "cpu"
import comfy.ldm.seedvr as P  # noqa: E402

sys.modules["comfy.ldm.seedvr.tve_upfold"] = tve_upfold
P.tve_upfold = tve_upfold
src = open(VAE_SRC, "rb").read()
text, done = fold_patch.transform(src.decode("utf-8"))
vpath = os.path.join(OUT, "vae_upfold_e2e.py")
open(vpath, "wb").write(text.encode("utf-8"))
spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", vpath)
V = importlib.util.module_from_spec(spec)
sys.modules["comfy.ldm.seedvr.vae"] = V
spec.loader.exec_module(V)
P.vae = V
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402

print("torch %s threads %d cuda %s; vae.py %s sha256 %s (transform %s)" % (
    torch.__version__, torch.get_num_threads(), torch.cuda.is_available(), VAE_SRC, fold_patch.sha(src)[:16],
    "applied" if done else "already patched"), flush=True)
assert not torch.cuda.is_available(), "CPU only: run with CUDA_VISIBLE_DEVICES="
assert V._TVE_UPFOLD is tve_upfold
V._offload_caches_for = lambda frame_pixels: False

sd = comfy.utils.load_torch_file(WEIGHTS)
vae = comfy.sd.VAE(sd=sd)
model = None
for m in [vae.first_stage_model] + list(vae.first_stage_model.modules()):
    if hasattr(m, "slicing_decode") and hasattr(m, "decoder"):
        model = m
        break
assert model is not None, "no module with slicing_decode"
ups = [m for m in model.decoder.modules() if isinstance(m, V.Upsample3D)]
print("model %s, %d upsamplers (temporal %s), slicing_latent_min_size %s" % (
    type(model).__name__, len(ups), [u.temporal_ratio for u in ups], getattr(model, "slicing_latent_min_size", None)),
    flush=True)
assert len(ups) == 3
w_ref = sd["decoder.up_blocks.1.upsamplers.0.conv.weight"].to(torch.float64)
w_mod = ups[1].conv.weight.detach().to(torch.float64).reshape(w_ref.shape)
print("vae_dtype %s, module weight dtype %s, up1 conv weight == file: %s" % (
    getattr(vae, "vae_dtype", None), ups[1].conv.weight.dtype, bool(torch.equal(w_ref, w_mod))), flush=True)
assert torch.equal(w_ref, w_mod), "module weights differ from the file (lossy load dtype?)"
zc = model.decoder.conv_in.in_channels if hasattr(model.decoder.conv_in, "in_channels") else 16
gen = torch.Generator().manual_seed(1234)
if LATENT:
    z_all = torch.load(LATENT, map_location="cpu").to(torch.float64)
else:
    z_all = torch.randn(1, zc, FRAMES, HW[0], HW[1], generator=gen, dtype=torch.float64)
print("latent", tuple(z_all.shape), flush=True)


def decode(z, fold, fault=None, dtype=torch.float64):
    V._TVE_UPFOLD = tve_upfold if fold else None
    tve_upfold._FAULT = fault
    model.to(dtype)
    t0 = time.time()
    with torch.no_grad():
        y = model.slicing_decode(z.to(dtype))
    return y.to(torch.float64), time.time() - t0


def cmp(a, b):
    d = (a - b).abs()
    return {"rel_max": float(d.max() / a.abs().max()), "rel_rms": float(d.pow(2).mean().sqrt() / a.pow(2).mean().sqrt())}


def per_frame(a, b):
    d = (a - b).abs()
    return [float(d[:, :, i].max() / a.abs().max()) for i in range(a.shape[2])]


res = {"vae_src": VAE_SRC, "vae_sha256": fold_patch.sha(src), "weights": WEIGHTS, "latent": list(z_all.shape),
       "gate_rel_max": GATE, "cases": {}, "controls": {}}
ok = True

for name, z in (("E1 slicing T=%d" % z_all.shape[2], z_all), ("E2 disabled T=2", z_all[:, :, :2])):
    tve_upfold.stats.update({k: 0 for k in tve_upfold.stats})
    ya, ta = decode(z, False)
    yb, tb = decode(z, True)
    c = cmp(ya, yb)
    c.update({"out_shape": list(ya.shape), "t_orig_s": round(ta, 1), "t_fold_s": round(tb, 1),
              "stats": dict(tve_upfold.stats), "out_absmax": float(ya.abs().max())})
    passed = c["rel_max"] <= GATE and tve_upfold.stats["torch"] > 0 and tve_upfold.stats["kernel"] == 0
    ok &= passed
    c["pass"] = passed
    res["cases"][name] = c
    print("%-22s out %s  rel_max %.3e rel_rms %.3e  orig %.0fs fold %.0fs  stats %s  %s" % (
        name, tuple(ya.shape), c["rel_max"], c["rel_rms"], ta, tb, tve_upfold.stats, "PASS" if passed else "FAIL"),
        flush=True)
    if name.startswith("E1"):
        ref1 = ya

z3 = z_all[:, :, :3]
ya3, _ = decode(z3, False)
for fault in ("ring_tag", "swap_phase", "no_edge"):
    yf, _ = decode(z3, True, fault)
    c = cmp(ya3, yf)
    c["per_frame_rel_max"] = per_frame(ya3, yf)
    diverged = c["rel_max"] > 1e-4
    ok &= diverged
    c["diverged"] = diverged
    res["controls"][fault] = c
    print("control %-10s rel_max %.3e rel_rms %.3e per-frame %s  %s" % (
        fault, c["rel_max"], c["rel_rms"], " ".join("%.0e" % v for v in c["per_frame_rel_max"]),
        "DIVERGES (ok)" if diverged else "DOES NOT DIVERGE (control broken)"), flush=True)
tve_upfold._FAULT = None

if CAPTURE:
    caught = {id(u): [] for u in ups}
    orig_run, orig_frames = tve_upfold.run, tve_upfold.frames

    def run_cap(up, source, ms, mc):
        if len(caught[id(up)]) < CAPTURE:
            caught[id(up)].append((source[0].detach().clone(), ms.name, "run"))
        return orig_run(up, source, ms, mc)

    def frames_cap(up, source, ms, mc):
        if len(caught[id(up)]) < CAPTURE:
            caught[id(up)].append((source[0].detach().clone(), ms.name, "frames"))
        return orig_frames(up, source, ms, mc)
    tve_upfold.run, tve_upfold.frames = run_cap, frames_cap
    try:
        decode(z_all, True, None, torch.float32)
    finally:
        tve_upfold.run, tve_upfold.frames = orig_run, orig_frames
    cap = {"blocks": []}
    for k, u in enumerate(ups):
        cap["blocks"].append({"index": k, "temporal_ratio": u.temporal_ratio,
                              "inputs": [(x, st, how) for x, st, how in caught[id(u)]]})
        print("captured up %d: %s" % (k, [(tuple(x.shape), st, how) for x, st, how in caught[id(u)]]), flush=True)
    torch.save(cap, os.path.join(OUT, "up_inputs.pt"))

res["verdict"] = "E2E_PASS" if ok else "E2E_FAIL"
tmp = os.path.join(OUT, "fold_e2e.json.tmp")
open(tmp, "w").write(json.dumps(res, indent=1))
os.replace(tmp, os.path.join(OUT, "fold_e2e.json"))
print(res["verdict"], flush=True)
