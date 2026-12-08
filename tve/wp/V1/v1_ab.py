"""V1 GPU gate, VAE part. The current vae.py (A) and the V1 vae.py (B) in ONE process (same cuDNN choices, allocator,
clocks), loaded as separate module objects; each VAE model is built from its own module, so every method runs its own
module's code (comfy.sd reads comfy.ldm.seedvr.vae only to construct the wrapper, sd.py:608-609). TVE runtime = the
staged prod copy (tve_rt.py + v4 cubin). Real input: shot 040, src [14,39) lanczos x2 -> 2560x1440 (v1_prep.sh); the
prod nodes VAEEncodeTiled / VAEDecodeTiled with tile 1024, overlap 128, temporal 64/8 (as cmp50_video.add_upscale).
usage (root, ComfyUI venv, ONE GPU via CUDA_VISIBLE_DEVICES, prod env, inside a GPU window):
    v1_ab.py COMFY_ROOT STAGE_DIR FRAMES_RGB24 [N_FRAMES]
Gates (bit-exact = torch.equal on the node outputs):
  G0 staged files have the expected sha256; both modules TVE-on; GPU free at start
  G1 encode: B latent == A latent                      G2 decode of A's latent: B image == A image
  G3 peak allocated B <= A (encode and decode)         G4 TVE counters B == A per pass, err 0, staged runtime used
  G5 B really ran V1: push_frames(own=True) calls > 0 in B; A has no own path
Controls on the first 2 latent frames (5 output frames):
  C1 A decode twice -> equal (determinism; without it G1/G2 mean nothing)
  N1 NEG variant (V1 + the kept buffer written after the push) -> decode differs from A
Optional D1 pre-check (env V1_AB_V5=DIR with the v5 tve.py + tve_conv_v5.cubin; runs only if the clock allows,
env V1_AB_C_DEADLINE = epoch seconds by which C must have STARTED):
  G6 C = the V1 vae.py with the v5 runtime (its own module object, _tve preset): encode == A latent, decode == A image,
     TVE counters == A, err 0, and only v5 kernels were launched (tve5c_* at TVE_K2_CACHE_MB unset)
The node methods are called directly (VAEEncodeTiled.encode / VAEDecodeTiled.decode), not through the ComfyUI
executor, so no node-output cache (ERR-143829) can hand B or C the result of A.
Order: G1-G5, C1, N1, then the line V1_AB_CORE (the V1 verdict), then G6 if asked and the clock allows.
Prints RUN lines (time, peak, counters), one line per gate, then V1_AB ALL_PASS / SOME_FAIL.
V1_AB_DRY=1 (CPU, CUDA_VISIBLE_DEVICES=): setup only - sha256, module loads, the module swap, 3 VAE builds, input read.
"""
import collections
import hashlib
import importlib.util
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT, STAGE, RAW = sys.argv[1:4]
NF = int(sys.argv[4]) if len(sys.argv) > 4 else 25
TILE, OV, TT, TO = 1024, 128, 64, 8
H, W = 1440, 2560
SHA = {"vae_a.py": "ca1f7fdb1c843b33877977b11dc33f8af0b2f6268f07e2e7d88803a5d5949ae8",
       "vae_v1.py": "139ab4ead47a1e4525286710c815f0e87e7a0476b457cc0c6916099a4de09d3a",
       "vae_v1_neg_alias.py": "358f20e543bd9461ac1ec6ee1cc8b95419c69d450aef488415343cbf28cdc298",
       "tve_rt.py": "a4eaafb1aeca4fae2ce69fbdd247d9e36b1ebd9e423f582c0b3eab4c5db212bf",
       "tve_conv.cubin": "8df0d9b1e9ffe434dff8ba23874c613c49be0925c07a88cc6eef5e5b3d2f5c37"}
RESULTS = []
T0 = time.time()


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print("%-56s %s  %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def fatal(msg):
    print("G0 setup FAIL: %s" % msg, flush=True)
    print("V1_AB SOME_FAIL (setup)", flush=True)
    raise SystemExit(2)


DRY = os.environ.get("V1_AB_DRY") == "1"
sys.argv = [sys.argv[0]] + (["--cpu"] if DRY else [])
sys.path.insert(0, ROOT)
for k, v in (("CMP50_TVE", "1"), ("SEEDVR2_RESIDENT", "1"), ("SEEDVR2_CACHE_QUANT_BYTES", "4611686018427387904")):
    if os.environ.get(k) != v:
        fatal("env %s=%r, the prod env needs %r" % (k, os.environ.get(k), v))
bad = [f for f, h in SHA.items() if hashlib.sha256(open(os.path.join(STAGE, f), "rb").read()).hexdigest() != h]
if bad:
    fatal("sha256 mismatch: %s" % bad)

import numpy as np  # noqa: E402
import torch  # noqa: E402

if DRY:
    if torch.cuda.is_available():
        fatal("V1_AB_DRY=1 wants CUDA_VISIBLE_DEVICES= (CPU only)")
    import comfy.options  # noqa: E402
    comfy.options.enable_args_parsing()
else:
    if torch.cuda.device_count() != 1:
        fatal("exactly one visible GPU wanted, got %d" % torch.cuda.device_count())
    free, total = torch.cuda.mem_get_info()
    print("torch", torch.__version__, torch.cuda.get_device_name(0), "used at start %.2f GiB" % (
        (total - free) / 2 ** 30), flush=True)
    if total - free > 1.5 * 2 ** 30:
        fatal("GPU not free (%.2f GiB used): prod worker not /free'd or another process on the card" % (
            (total - free) / 2 ** 30))

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy.ldm.seedvr as PKG  # noqa: E402
import nodes  # noqa: E402

spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.tve_rt", os.path.join(STAGE, "tve_rt.py"))
RT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RT)
sys.modules["comfy.ldm.seedvr.tve_rt"] = RT
PKG.tve_rt = RT
PUSH = {}
V5DIR = os.environ.get("V1_AB_V5", "")
C_DEADLINE = float(os.environ.get("V1_AB_C_DEADLINE") or 0)
RT5 = None
K5 = collections.Counter()
if V5DIR:
    spec5 = importlib.util.spec_from_file_location("tve5_rt_v1ab", os.path.join(V5DIR, "tve.py"))
    RT5 = importlib.util.module_from_spec(spec5)
    spec5.loader.exec_module(RT5)
    _f5 = RT5._function

    def _f5_count(name, device, cubin=None, _o=_f5):
        K5[name] += 1
        return _o(name, device, cubin)
    RT5._function = _f5_count
    print("v5 runtime %s sha256 %s, cubin sha256 %s, K2 budget %d" % (
        RT5.__file__, hashlib.sha256(open(RT5.__file__, "rb").read()).hexdigest()[:16],
        hashlib.sha256(open(RT5._CUBIN, "rb").read()).hexdigest()[:16], RT5.K2_CACHE_BYTES), flush=True)


def load(fname, tag):
    spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", os.path.join(STAGE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not m._TVE_ON:
        fatal("%s: _TVE_ON is False" % fname)
    orig = m.CausalMemoryCache.push_frames
    c = PUSH.setdefault(tag, collections.Counter())
    if "own" in orig.__code__.co_varnames:
        def pf(self, key, frames, keep, own=False, _o=orig, _c=c):
            _c["own" if own else "copy"] += 1
            return _o(self, key, frames, keep, own)
    else:
        def pf(self, key, frames, keep, _o=orig, _c=c):
            _c["copy"] += 1
            return _o(self, key, frames, keep)
    m.CausalMemoryCache.push_frames = pf
    m.V1TAG = tag
    return m


def use(m):
    PKG.vae = m
    sys.modules["comfy.ldm.seedvr.vae"] = m


MA, MB, MX = load("vae_a.py", "A"), load("vae_v1.py", "B"), load("vae_v1_neg_alias.py", "X")
MC = None
if RT5 is not None:
    MC = load("vae_v1.py", "C")
    MC._tve = RT5   # _tve_mod() returns the preset module: C runs the v5 runtime, A and B the staged prod one
SD = comfy.utils.load_torch_file("/data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors")


def build(m):
    use(m)
    v = comfy.sd.VAE(sd=dict(SD))
    if type(v.first_stage_model) is not m.VideoAutoencoderKLWrapper:
        fatal("VAE %s not built from its own module" % m.V1TAG)
    return v


VA, VB, VX = build(MA), build(MB), build(MX)
VC = build(MC) if MC is not None else None
raw = np.fromfile(RAW, dtype=np.uint8)
if raw.size < NF * H * W * 3:
    fatal("frames file too small: %d bytes" % raw.size)
px = torch.from_numpy(raw[:NF * H * W * 3].reshape(1, NF, H, W, 3).copy()).float().div_(255.0)
del raw
print("input %s %.3f..%.3f  setup %.1f s" % (tuple(px.shape), px.min().item(), px.max().item(), time.time() - T0),
      flush=True)
enc_node, dec_node = nodes.VAEEncodeTiled(), nodes.VAEDecodeTiled()
check("G0 setup: sha256, prod env, free GPU, %d modules + VAEs, input" % (3 + (MC is not None)), True,
      "runtime %s, comfy %s" % (RT.__file__, os.path.dirname(os.path.dirname(os.path.dirname(comfy.sd.__file__)))))
if DRY:
    mods = [m for m in (MA, MB, MX, MC) if m is not None]
    print("modules distinct: %s; PKG.vae is the last built: %s; VA model module ok: %s" % (
        len({id(m) for m in mods}) == len(mods), PKG.vae is mods[-1],
        type(VA.first_stage_model) is MA.VideoAutoencoderKLWrapper))
    print("runtime routing: A->staged %s, B->staged %s, C->v5 %s" % (
        MA._tve_mod() is RT, MB._tve_mod() is RT, MC is None or MC._tve_mod() is RT5))
    print("V1_AB DRY_OK (setup only, nothing run)")
    raise SystemExit(0)


def unload():
    if hasattr(mm, "unload_all_models"):
        mm.unload_all_models()
    else:
        mm.free_memory(1e30, mm.get_torch_device())
    if hasattr(mm, "soft_empty_cache"):
        mm.soft_empty_cache()
    torch.cuda.empty_cache()


def run(m, v, kind, x, tag):
    use(m)
    unload()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n0 = dict(m._tve_n)
    t0 = time.time()
    with torch.inference_mode():
        out = (enc_node.encode(v, x, TILE, OV, TT, TO) if kind == "enc" else dec_node.decode(v, x, TILE, OV, TT, TO))[0]
    torch.cuda.synchronize()
    dt = time.time() - t0
    pk = torch.cuda.max_memory_allocated()
    d = {k: m._tve_n[k] - n0[k] for k in n0}
    print("RUN %-9s %6.2f s  peak alloc %.3f GB  tve %s  push %s" % (tag, dt, pk / 1e9, d, dict(PUSH[m.V1TAG])),
          flush=True)
    return out, dt, pk, d


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    return a == b


def diff(a, b):
    a, b = (a["samples"], b["samples"]) if isinstance(a, dict) else (a, b)
    if a.shape != b.shape:
        return "shapes %s vs %s" % (tuple(a.shape), tuple(b.shape))
    d = (a.float() - b.float()).abs()
    return "max abs %.3g, %d of %d elements differ" % (d.max().item(), int((d > 0).sum().item()), d.numel())


la, tae, pae, cae = run(MA, VA, "enc", px, "A enc")
lb, tbe, pbe, cbe = run(MB, VB, "enc", px, "B enc")
check("G1 encode %d frames: B latent == A latent" % NF, same(la, lb), "" if same(la, lb) else diff(la, lb))
del lb
ia, tad, pad, cad = run(MA, VA, "dec", la, "A dec")
ib, tbd, pbd, cbd = run(MB, VB, "dec", la, "B dec")
ok2 = same(ia, ib)
check("G2 decode %d frames: B image == A image" % NF, ok2, "image %s" % (tuple(ia.shape),) if ok2 else diff(ia, ib))
del ib
check("G3 peak alloc B <= A", pbe <= pae and pbd <= pad,
      "enc %.3f vs %.3f GB, dec %.3f vs %.3f GB" % (pbe / 1e9, pae / 1e9, pbd / 1e9, pad / 1e9))
ok4 = cae == cbe and cad == cbd and cae["err"] == 0 and cad["err"] == 0 and MA._tve is RT and MB._tve is RT
check("G4 TVE counters B == A per pass, err 0, staged runtime", ok4,
      "enc %s dec %s | B enc %s dec %s" % (cae, cad, cbe, cbd))
tot = {k: cae[k] + cad[k] for k in cae}
if NF == 25:
    want = {"taps": 3240, "buf": 648, "shape": 150, "err": 0}
    print("INFO counters A enc+dec %s; p_ab1024.log 2026-12-08 (2 enc + 2 dec, 25 f, tile 1024) / 2 = %s -> %s" % (
        tot, want, "same" if tot == want else "DIFFERENT (look why before trusting G4)"), flush=True)
check("G5 B ran the V1 path (own pushes), A has none", PUSH["B"]["own"] > 0 and PUSH["A"]["own"] == 0,
      "A %s B %s" % (dict(PUSH["A"]), dict(PUSH["B"])))
print("TIME encode A %.2f s B %.2f s (B/A %.4f) | decode A %.2f s B %.2f s (B/A %.4f)" % (
    tae, tbe, tbe / tae, tad, tbd, tbd / tad), flush=True)
l2 = dict(la, samples=la["samples"][:, :, :2].contiguous())
a2, _, _, ca2 = run(MA, VA, "dec", l2, "A dec2")
a2b, _, _, ca2b = run(MA, VA, "dec", l2, "A dec2'")
x2, _, _, cx = run(MX, VX, "dec", l2, "X dec2")
check("C1 A decode twice (2 latent frames) -> equal, both computed", same(a2, a2b) and ca2 == ca2b
      and ca2["taps"] + ca2["buf"] > 0, ("counters %s / %s" % (ca2, ca2b)) + ("" if same(a2, a2b) else
                                                                           " | " + diff(a2, a2b)))
check("N1 NEG kept buffer written after the push -> differs", not same(a2, x2) and cx["err"] == 0,
      diff(a2, x2) if a2.shape == x2.shape else "shapes differ")
del a2, a2b, x2
core = [n for n, ok in RESULTS if not ok]
print("V1_AB_CORE %s (G0-G5, C1, N1: %d checks, %d failed, %.1f s)" % (
    "ALL_PASS" if not core else "SOME_FAIL", len(RESULTS), len(core), time.time() - T0), flush=True)
if VC is None:
    print("G6 (D1 pre-check, V1 + v5 runtime) NOT RUN: V1_AB_V5 not set", flush=True)
elif C_DEADLINE and time.time() > C_DEADLINE:
    print("G6 (D1 pre-check, V1 + v5 runtime) NOT RUN: clock (%.0f s past the start deadline)" % (
        time.time() - C_DEADLINE), flush=True)
else:
    lc, tce, pce, cce = run(MC, VC, "enc", px, "C enc")
    okc1 = same(la, lc)
    del lc
    ic, tcd, pcd, ccd = run(MC, VC, "dec", la, "C dec")
    okc2 = same(ia, ic)
    dc = "" if okc2 else diff(ia, ic)
    del ic
    v5only = bool(K5) and all(k.startswith("tve5") for k in K5)
    check("G6 D1 pre-check: V1 + v5 runtime == A (enc, dec), counters, v5 kernels", okc1 and okc2 and cce == cae
          and ccd == cad and MC._tve is RT5 and v5only,
          "enc %s dec %s %s| counters enc %s dec %s | kernels %s | time enc %.2f dec %.2f s (vs A %.2f / %.2f) | "
          "peak enc %.3f dec %.3f GB" % (okc1, okc2, dc, cce, ccd, dict(K5), tce, tcd, tae, tad, pce / 1e9,
                                         pcd / 1e9))
del ia

print("total %.1f s, peak alloc overall %.2f GB" % (time.time() - T0, torch.cuda.max_memory_allocated() / 1e9),
      flush=True)
fails = [n for n, ok in RESULTS if not ok]
print("V1_AB %s (%d checks, %d failed)" % ("ALL_PASS" if not fails else "SOME_FAIL", len(RESULTS), len(fails)),
      flush=True)
