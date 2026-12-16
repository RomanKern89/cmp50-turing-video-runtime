"""RT3 CPU gate: Cmp50RT3VAEDecodeTiled / Cmp50RT3VAEEncodeTiled == stock VAEDecodeTiled / VAEEncodeTiled with the REAL
SeedVR2 VAE (prod weights, read-only) through the real nodes.py / sd.py on the CPU, BIT FOR BIT (values, shape, dtype,
strides). The RT3-patched vae.py (rt3_patch.py output of the prod file) is loaded as comfy.ldm.seedvr.vae in this
process only; the stock nodes run on the same patched module with rt3 off (the block's stock path = original body,
bitwise, test_blend_cpu). On the CPU the VAE runs in fp32 (prod: fp16 on the card) - this gate covers the node plumbing
(argument math, sd.py preamble, rt3=True call, processed output, layout); the fp16/card side is the GPU gate.

usage: test_vae_nodes_cpu.py COMFY_ROOT NODES_DIR PATCHED_VAE_PY [VAE_NAME]
Cases: decode latent (1,16,2,24,40) -> 5 frames 192x320 with tile 128 / overlap 32 (6 spatial tiles); encode those
frames back with tile 128 / 32; decode with odd tile 96 / overlap 24. Each RT3 node must report path "rt3" (no
fallback) with > 1 tile. Negative control: one latent element +1e-2 -> the RT3 decode differs from the stock one.
"""
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
COMFY, NODES, PATCHED = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["CMP50_RT3_ALLOW_CPU"] = "1"   # the block takes CPU tensors only with this (prod: card tensors only)
os.environ["CMP50_RT3_CPU_STAGER"] = "thread"   # the threaded stager (worker-thread copies, as on the card)
VAE_NAME = sys.argv[4] if len(sys.argv) > 4 else "seedvr2_ema_vae_fp16.safetensors"
sys.path.insert(0, NODES)
sys.path.insert(0, COMFY)
os.chdir(COMFY)

import comfy.options  # noqa: E402
if hasattr(comfy.options, "enable_args_parsing"):
    comfy.options.enable_args_parsing()
_argv = sys.argv
sys.argv = [_argv[0], "--cpu"]
import comfy.cli_args  # noqa: E402
sys.argv = _argv
comfy.cli_args.args.cpu = True

import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
import comfy.model_management as mm  # noqa: E402
assert mm.get_torch_device().type == "cpu", mm.get_torch_device()

# the RT3-patched vae.py replaces comfy.ldm.seedvr.vae in THIS process (prod file untouched)
import comfy.ldm.seedvr  # noqa: E402
spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", PATCHED)
VMOD = importlib.util.module_from_spec(spec)
sys.modules["comfy.ldm.seedvr.vae"] = VMOD
spec.loader.exec_module(VMOD)
comfy.ldm.seedvr.vae = VMOD
assert "rt3" in open(PATCHED, encoding="utf-8").read(), "not an RT3-patched vae.py"

import nodes  # noqa: E402
import utils.extra_config  # noqa: E402
_xp = os.path.join(COMFY, "extra_model_paths.yaml")
if os.path.isfile(_xp):   # as main.py does (the VAE lives under /data/ai-models/vae)
    utils.extra_config.load_extra_path_config(_xp)
import rt3_nodes as N  # noqa: E402

FAILS = []
_IM = torch.inference_mode()
_IM.__enter__()


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)
    if not ok:
        FAILS.append(name)


def bits(t):
    t = t.contiguous()
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16) if t.dtype == torch.float16 else t


def same(a, b):
    return (tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and a.stride() == b.stride()
            and torch.equal(bits(a), bits(b)))


def desc(a, b):
    s = "shape %s/%s dtype %s/%s stride %s/%s" % (tuple(a.shape), tuple(b.shape), a.dtype, b.dtype, a.stride(), b.stride())
    if a.shape == b.shape:
        d = (a.float() - b.float()).abs()
        s += " max|d| %.3g, %d differ" % (float(d.max()), int((bits(a) != bits(b)).sum()))
    return s


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


t0 = time.time()
vae = nodes.VAELoader().load_vae(VAE_NAME)[0]
fsm = vae.first_stage_model
print("VAE %s loaded in %.1fs: dtype %s device %s, decode_tiled rt3-capable %s, handles_tiling %s" % (
    VAE_NAME, time.time() - t0, vae.vae_dtype, vae.device, N._rt3_patched(fsm, "decode_tiled"),
    getattr(vae, "handles_tiling", None)), flush=True)
check("patched module in use", N._rt3_patched(fsm, "decode_tiled") and N._rt3_patched(fsm, "encode_tiled"),
      type(fsm).__module__)

g = torch.Generator().manual_seed(11)
lat = torch.randn((1, 16, 2, 24, 40), generator=g, dtype=torch.float32)


def rt3_call(tag, fn):
    """Run an RT3 node; an exception is a FAIL with its message (the 20:25Z gate failure was one), not a crash."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        check("%s raised nothing" % tag, False, "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
        return None


def dec_pair(tag, latent, tile, ov, ts=64, tov=8):
    t1 = time.time()
    a = nodes.VAEDecodeTiled().decode(vae, {"samples": latent}, tile, ov, ts, tov)[0]
    t2 = time.time()
    N.LAST_STATS.pop("Cmp50RT3VAEDecodeTiled", None)
    b = rt3_call("decode %s" % tag, lambda: N.Cmp50RT3VAEDecodeTiled().decode(vae, {"samples": latent}, tile, ov, ts, tov)[0])
    t3 = time.time()
    if b is None:
        return a, None
    st = N.LAST_STATS.get("Cmp50RT3VAEDecodeTiled", {})
    bl = st.get("blend") or {}
    check("decode %s" % tag, same(a, b), "%s | stock %.1fs rt3 %.1fs | sha %s" % (desc(a, b), t2 - t1, t3 - t2, sha(a)))
    check("decode %s path rt3, %s tiles, threaded stager" % (tag, bl.get("tiles")), st.get("path") == "rt3"
          and (bl.get("tiles") or 0) > 1 and bl.get("stager") == "_Rt3Stager",
          "stats %s stager %s" % ({k: st.get(k) for k in ("path", "frames", "seconds")}, bl.get("stager")))
    return a, b


print("inference_mode %s, CMP50_RT3_CPU_STAGER=%s" % (torch.is_inference_mode_enabled(), os.environ.get("CMP50_RT3_CPU_STAGER")), flush=True)
img, img_rt3 = dec_pair("192x320 tile 128/32", lat, 128, 32)
dec_pair("192x320 tile 96/24", lat, 96, 24)

t1 = time.time()
ea = nodes.VAEEncodeTiled().encode(vae, img, 128, 32, 64, 8)[0]["samples"]
t2 = time.time()
N.LAST_STATS.pop("Cmp50RT3VAEEncodeTiled", None)
eb = rt3_call("encode", lambda: N.Cmp50RT3VAEEncodeTiled().encode(vae, img, 128, 32, 64, 8)[0]["samples"])
t3 = time.time()
st = N.LAST_STATS.get("Cmp50RT3VAEEncodeTiled", {})
check("encode 5x192x320 tile 128/32", eb is not None and same(ea, eb), "%s | stock %.1fs rt3 %.1fs" % (
    desc(ea, eb) if eb is not None else "-", t2 - t1, t3 - t2))
check("encode path rt3, %s tiles, threaded stager" % (st.get("blend") or {}).get("tiles"), eb is not None and st.get("path") == "rt3"
      and ((st.get("blend") or {}).get("tiles") or 0) > 1 and (st.get("blend") or {}).get("stager") == "_Rt3Stager",
      "stats %s" % {k: st.get(k) for k in ("path", "seconds", "blend")})

bad = lat.clone()
bad[0, 3, 1, 12, 20] += 1e-2
nb = rt3_call("decode bad latent", lambda: N.Cmp50RT3VAEDecodeTiled().decode(vae, {"samples": bad}, 128, 32, 64, 8)[0])
if nb is not None:
    check("negative control: latent element +1e-2 -> RT3 decode differs from stock", not same(img, nb), desc(img, nb))
os.environ.pop("CMP50_RT3_ALLOW_CPU")
fb = rt3_call("decode refused", lambda: N.Cmp50RT3VAEDecodeTiled().decode(vae, {"samples": lat}, 128, 32, 64, 8)[0])
st = N.LAST_STATS.get("Cmp50RT3VAEDecodeTiled", {})
check("block refused (CPU tensors without the test switch) -> node fallback, output still == stock",
      fb is not None and st.get("path") == "rt3-fallback" and same(img, fb), "path %s, %s" % (st.get("path"), desc(img, fb) if fb is not None else "-"))
_pd = tempfile.mkdtemp(prefix="rt3probe_")
_pr = rt3_call("Cmp50RT3Probe under inference_mode", lambda: N.Cmp50RT3Probe().run(img, "t", _pd))
check("Cmp50RT3Probe under inference_mode", _pr is not None and len(os.listdir(_pd)) == 1, str(os.listdir(_pd)))
shutil.rmtree(_pd, ignore_errors=True)
print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
