"""RT3 CPU gate: _rt3_tiled_vae (rt3_blend_block.py) == stock tiled_vae (taken from a real vae.py) BIT FOR BIT.

usage: python test_blend_cpu.py BLOCK_PY STOCK_VAE_PY [--quick]
The stock tiled_vae and _seedvr2_clamped_spatial_overlap are extracted from STOCK_VAE_PY with ast and exec'd with
the intermediate device = CPU (as in prod). A stub VAE (deterministic, inconsistent between tiles so that the weights
matter) stands in for SeedVR2. Equality is bitwise (int view: -0.0 != +0.0, NaN == same NaN). Negative controls: a
tile shifted by 1 latent px, a weight off by 1 ulp, tiles accumulated in reverse order, a reciprocal-multiply
division, a tile of an unexpected shape (must take the stock fallback) -- each MUST be detected.
"""
import ast
import importlib.util
import os
import sys
import time
import types

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import torch  # noqa: E402

BLOCK, STOCK = sys.argv[1], sys.argv[2]
QUICK = "--quick" in sys.argv
DEV = torch.device("cuda" if "--cuda" in sys.argv else "cpu")   # --cuda: both paths run the stub VAE on the card
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
FAILS = []
# --infer: everything under torch.inference_mode, as ComfyUI executes nodes (the 20:25Z gate failure: an in-place copy
# into an inference tensor from the stager's worker thread). CMP50_RT3_CPU_STAGER=thread: the threaded stager on CPU.
INFER = "--infer" in sys.argv
if INFER:
    _IM = torch.inference_mode()
    _IM.__enter__()
EXP_STAGER = "_Rt3Stager" if DEV.type == "cuda" or os.environ.get("CMP50_RT3_CPU_STAGER") == "thread" else "_Rt3SyncStager"
print("mode: device %s, inference_mode %s, expected stager %s" % (DEV, torch.is_inference_mode_enabled(), EXP_STAGER),
      flush=True)


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------ the RT3 block, standalone
spec = importlib.util.spec_from_file_location("rt3_blend_block", BLOCK)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

# ------------------------------------------------------------------ the stock tiled_vae from the real file
src = open(STOCK, encoding="utf-8").read()
tree = ast.parse(src)
want = {"tiled_vae", "_seedvr2_clamped_spatial_overlap"}
segs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want}
assert set(segs) == want, segs.keys()


class _PB:
    def __init__(self, total):
        self.total = total

    def update(self, n):
        pass


mm = types.SimpleNamespace(intermediate_device=lambda: torch.device("cpu"))
ns = {"torch": torch, "ProgressBar": _PB, "comfy": types.SimpleNamespace(model_management=mm)}
exec(segs["_seedvr2_clamped_spatial_overlap"], ns)
exec(segs["tiled_vae"], ns)
stock_tiled_vae = ns["tiled_vae"]
print("stock tiled_vae from %s (%d lines)" % (STOCK, segs["tiled_vae"].count("\n") + 1))


# ------------------------------------------------------------------ stub VAE
class StubVAE:
    spatial_downsample_factor = 8
    temporal_downsample_factor = 4

    def __init__(self, bad_tile=None):
        self.calls = 0
        self.bad_tile = bad_tile

    @staticmethod
    def _tile_key(t):
        return float(t.float().sum()) * 1e-3

    def slicing_decode(self, z):
        self.calls += 1
        b, c, d, h, w = z.shape
        zf = z.float()
        base = zf[:, :3].repeat_interleave(8, dim=3).repeat_interleave(8, dim=4)        # (b,3,d,8h,8w)
        frames = [base[:, :, 0]]
        for i in range(1, d):
            for s in range(4):
                a = (s + 1) / 4.0
                frames.append(base[:, :, i - 1] * (1 - a) + base[:, :, i] * a)
        out = torch.stack(frames, dim=2)                                                   # (b,3,4d-3,8h,8w)
        yy = torch.arange(8 * h, device=z.device).float().view(1, 1, 1, -1, 1)
        xx = torch.arange(8 * w, device=z.device).float().view(1, 1, 1, 1, -1)
        k = self._tile_key(z)
        out = torch.tanh(out + 0.05 * torch.sin(yy * 0.37 + xx * 0.11 + k))            # per-tile inconsistent
        if self.bad_tile is not None and self.calls == self.bad_tile:
            out = out[:, :, :-1]                                                           # one frame short
        return out.to(z.dtype)

    def encode(self, x):
        self.calls += 1
        if x.ndim == 4:
            x = x.unsqueeze(2)
        b, c, d, h, w = x.shape
        xf = x.float()
        hp, wp = (-h) % 8, (-w) % 8
        xf = torch.nn.functional.pad(xf, (0, wp, 0, hp))
        pooled = torch.nn.functional.avg_pool3d(xf, (1, 8, 8))                            # (b,3,d,ceil h/8,ceil w/8)
        pooled = pooled[:, :, ::4]                                                         # (b,3,(d+3)//4,..)
        lat = torch.cat([torch.sin(pooled * (i + 1) + self._tile_key(x)) for i in range(6)], dim=1)[:, :16]
        lat = lat.to(x.dtype)
        if lat.shape[2] == 1:
            lat = lat.squeeze(2)                                                           # single latent frame: 4-D
        return lat


def bits(t):
    t = t.contiguous()
    return t.view({torch.float16: torch.int16, torch.float32: torch.int32, torch.bfloat16: torch.int16}[t.dtype])


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride() and torch.equal(bits(a), bits(b))


def info(a, b):
    if a is None:
        return "rt3 returned None"
    if a.shape != b.shape or a.dtype != b.dtype:
        return "shape/dtype %s %s vs %s %s" % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)
    d = (a.double() - b.double()).abs()
    nb = int((bits(a) != bits(b)).sum())
    return "max|d| %.3g, %d elements differ in bits (of %d), strides %s vs %s" % (float(d.max()), nb, a.numel(), a.stride(), b.stride())


def run_pair(name, x, tile, ov, encode, env=None, rt3_out=None, expect_none=False):
    env = env or {}
    x = x.to(DEV)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    err = None
    try:
        t0 = time.time()
        ref = stock_tiled_vae(x, StubVAE(), tile_size=tile, tile_overlap=ov, encode=encode)
        t1 = time.time()
        try:
            got = B._rt3_tiled_vae(x, StubVAE(), tile, ov, encode, rt3_out)
        except Exception as e:  # noqa: BLE001  (reported as a FAIL with the message, the run goes on)
            got, err = None, e
        t2 = time.time()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if expect_none:
        check(name, got is None, "single tile -> stock path")
        return ref, got
    if rt3_out == "processed":
        ref = ref.to(dtype=torch.float32, copy=True).add_(1.0).div_(2.0).clamp_(0.0, 1.0)   # sd.py output path
    if err is not None:
        check(name, False, "RT3 raised %s: %s" % (type(err).__name__, str(err).splitlines()[0] if str(err) else ""))
        return ref, None
    st = dict(B.RT3_LAST)
    ok = got is not None and same_bits(got, ref) and st.get("stager") == EXP_STAGER
    check(name, ok, "%s -> %s | stock %.2fs rt3 %.2fs | tiles %s cells %s d2h %.1fMB parked %.1fMB stager %s %s" % (
        tuple(x.shape), tuple(ref.shape), t1 - t0, t2 - t1, st.get("tiles"), st.get("cells"),
        st.get("d2h_bytes", 0) / 1e6, st.get("parked_bytes", 0) / 1e6, st.get("stager"),
        "" if ok else ("expected stager %s; " % EXP_STAGER) + (info(got, ref) if got is not None else "")))
    return ref, got


g = torch.Generator().manual_seed(7)
# decode, prod geometry (tile 1024 px / overlap 128 px over a 180x320 latent), 2 latent frames -> 5 output frames
zl = (torch.randn(1, 16, 2, 180, 320, generator=g) * 0.7).half()
dec_tile, dec_ov = (1024, 1024), (128, 128)
ref_dec, _ = run_pair("decode prod 1440x2560 fp16 (default: tchunk 4, park all)", zl, dec_tile, dec_ov, False)
run_pair("decode prod, park next", zl, dec_tile, dec_ov, False, env={"CMP50_RT3_PARK": "next"})
run_pair("decode prod, park none", zl, dec_tile, dec_ov, False, env={"CMP50_RT3_PARK": "none"})
run_pair("decode prod, park all, tchunk 1", zl, dec_tile, dec_ov, False, env={"CMP50_RT3_PARK": "all", "CMP50_RT3_TCHUNK": "1"})
run_pair("decode prod, processed (sd.py fp32 + process_output)", zl, dec_tile, dec_ov, False, rt3_out="processed")
# odd geometry: short last tiles, the skip rule, many cells
zo = (torch.randn(1, 16, 3, 37, 53, generator=g)).half()
run_pair("decode odd 37x53 latent, tile 128/32", zo, (128, 128), (32, 32), False)
run_pair("decode odd, tile 96x160 overlap 40x24", zo, (96, 160), (40, 24), False)
run_pair("decode batch 2, fp32 latent", torch.randn(2, 16, 2, 30, 41, generator=g), (128, 128), (32, 32), False)
run_pair("decode single tile -> None", zo[:, :, :, :10, :10].contiguous(), (128, 128), (32, 32), False, expect_none=True)
# encode: pixels in [-1,1] fp16, prod geometry; and a single-frame clip (4-D latent path)
if not QUICK:
    xp = (torch.rand(1, 3, 5, 1440, 2560, generator=g) * 2 - 1).half()
    run_pair("encode prod 5x1440x2560 tile 1024/128", xp, (1024, 1024), (128, 128), True)
xs = (torch.rand(1, 3, 1, 200, 328, generator=g) * 2 - 1).half()
run_pair("encode single frame 200x328 tile 128/32", xs, (128, 128), (32, 32), True)
run_pair("encode 9 frames 136x200 tile 64x96 ov 16x24", (torch.rand(1, 3, 9, 136, 200, generator=g) * 2 - 1).half(),
         (64, 96), (16, 24), True)

# ------------------------------------------------------------------ negative controls (each MUST be detected)
zn = zo.float().to(DEV)       # fp32 latent -> fp32 output: a 1-ulp fp32 change is not rounded away by the fp16 cast
ref_n = stock_tiled_vae(zn, StubVAE(), tile_size=(128, 128), tile_overlap=(32, 32), encode=False)


def neg(label, patch, undo):
    patch()
    try:
        try:
            got = B._rt3_tiled_vae(zn, StubVAE(), (128, 128), (32, 32), False, None)
            caught = not same_bits(got, ref_n)
            how = info(got, ref_n)
        except B._Rt3Fallback as e:
            caught, how = True, "fallback: %s" % e
    finally:
        undo()
    check("negative control caught: " + label, caught, how)


orig_plan = B._rt3_plan


def shift_tile():
    def p(*a, **k):
        tiles, den, cells = orig_plan(*a, **k)
        y0, y1, x0, x1 = tiles[1]["src"]
        tiles[1]["src"] = (y0, y1, x0 - 1, x1 - 1) if x0 > 0 else (y0, y1, x0 + 1, x1 + 1)
        return tiles, den, cells
    B._rt3_plan = p


def ulp_weight():
    def p(*a, **k):
        tiles, den, cells = orig_plan(*a, **k)
        for t in tiles:                       # the device copy of the weights is cached per shape: nudge all
            fw = t["fw"].clone()
            flat = fw.view(-1)
            i = flat.numel() // 2
            flat[i] = torch.nextafter(flat[i], torch.tensor(2.0))
            t["fw"] = fw
        return tiles, den, cells
    B._rt3_plan = p


def reverse_order():
    def p(*a, **k):
        tiles, den, cells = orig_plan(*a, **k)
        n = len(tiles)
        for c in cells:                       # run and accumulate the tiles last-to-first
            c["cover"] = [n - 1 - i for i in reversed(c["cover"])]
        return tiles[::-1], den, cells
    B._rt3_plan = p


def restore():
    B._rt3_plan = orig_plan


neg("tile shifted by 1 latent px", shift_tile, restore)
neg("one weight +1 ulp", ulp_weight, restore)
neg("tiles accumulated in reverse order", reverse_order, restore)

# reciprocal-multiply division instead of tensor / tensor
orig_div = torch.Tensor.__truediv__


def recip_div(a, b):
    if isinstance(b, torch.Tensor) and b.dim() == 5 and a.dtype == torch.float32:
        return a * (1.0 / b)
    return orig_div(a, b)


neg("reciprocal multiply instead of division", lambda: setattr(torch.Tensor, "__truediv__", recip_div),
    lambda: setattr(torch.Tensor, "__truediv__", orig_div))

# a tile of an unexpected shape must raise _Rt3Fallback (the stock body then runs)
try:
    B._rt3_tiled_vae(zn, StubVAE(bad_tile=2), (128, 128), (32, 32), False, None)
    torch.cuda.synchronize() if DEV.type == "cuda" else None
    check("unexpected tile shape -> _Rt3Fallback", False, "no exception")
except B._Rt3Fallback as e:
    check("unexpected tile shape -> _Rt3Fallback", True, str(e))

print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), ",".join(FAILS)))
sys.exit(0 if not FAILS else 1)
