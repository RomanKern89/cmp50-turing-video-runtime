"""RT3 CPU gate: rt3_nodes.tail_frames + quant_u16 + RawWriter == stock SeedVR2PostProcessing(lab) + FrameInterpolate
+ SaveVideo's uint16 expression, BIT FOR BIT, using the real ComfyUI modules (imported read-only, device = CPU).

usage: python test_tail_cpu.py COMFY_ROOT NODES_DIR [--quick]
RIFE is the real IFNet class with seeded random weights (fp32 on the CPU). Inputs carry the prod layouts: the decoded
IMAGE is the movedim view of a (1, 3, T, H, W) tensor (VAEDecodeTiled), the reference is the movedim view of a
(T, 3, H, W) tensor (ImageScaleBy). Compared: every post-processed frame (float32 sha256), every output frame (float32
bitwise) and every uint16 frame; the layouts handed to lab_color_transfer and to IFNet (shape, stride, dtype).
Negative controls (each MUST be detected): fp16 content before LAB, 1 ulp on the LAB output, round instead of
truncate in the quantizer, a RIFE timestep off by 1e-3, two output frames swapped; RawWriter: path outside the raw
roots refused, byte-exact file + sidecar.
"""
import hashlib
import json
import os
import sys
import tempfile
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
COMFY, NODES = sys.argv[1], sys.argv[2]
QUICK = "--quick" in sys.argv
sys.path.insert(0, NODES)
sys.path.insert(0, COMFY)

import comfy.options  # noqa: E402
if hasattr(comfy.options, "enable_args_parsing"):
    comfy.options.enable_args_parsing()
_argv = sys.argv
sys.argv = [_argv[0], "--cpu"]
import comfy.cli_args  # noqa: E402
sys.argv = _argv
comfy.cli_args.args.cpu = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
import comfy.model_management as mm  # noqa: E402
assert mm.get_torch_device().type == "cpu", mm.get_torch_device()
import comfy.ldm.seedvr.color_fix as CF  # noqa: E402
import comfy_extras.nodes_seedvr as NS  # noqa: E402
import comfy_extras.nodes_frame_interpolation as NFI  # noqa: E402
from comfy_extras.frame_interpolation_models.ifnet import IFNet  # noqa: E402
import rt3_core as C  # noqa: E402
import rt3_nodes as N  # noqa: E402

FAILS = []
_IM = torch.inference_mode()   # ComfyUI runs nodes under inference_mode
_IM.__enter__()
mm.load_models_gpu = lambda *a, **k: None   # the stub interp model lives on the CPU (same call in both paths)


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)
    if not ok:
        FAILS.append(name)


def first(o):
    a = getattr(o, "args", None)
    if a is not None:
        return a[0]
    return o[0]


def bits(t):
    t = t.contiguous()
    return t.view(torch.int32) if t.dtype == torch.float32 else t


def beq(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))


# ------------------------------------------------------------------ layout recorders
REC = {"lab": [], "fwd": [], "feat": []}
_lab_orig = CF.lab_color_transfer


def _desc(t):
    return (tuple(t.shape), tuple(t.stride()), str(t.dtype), t.device.type, t.is_contiguous())


def lab_rec(c, s, *a, **k):
    REC["lab"].append((_desc(c), _desc(s)))
    return _lab_orig(c, s, *a, **k)


NS.lab_color_transfer = lab_rec      # stock: bound name in nodes_seedvr
CF.lab_color_transfer = lab_rec      # rt3: imported from color_fix at call time


class RecIFNet(IFNet):
    def forward(self, img0, img1, timestep=0.5, cache=None):
        REC["fwd"].append((_desc(img0), _desc(img1), _desc(timestep) if torch.is_tensor(timestep) else timestep))
        return super().forward(img0, img1, timestep=timestep, cache=cache)

    def extract_features(self, img):
        REC["feat"].append(_desc(img))
        return super().extract_features(img)


class TShift(RecIFNet):
    def forward(self, img0, img1, timestep=0.5, cache=None):
        return super().forward(img0, img1, timestep=timestep + 1e-3, cache=cache)


def make_ifnet(cls=RecIFNet, seed=11):
    m = cls(head_ch=4, channels=(64, 48, 32, 24, 16))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("beta"):
                p.copy_(torch.ones_like(p) + 0.01 * torch.randn(p.shape, generator=g))
            elif name.endswith("bias"):
                p.copy_(0.01 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.08 * torch.randn(p.shape, generator=g))
    return m.eval()


class Interp:
    def __init__(self, model, dtype=torch.float32):
        self.model = model.to(dtype)
        self.load_device = torch.device("cpu")
        self._dt = dtype

    def model_dtype(self):
        return self._dt


def frames(T, H, W, seed, kind):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand((T, 3, H, W), generator=g)
    yy = torch.linspace(0, 1, H).view(1, 1, H, 1)
    xx = torch.linspace(0, 1, W).view(1, 1, 1, W)
    tt = torch.arange(T, dtype=torch.float32).view(T, 1, 1, 1)
    smooth = 0.5 + 0.4 * torch.sin(6.0 * xx + 4.0 * yy + 0.7 * tt + torch.arange(3.0).view(1, 3, 1, 1))
    v = (0.7 * smooth + 0.3 * base).clamp(0, 1)
    if kind == "decoded":   # (1, 3, T, H, W) contiguous -> movedim view (T, H, W, 3), like VAEDecodeTiled
        x = v.permute(1, 0, 2, 3).contiguous().unsqueeze(0)
        img = x.movedim(1, -1).reshape(-1, H, W, 3)
    else:                   # (T, 3, H, W) contiguous -> movedim view, like ImageScaleBy
        img = v.contiguous().movedim(1, -1)
    return img


def stock_chain(dec, ref, interp, mult):
    post = first(NS.SeedVR2PostProcessing.execute(dec, ref, "lab"))
    out = first(NFI.FrameInterpolate.execute(interp, post, mult))
    q = [(out[i:i + 1].float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16) for i in range(out.shape[0])]
    return post, out, np.concatenate(q, 0)


def rt3_chain(dec, ref, interp, mult, quant="trunc", swap=None):
    outs, qs, ph = [], [], []

    def sink(f):
        outs.append(f.permute(0, 2, 3, 1).contiguous().clone())
        if quant == "trunc":
            q = C.quant_u16(f)
        else:
            q = (f.float() * 65535).clamp(0, 65535).round().to(torch.int32).to(torch.uint16)
        qs.append(q.permute(0, 2, 3, 1).contiguous().numpy())

    st = {}
    n = N.tail_frames(dec, ref, interp, mult, sink, st, ph)
    out = torch.cat(outs, 0)
    q = np.concatenate(qs, 0)
    if swap is not None and out.shape[0] > max(swap):
        i, j = swap
        out[[i, j]] = out[[j, i]]
        q[[i, j]] = q[[j, i]]
    return n, ph, out, q, st


def compare(name, dec, ref, mult, interp, stock=None, expect_equal=True, **kw):
    for k in REC:
        REC[k].clear()
    t0 = time.time()
    post, out_s, q_s = stock if stock is not None else stock_chain(dec, ref, interp, mult)
    rec_s = {k: list(v) for k, v in REC.items()}
    t1 = time.time()
    for k in REC:
        REC[k].clear()
    n, ph, out_r, q_r, st = rt3_chain(dec, ref, interp, mult, **kw)
    rec_r = {k: list(v) for k, v in REC.items()}
    t2 = time.time()
    ph_s = [hashlib.sha256(post[i].contiguous().numpy().tobytes()).hexdigest() for i in range(post.shape[0])]
    eq_post = ph == ph_s
    eq_out = n == out_s.shape[0] and beq(out_r, out_s.contiguous())
    eq_q = q_r.shape == q_s.shape and np.array_equal(q_r, q_s)
    eq_lay = rec_r == rec_s
    info = "frames %d->%d post %s out %s u16 %s layouts %s (stock %.2fs rt3 %.2fs)" % (
        dec.shape[0], n, eq_post, eq_out, eq_q, eq_lay, t1 - t0, t2 - t1)
    if expect_equal:
        check(name, eq_post and eq_out and eq_q and eq_lay, info)
        if not eq_lay:
            for k in rec_s:
                if rec_s[k] != rec_r[k]:
                    print("   layout %s stock %s" % (k, rec_s[k][:2]))
                    print("   layout %s rt3   %s" % (k, rec_r[k][:2]))
        if not eq_q and q_r.shape == q_s.shape:
            d = np.abs(q_r.astype(np.int64) - q_s.astype(np.int64))
            print("   u16 differs at %d of %d, max %d" % (int((d > 0).sum()), d.size, int(d.max())))
    else:
        check(name + " (negative control: must differ)", not (eq_post and eq_out and eq_q), info)
    return post, out_s, q_s


# ------------------------------------------------------------------ cases
interp = Interp(make_ifnet())
S = 64 if QUICK else 96
cases = [
    ("prod-like T4 x3", 4, S, 2 * S - 64, S, 2 * S - 64, 3),
    ("odd crop T3 x3", 3, S + 1, 2 * S - 62, S + 1, 2 * S - 62, 3),
    ("decoded larger T3 x2", 3, S + 4, 2 * S - 60, S, 2 * S - 64, 2),
    ("ref resize T3 x3", 3, S, 2 * S - 64, S + 4, 2 * S - 60, 3),
    ("single frame", 1, S, 2 * S - 64, S, 2 * S - 64, 3),
]
if not QUICK:
    cases.append(("long T7 x3", 7, S, 2 * S, S, 2 * S, 3))
keep = {}
for name, T, hd, wd, hr, wr, mult in cases:
    dec = frames(T, hd, wd, 1, "decoded")
    ref = frames(T, hr, wr, 2, "ref")
    st = compare(name, dec, ref, mult, interp)
    keep.setdefault("prod", (dec, ref, mult, st))

# stock determinism (the comparison is not trivially satisfied by a stale result)
dec, ref, mult, st = keep["prod"]
st2 = stock_chain(dec, ref, interp, mult)
check("stock rerun == stock (CPU determinism)", beq(st2[0].contiguous(), st[0].contiguous())
      and beq(st2[1].contiguous(), st[1].contiguous()) and np.array_equal(st2[2], st[2]))

# ------------------------------------------------------------------ negative controls
_up = N._upload_frame
N._upload_frame = lambda f, d: _up(f, d).half().float()
compare("fp16 content before LAB", dec, ref, mult, interp, stock=st, expect_equal=False)
N._upload_frame = _up

CF.lab_color_transfer = lambda c, s, *a, **k: torch.nextafter(lab_rec(c, s, *a, **k), torch.tensor(float("inf")))
compare("LAB output +1 ulp", dec, ref, mult, interp, stock=st, expect_equal=False)
CF.lab_color_transfer = lab_rec

compare("round instead of truncate", dec, ref, mult, interp, stock=st, expect_equal=False, quant="round")
compare("RIFE timestep +1e-3", dec, ref, mult, Interp(make_ifnet(TShift)), stock=st, expect_equal=False)
compare("two output frames swapped", dec, ref, mult, interp, stock=st, expect_equal=False, swap=(1, 2))

# ------------------------------------------------------------------ RawWriter (CPU path) + quantizer on extreme values
tmp = tempfile.mkdtemp(prefix="rt3raw_")
os.environ["CMP50_RT3_RAW_ROOTS"] = tmp
try:
    N.RawWriter("/etc/rt3bad", 4, 4, 60.0)
    check("RawWriter refuses a path outside the raw roots", False)
except ValueError as e:
    check("RawWriter refuses a path outside the raw roots", True, str(e)[:80])
x = torch.tensor([-1.0, -0.0, 0.0, 1e-9, 0.5 / 65535, 1.5 / 65535, 0.3, 0.9999999, 1.0, 1.5, float("inf"),
                  float("-inf")], dtype=torch.float32)
img = x.repeat(96 // x.numel() + 1)[:96].view(2, 4, 4, 3)
ref_q = (img.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
got_q = C.quant_u16(img).numpy()
check("quant_u16 == stock expression (edge values)", np.array_equal(ref_q, got_q))
w = N.RawWriter(os.path.join(tmp, "m1"), 4, 4, 60.0, metadata={"prompt": {"1": 2}})
open(os.path.join(tmp, "m1.json"), "w").close()   # stale sidecar from a previous run is removed by the next writer
w.abort()
w = N.RawWriter(os.path.join(tmp, "m1"), 4, 4, 60.0, metadata={"prompt": {"1": 2}})
check("RawWriter removes a stale sidecar first", "m1.json" in " ".join(w.removed))
w.put_cpu(ref_q)
info = w.close(extra={"t": 1})
data = open(os.path.join(tmp, "m1.rgb48"), "rb").read()
side = json.load(open(os.path.join(tmp, "m1.json"), encoding="utf-8"))
ok = (data == ref_q.astype("<u2").tobytes() and side["frames"] == 2 and side["frame_bytes"] == 4 * 4 * 6
      and side["bytes"] == len(data) and side["dtype"] == "uint16le" and side["metadata"] == {"prompt": {"1": 2}}
      and not os.path.exists(os.path.join(tmp, "m1.rgb48.part")))
check("RawWriter file bytes + sidecar", ok, "%d bytes" % len(data))
try:
    w = N.RawWriter(os.path.join(tmp, "m2"), 4, 4, 60.0)
    w.put_cpu(ref_q[:, :, :2])
    check("RawWriter refuses a wrong frame shape", False)
except ValueError:
    w.abort()
    check("RawWriter refuses a wrong frame shape", not os.path.exists(os.path.join(tmp, "m2.rgb48.part")))
for f in os.listdir(tmp):
    os.remove(os.path.join(tmp, f))
os.rmdir(tmp)

print("RESULT %s (%d fails: %s)" % ("PASS" if not FAILS else "FAIL", len(FAILS), ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
