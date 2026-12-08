"""RT6 GPU gate - ONE entry for the main agent's window (gpuwin.sh sets CUDA_VISIBLE_DEVICES=N; one card).
Parts (default all; ~10 min on one CMP 50HX; hard limit RT6_GATE_LIMIT_S, default 840 s):
  kernel  K-3 halo conv v6 vs the production v5 cubin: torch.equal on the 10 tve_bench4 shapes x {e, v3} x raster {0,1}
          (+ fp32-reference error), negative controls (centre<->corner tap swap, 1-px shift) must break equality;
          speed: v5 "e" vs v6 "e" on the same raster (tve.py rule), 3 interleaved repeats of >= 0.6 s loops, TF with the
          SM clock and board power sampled DURING each loop (nvidia-smi -lms 100, read-only), TF/GHz, % of the HMMA peak
          (1024 FLOP/clk/SM) at the measured clock
  fold    module level on the real upsampler weights and REAL activations (up_inputs_real.pt from fold_real.py):
          folded kernel path (tve_upfold -> tve6u_up2x) and the unfolded fp16 path (cuDNN) vs an fp64 reference on the
          GPU; gate: folded rel RMS <= 1.10 x unfolded and 2x2 pattern <= 0.5 x the fp16 floor; negative control
          (phase tables swapped) must fail. Speed at the 4K shapes (up_blocks.1 360x640x512 G=2, up_blocks.2
          720x1280x256 G=3): folded kernel vs unfolded (1x1 expansion cuDNN + v5 3x3x3 over the hi-res frames)
  e2e     the real vae.py transformed by fold_patch.py (prod tree imports, TVE base patch on as in prod), real still
          encoded to a 9-frame latent, decoded three ways: A unfolded fp16 (prod path), B folded fp16 (kernel),
          C fp32 reference (unfolded). Gate: PSNR(B,C) >= PSNR(A,C) - 0.2 dB, phase-locked error components (period
          2/4/8 px) of B <= max(2 x A's, 1e-4); negative control: B with phase-swapped composite tables must fail.
usage (root, prod venv): rt6_gate.py [kernel] [fold] [e2e] [--small] [--v5 CUBIN] [--v6 CUBIN] [--out DIR]
  --small   tiny shapes (local smoke test of the script on another GPU; never a gate result)
Writes OUT/gate_<ts>.json; last line RT6_GATE_PASS / RT6_GATE_FAIL (with the failed parts).
"""
import ctypes
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types

sys.dont_write_bytecode = True   # imports from the prod tree must not leave .pyc files there
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


RT6 = os.path.dirname(os.path.abspath(__file__))
OUT = _arg("--out", "/data/ep01/ops4k/RT6")
V5 = _arg("--v5", "/home/lmserver/rt6/ref_v5/v5_sm_75.cubin")   # v5 source md5 b901ce8a, the base of v6
V6 = _arg("--v6", os.path.join(RT6, "tve_conv_v6.cubin"))
V5K = _arg("--v5k", "/home/lmserver/tve5/tve_conv_v5.cubin")   # k1v1's own build of the same source (info check)
COMFY = _arg("--comfy", "/opt/ai/ComfyUI")
VAE_SRC = _arg("--vae", "/opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py")
WEIGHTS = _arg("--weights", "/data/ai-models/vae/seedvr2_ema_vae_fp16.safetensors")
UPW = _arg("--upw", os.path.join(OUT, "up_weights.safetensors"))
STILL = _arg("--still", os.path.join(OUT, "real_still.png"))
SMALL = "--small" in sys.argv
CPU = "--cpu" in sys.argv   # plumbing smoke test of the e2e part on a CPU (fp32 stands in for fp16): never a gate result
PARTS = [p for p in ("kernel", "fold", "e2e") if p in sys.argv] or ["kernel", "fold", "e2e"]
if CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    PARTS = ["e2e"]
LIMIT = int(os.environ.get("RT6_GATE_LIMIT_S", "540"))
TS = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
os.environ["TVE6_CUBIN"] = V6


def _timeout(signum, frame):
    print("RT6_GATE_FAIL timeout after %d s" % LIMIT, flush=True)
    print("SOME_FAIL timeout", flush=True)
    os._exit(3)


if hasattr(signal, "SIGALRM"):   # (no SIGALRM on Windows: local smoke tests only)
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(LIMIT)
sys.path.insert(0, RT6)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tve6  # noqa: E402
import up_fold as U  # noqa: E402

dev = torch.device("cpu" if CPU else "cuda")
CL = torch.channels_last_3d
props = types.SimpleNamespace(name="cpu", multi_processor_count=0) if CPU else torch.cuda.get_device_properties(0)
SMS = props.multi_processor_count
PHYS = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]


def _smi_id():
    """nvidia-smi does not follow CUDA_VISIBLE_DEVICES: address the card by the PCI bus id torch reports."""
    bus = getattr(props, "pci_bus_id", None)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return PHYS
    for line in out.splitlines():
        idx, _, bid = [v.strip() for v in line.partition(",")]
        try:
            if bus is not None and int(bid.split(":")[1], 16) == int(bus):
                return bid
        except (IndexError, ValueError):
            continue
    return PHYS


SMI_ID = "-" if CPU else _smi_id()
print("RT6 gate %s: torch %s, %s (%d SMs), CUDA_VISIBLE_DEVICES=%s, nvidia-smi id %s, parts %s%s; v5 %s; v6 %s" % (
    TS, torch.__version__, props.name, SMS, PHYS, SMI_ID, PARTS, " SMALL" if SMALL else "", V5, V6), flush=True)
res = {"ts": TS, "device": props.name, "sms": SMS, "phys": PHYS, "parts": PARTS, "small": SMALL, "cpu": CPU, "v5": V5,
       "v6": V6}
fails = []


# ---- telemetry: nvidia-smi read-only query loop -----------------------------------------------------------------------
class Telemetry:
    def __init__(self, idx):
        self.samples = []
        self.p = None
        if CPU:
            return
        q = "clocks.sm,power.draw,clocks_event_reasons.sw_power_cap"
        cmd = ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits", "-i", str(idx), "-lms", "100"]
        try:
            self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.p = None
            return
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            parts = [v.strip() for v in line.split(",")]
            try:
                mhz, w = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                continue
            cap = len(parts) > 2 and parts[2].lower().startswith("active")
            self.samples.append((time.time(), mhz, w, cap))

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return None
        return {"mhz": sum(x[1] for x in s) / len(s), "w": sum(x[2] for x in s) / len(s),
                "cap_frac": sum(x[3] for x in s) / len(s), "n": len(s)}

    def stop(self):
        if self.p:
            self.p.terminate()


tele = Telemetry(SMI_ID)


def timed(fn, min_s=0.6):
    """(ms per call, telemetry over the loop): warm-up, a quick estimate, then a loop of >= min_s."""
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    fn()
    torch.cuda.synchronize()
    est = max(time.time() - t0, 1e-4)
    reps = max(3, int(min_s / est))
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    w0 = time.time()
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    w1 = time.time()
    return e0.elapsed_time(e1) / reps, tele.window(w0 + 0.1 * (w1 - w0), w1)


def tf_row(fl, ms, tel):
    tf = fl / ms / 1e9
    r = {"tf": tf, "ms": ms}
    if tel:
        r.update(tel)
        r["tf_per_ghz"] = tf / (tel["mhz"] / 1000.0)
        r["pct_peak"] = 100.0 * tf * 1e12 / (1024.0 * SMS * tel["mhz"] * 1e6)
    return r


# ---- v5 launcher (production cubin, own ctypes struct: independent of tve.py versions) -------------------------------
class P5(ctypes.Structure):
    _fields_ = tve6._Params._fields_[:18]


def v5_conv(frames, table, bias, resid, raster, variant, cubin=None):
    kt = len(frames)
    _, c, z, hp, wp = frames[0].shape
    n = table.shape[0]
    h, w = hp - 2, wp - 2
    out = torch.empty((1, n, z, h, w), dtype=torch.float16, device=dev, memory_format=CL)
    p = P5()
    p.in0 = frames[0].data_ptr()
    p.in1 = frames[1].data_ptr() if kt > 1 else 0
    p.in2 = frames[2].data_ptr() if kt > 2 else 0
    p.w = table.data_ptr()
    p.bias = bias.data_ptr() if bias is not None else 0
    p.res = resid.data_ptr() if resid is not None else 0
    p.out = out.data_ptr()
    p.in_zstride = frames[0].stride(2)
    p.out_zstride = h * w * n
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, h * w, raster
    fn = tve6._function("tve5_conv3x3" + ("_e" if variant == "e" else ""), dev, cubin or V5)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    m = h * w
    gx, gy = (-(-m // 128), n // 128) if raster else (n // 128, -(-m // 128))
    tve6._check(tve6._lib.cuLaunchKernel(fn, gx, gy, z, 128, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
                                         args, None), "launch v5")
    return out


def padded(c, kt, h, w, gen_scale=1.0):
    x = torch.zeros(1, c, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = (torch.randn(1, c, kt, h, w, device=dev) * gen_scale).to(torch.float16)
    return x


# =======================================================================================================================
def part_kernel():
    shapes = [(128, 128, 1, 256, 384, True), (512, 512, 3, 96, 160, False), (256, 256, 1, 720, 1280, True),
              (128, 128, 1, 1440, 2560, False), (128, 128, 1, 1440, 2560, True), (512, 512, 3, 360, 640, True),
              (512, 512, 1, 360, 640, False), (256, 128, 1, 1440, 2560, False), (128, 128, 1, 37, 101, True),
              (256, 256, 3, 45, 77, True)]
    if SMALL:
        shapes = [(128, 128, 1, 37, 101, True), (256, 256, 3, 45, 77, True), (128, 128, 3, 64, 96, False)]
    if os.environ.get("RT6_SHAPES"):   # "cin,cout,kt,h,w,res;..." (local looks only)
        shapes = [tuple(int(v) for v in t.split(",")[:5]) + (t.split(",")[5] == "1",)
                  for t in os.environ["RT6_SHAPES"].split(";")]
    rows, ok = [], True
    torch.manual_seed(4321)
    for si, (cin, cout, kt, h, w, use_res) in enumerate(shapes):
        x = padded(cin, kt, h, w)
        wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
        table = tve6.table_from(wt)
        b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
        rs = (torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL) if use_res else None
        frames = [x[:, :, i:i + 1] for i in range(kt)]
        ref = F.conv3d(x.float(), wt.float(), b.float())
        if use_res:
            ref += rs.float()
        eqs = {}
        eqs_k = None
        for variant in ("e", ""):
            for raster in (0, 1):
                y5 = v5_conv(frames, table, b, rs, raster, variant)
                y6 = tve6.conv3x3h(frames, table, b, residual=rs, raster=raster, variant=variant)
                torch.cuda.synchronize()
                eqs["%s/r%d" % (variant or "v3", raster)] = bool(torch.equal(y5, y6))
                if variant == "e" and raster == 0:
                    rel6 = ((y6.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
                    if V5K and os.path.exists(V5K):   # info: k1v1's cubin of the same v5 source
                        eqs_k = bool(torch.equal(v5_conv(frames, table, b, rs, raster, variant, V5K), y6))
                del y5, y6
        neg = {}
        if si in (0, len(shapes) - 1):
            y5 = v5_conv(frames, table, b, rs, 0, "e")
            tb = table.clone()
            tb[:, 0, 0, [4, 0]] = tb[:, 0, 0, [0, 4]]
            neg["tap_swap_equal"] = bool(torch.equal(tve6.conv3x3h(frames, tb, b, residual=rs), y5))
            xs = torch.roll(x, shifts=1, dims=4).contiguous(memory_format=CL)
            neg["shift_equal"] = bool(torch.equal(tve6.conv3x3h([xs[:, :, i:i + 1] for i in range(kt)], table, b,
                                                               residual=rs), y5))
            del y5, xs, tb
        raster = 1 if cout * cin * kt * 9 * 2 > tve6.RASTER_WEIGHT_BYTES else 0
        fl = 2.0 * cout * cin * kt * 9 * h * w
        sp5, sp6 = [], []
        for _ in range(3):
            ms, tel = timed(lambda: v5_conv(frames, table, b, rs, raster, "e"))
            sp5.append(tf_row(fl, ms, tel))
            ms, tel = timed(lambda: tve6.conv3x3h(frames, table, b, residual=rs, raster=raster, variant="e"))
            sp6.append(tf_row(fl, ms, tel))
        med = lambda rr, k: sorted(r.get(k, float("nan")) for r in rr)[1]  # noqa: E731
        row = {"shape": [cin, cout, kt, h, w, use_res], "raster": raster, "equal": eqs, "equal_k1v1_cubin": eqs_k,
               "neg": neg,
               "rel_v6_fp32ref": rel6, "v5": sp5, "v6": sp6}
        shape_ok = all(eqs.values()) and not any(neg.values()) and rel6 < 2e-3
        ok &= shape_ok
        rows.append(row)
        print("K %3d->%3d kt=%d %4dx%4d res=%d r%d | equal %s (k1v1 cubin %s) | neg %s | v5 %.1f TF v6 %.1f TF (x%.3f) @ %.0f/%.0f MHz "
              "%.0f/%.0f W cap %.0f%% | v6 %.1f TF/GHz %.0f%% peak | %s" % (
                  cin, cout, kt, h, w, use_res, raster, "ALL" if all(eqs.values()) else eqs, eqs_k, neg or "-",
                  med(sp5, "tf"), med(sp6, "tf"), med(sp6, "tf") / med(sp5, "tf"), med(sp5, "mhz"), med(sp6, "mhz"),
                  med(sp5, "w"), med(sp6, "w"), 100 * med(sp6, "cap_frac"), med(sp6, "tf_per_ghz"),
                  med(sp6, "pct_peak"), "PASS" if shape_ok else "FAIL"), flush=True)
        del x, wt, table, b, rs, frames, ref
        torch.cuda.empty_cache()
    return ok, rows


# =======================================================================================================================
class UpFake:   # Upsample3D stand-in (weak-referenceable and hashable, like the nn.Module)
    pass


class MS:
    def __init__(self, name):
        self.name = name


def make_up(w, tr):
    w1, b1, w3, b3 = w
    up = UpFake()
    up.temporal_up, up.temporal_ratio = tr == 2, tr
    up.upscale_conv = types.SimpleNamespace(weight=w1.to(dev, torch.float16), bias=b1.to(dev, torch.float16))
    up.conv = UpFake()
    up.conv.weight, up.conv.bias = w3.to(dev, torch.float16), b3.to(dev, torch.float16)
    return up


def h16(t):
    return t.to(torch.float16).to(t.dtype)


def pattern_rel(d, ref_rms):
    """RMS of the 2x2 phase-locked component of the error d (N, T, H, W), relative to ref_rms."""
    m = torch.stack([d[:, :, a::2, b::2].mean() for a in range(2) for b in range(2)])
    return float((m - m.mean()).pow(2).mean().sqrt() / ref_rms)


def load_st(path):
    """safetensors reader (8-byte header length, JSON header, raw little-endian data) without the package."""
    dt = {"F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16, "F64": torch.float64}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = torch.frombuffer(bytearray(blob[a:b]), dtype=dt[v["dtype"]]).reshape(v["shape"]).clone()
    return out


def part_fold():
    import tve_upfold
    tve_upfold._kernel_mod = lambda: tve6
    sd = load_st(UPW)
    if SMALL:
        inputs = {0: [(torch.randn(1, 512, 2, 12, 20), "DISABLED", "run")],
                  1: [(torch.randn(1, 512, 1, 16, 24), "ACTIVE", "run")],
                  2: [(torch.randn(1, 256, 1, 24, 40), "ACTIVE", "run")]}
    else:
        inputs = torch.load(os.path.join(OUT, "up_inputs_real.pt"))
    rows, ok = [], True
    for blk, tr in ((0, 2), (1, 2), (2, 1)):
        pre = "decoder.up_blocks.%d.upsamplers.0." % blk
        w = [sd[pre + k] for k in ("upscale_conv.weight", "upscale_conv.bias", "conv.weight", "conv.bias")]
        x = inputs[blk][0][0][0].to(dev)               # (C, F, h, w) fp32 real activation
        x16 = x.to(torch.float16)
        wd = [t.to(dev, torch.float32) for t in w]       # fp32 reference of the fp16 values (error ~1e-7 << 2e-4;
        ref = U.ref_upsample(x16.float(), *wd, tr).double()   # fp64 on Turing is too slow for a 10-min window)
        rr = float(ref.pow(2).mean().sqrt())
        floor = float((h16(ref) - ref).pow(2).mean().sqrt()) / rr
        # unfolded fp16 path (cuDNN): expansion -> fp16 -> shuffle -> causal pad -> 3x3x3 -> fp16
        w16 = [t.to(dev, torch.float16) for t in w]
        c = x.shape[0]
        e = F.conv3d(x16[None], w16[0], w16[1])
        _, _, f, hh, ww = e.shape
        e = e.view(1, 2, 2, tr, c, f, hh, ww).permute(0, 4, 5, 3, 6, 1, 7, 2).reshape(1, c, f * tr, 2 * hh, 2 * ww)
        if tr == 2:
            e = torch.cat((e[:, :, :1], e[:, :, 2:]), dim=2)
        ep = torch.cat((e[:, :, :1], e[:, :, :1], e), dim=2)
        unf_cudnn = F.conv3d(ep, w16[2], w16[3], padding=(0, 1, 1))[0].double()
        # the prod form of the unfolded 3x3x3 conv: TVE (v5 cubin; fp32 accumulation, one output rounding)
        zt = ep.shape[2] - 2
        epp = torch.zeros(1, c, ep.shape[2], ep.shape[3] + 2, ep.shape[4] + 2, dtype=torch.float16, device=dev)
        epp = epp.contiguous(memory_format=CL)
        epp[:, :, :, 1:-1, 1:-1] = ep
        unf = v5_conv([epp[:, :, i:i + zt] for i in range(3)], tve6.table_from(w16[2]), w16[3], None, 0, "e")
        unf = unf[0].double()
        # folded kernel path, DISABLED; composite rounding: default (sum) and, for information, round-to-nearest
        up = make_up(w, tr)
        rn_out = None
        for rmode in ("rn", tve_upfold.ROUND):
            tve_upfold.ROUND = rmode
            tve_upfold._states.pop(up, None)
            for k in tve_upfold.stats:
                tve_upfold.stats[k] = 0
            fo = tve_upfold.run(up, [x16[None].contiguous(memory_format=CL)], MS("DISABLED"), None)[0].double()
            if rmode == "rn":
                rn_out = fo
        st = dict(tve_upfold.stats)
        # negative control: phase tables swapped in every cached composite
        for entry in tve_upfold._states[up]["comp"].values():
            entry["table"] = entry["table"][[0, 2, 1, 3]].contiguous()
        bad = tve_upfold.run(up, [x16[None].contiguous(memory_format=CL)], MS("DISABLED"), None)[0].double()
        torch.cuda.synchronize()

        def m(o):
            d = o - ref
            return {"rel_rms": float(d.pow(2).mean().sqrt()) / rr, "pat": pattern_rel(d, rr), "max": float(d.abs().max())}
        mu, mf, mb, mc, mr = m(unf), m(fo), m(bad), m(unf_cudnn), m(rn_out)
        ratio = mf["rel_rms"] / mu["rel_rms"]
        gate = ratio <= 1.10 and mf["pat"] <= 0.5 * floor and st["kernel"] > 0 and st["torch"] == 0
        neg_fail = not (mb["rel_rms"] / mu["rel_rms"] <= 1.10)
        ok &= gate and neg_fail
        row = {"block": blk, "input": list(x.shape), "floor": floor, "unfolded": mu, "unfolded_cudnn": mc,
               "folded": mf, "folded_rn": mr, "ratio": ratio, "round": tve_upfold.ROUND, "neg_swapped": mb,
               "stats": st, "pass": gate and neg_fail}
        rows.append(row)
        print("F up_blocks.%d %s | floor %.2e | unfolded(TVE) rel %.3e pat %.1e [cuDNN %.3e] | folded(%s) rel %.3e pat "
              "%.1e (x%.3f) [rn %.3e pat %.1e] | neg swap rel %.2e %s | %s %s" % (
                  blk, tuple(x.shape), floor, mu["rel_rms"], mu["pat"], mc["rel_rms"], tve_upfold.ROUND, mf["rel_rms"],
                  mf["pat"], ratio, mr["rel_rms"], mr["pat"], mb["rel_rms"], "fails (ok)" if neg_fail else
                  "PASSES (control broken)", st, "PASS" if gate and neg_fail else "FAIL"), flush=True)
        del ref, unf, unf_cudnn, fo, rn_out, bad, e, ep, epp
        torch.cuda.empty_cache()
    # speed at the 4K decoder shapes (one output frame, steady-state signature)
    torch.manual_seed(5)
    sp = []
    # up_blocks.1: a full 4K frame (low-res 360x640); up_blocks.2: half a 4K frame (360x1280 of 720x1280: three padded
    # hi-res frames of a full frame would need 5.7 GB); per-pixel costs, so the ratios hold for the full frame
    shapes = [(1, 512, 360, 640, 2, ((0, 0), (0, 1), (1, 0))), (2, 256, 360, 1280, 1, ((0, 0), (1, 0), (2, 0)))]
    if SMALL:
        shapes = [(1, 512, 36, 64, 2, ((0, 0), (0, 1), (1, 0))), (2, 256, 72, 128, 1, ((0, 0), (1, 0), (2, 0)))]
    for blk, c, h, w, tr, sig in shapes:
        pre = "decoder.up_blocks.%d.upsamplers.0." % blk
        wsd = [sd[pre + k].to(torch.float64) for k in ("upscale_conv.weight", "upscale_conv.bias", "conv.weight",
                                                        "conv.bias")]
        wc, bc = U.fold_weights(*wsd, tr, sig)
        g = wc.shape[3]
        tab = U.round_fp16(wc, "sum").to(torch.float16).reshape(4, c, c // 32, 32, g, 2, 2).permute(
            0, 1, 4, 2, 5, 6, 3).contiguous().to(dev)
        btab = bc.to(torch.float32).reshape(4, 4, c).contiguous().to(dev)
        lo = padded(c, g, h, w)
        lframes = [lo[:, :, i:i + 1] for i in range(g)]
        out = torch.empty((1, c, 1, 2 * h, 2 * w), dtype=torch.float16, device=dev, memory_format=CL)
        ms_f, tel_f = timed(lambda: tve6.up_conv(lframes, tab, btab, out))
        # unfolded: expansion of one input frame (tr phases x 4 spatial, cuDNN 1x1) + v5 3x3x3 over 3 hi-res frames
        w1 = sd[pre + "upscale_conv.weight"].to(dev, torch.float16)
        b1 = sd[pre + "upscale_conv.bias"].to(dev, torch.float16)
        xin = lo[:, :, :1, 1:-1, 1:-1].contiguous(memory_format=CL)
        ms_e, tel_e = timed(lambda: F.conv3d(xin, w1, b1))
        hi = padded(c, 3, 2 * h, 2 * w, 0.5)
        hframes = [hi[:, :, i:i + 1] for i in range(3)]
        w3t = tve6.table_from(sd[pre + "conv.weight"].to(dev, torch.float16))
        b3 = sd[pre + "conv.bias"].to(dev, torch.float16)
        rast = 1 if c * c * 27 * 2 > tve6.RASTER_WEIGHT_BYTES else 0
        ms_c, tel_c = timed(lambda: v5_conv(hframes, w3t, b3, None, rast, "e"))
        ms_h, tel_h = timed(lambda: tve6.conv3x3h(hframes, w3t, b3, raster=rast, variant="e"))
        fl_f = 2.0 * c * c * g * 4 * (2 * h) * (2 * w)
        fl_u = 2.0 * c * c * 27 * (2 * h) * (2 * w) + 2.0 * c * c * 4 * tr * h * w / tr
        row = {"block": blk, "lowres": [c, h, w], "G": g, "fold": tf_row(fl_f, ms_f, tel_f), "expand_ms": ms_e,
               "conv_v5": tf_row(2.0 * c * c * 27 * 4 * h * w, ms_c, tel_c),
               "conv_v6": tf_row(2.0 * c * c * 27 * 4 * h * w, ms_h, tel_h)}
        # one expansion call makes tr output frames; the unfolded path's pixel-shuffle copy is NOT counted (in its favour)
        row["speedup_vs_v5"] = (ms_e / tr + ms_c) / ms_f
        row["speedup_vs_v6"] = (ms_e / tr + ms_h) / ms_f
        sp.append(row)
        print("S up_blocks.%d %dx%dx%d G=%d | fold %.1f ms (%.1f TF real, %.1f TF unfolded-equiv) | unfolded: expand "
              "%.1f ms + v5 3x3x3 %.1f ms (%.1f TF) / v6 %.1f ms (%.1f TF) | speedup x%.2f (vs v5) x%.2f (vs v6) | "
              "%.0f MHz %.0f W" % (blk, h, w, c, g, ms_f, row["fold"]["tf"], fl_u / ms_f / 1e9, ms_e, ms_c,
                                   row["conv_v5"]["tf"], ms_h, row["conv_v6"]["tf"], row["speedup_vs_v5"],
                                   row["speedup_vs_v6"], row["fold"].get("mhz", 0), row["fold"].get("w", 0)),
              flush=True)
        del lo, hi, out, tab, w3t
        torch.cuda.empty_cache()
    return ok, {"module": rows, "speed": sp}


# =======================================================================================================================
def part_e2e():
    os.environ["CMP50_TVE_UPFOLD"] = "1"
    os.environ["CMP50_TVE"] = "1"
    sys.path.insert(1, COMFY)
    saved_argv = sys.argv
    sys.argv = [sys.argv[0]]
    import comfy.cli_args
    comfy.cli_args.args.cpu = CPU
    import comfy.model_management  # noqa: F401
    import fold_patch
    import tve_upfold
    tve_upfold._kernel_mod = lambda: tve6
    import comfy.ldm.seedvr as P
    sys.modules["comfy.ldm.seedvr.tve_upfold"] = tve_upfold
    P.tve_upfold = tve_upfold
    text, _ = fold_patch.transform(open(VAE_SRC, "rb").read().decode("utf-8"))
    vpath = os.path.join(OUT, "vae_upfold_gate.py")
    open(vpath, "wb").write(text.encode("utf-8"))
    spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", vpath)
    V = importlib.util.module_from_spec(spec)
    sys.modules["comfy.ldm.seedvr.vae"] = V
    spec.loader.exec_module(V)
    P.vae = V
    import comfy.sd
    import comfy.utils
    from PIL import Image
    import numpy as np
    sys.argv = saved_argv
    V._offload_caches_for = lambda frame_pixels: False
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(WEIGHTS))
    model = next(m for m in [vae.first_stage_model] + list(vae.first_stage_model.modules())
                 if hasattr(m, "slicing_decode") and hasattr(m, "decoder"))
    hgt, wid, frames = (128, 224, 5) if SMALL else (512, 896, 9)
    half = torch.float32 if CPU else torch.float16
    img = Image.open(STILL).convert("RGB")
    sc = (hgt + 8) / img.height
    img = img.resize((max(int(img.width * sc), wid + 4 * frames + 8), hgt + 8), Image.LANCZOS)
    a = torch.from_numpy(np.asarray(img).copy()).float().div(255.0)
    x0 = (a.shape[1] - wid - 4 * frames) // 2
    vid = torch.stack([a[4:4 + hgt, x0 + 4 * t:x0 + 4 * t + wid] for t in range(frames)])
    x = (vid.permute(3, 0, 1, 2)[None].contiguous() * 2 - 1).to(dev)
    model.to(dev, half)
    model.device = dev
    with torch.no_grad():
        z = model.slicing_encode(x.to(half)).chunk(2, dim=1)[0].float()

    def sync():
        if not CPU:
            torch.cuda.synchronize()

    def decode(fold, dtype, swap=False):
        V._TVE_UPFOLD = tve_upfold if fold else None
        V._TVE_ON = dtype == torch.float16   # the prod TVE base path (v4) for the fp16 decodes, cuDNN for fp32
        model.to(dev, dtype)
        for k in tve_upfold.stats:
            tve_upfold.stats[k] = 0
        if swap:
            tve_upfold._states.clear()
            real = tve_upfold.composite

            def bad(up, sig, device, dtype_):
                e = real(up, sig, device, dtype_)
                if e["table"] is not None and not e.get("_swapped"):
                    e["table"] = e["table"][[0, 2, 1, 3]].contiguous()
                    e["_swapped"] = True
                return e
            tve_upfold.composite = bad
            tve_upfold._FAULT = "swap_phase"   # the same fault on the torch fallback path (CPU, or a kernel refusal)
        try:
            sync()
            t0 = time.time()
            with torch.no_grad():
                y = model.slicing_decode(z.to(dtype))
            sync()
            dt = time.time() - t0
        finally:
            if swap:
                tve_upfold.composite = real
                tve_upfold._FAULT = None
                tve_upfold._states.clear()   # drop the swapped composites
        return y.float(), dt, dict(tve_upfold.stats)

    yc, tc, _ = decode(False, torch.float32)
    _, ta0, _ = decode(False, half)          # first runs: TVE tables / fold composites are built (once per process)
    ya, ta, _ = decode(False, half)
    _, tb0, stb0 = decode(True, half)
    yb, tb, stb = decode(True, half)
    yn, _, stn = decode(True, half, swap=True)

    def psnr(u, v):
        return float(10 * torch.log10(4.0 / (u.clamp(-1, 1) - v.clamp(-1, 1)).pow(2).mean()))

    def locked(d, per):
        m = torch.stack([d[..., i::per, j::per].mean() for i in range(per) for j in range(per)])
        return float((m - m.mean()).pow(2).mean().sqrt())
    r = {"video": list(x.shape), "latent": list(z.shape), "t_fp32_s": tc, "t_unfold_s": ta, "t_fold_s": tb,
         "t_unfold_first_s": ta0, "t_fold_first_s": tb0, "stats_fold_first": stb0,
         "psnr_unfold": psnr(ya, yc), "psnr_fold": psnr(yb, yc), "psnr_fold_vs_unfold": psnr(yb, ya),
         "psnr_neg": psnr(yn, yc), "stats_fold": stb, "stats_neg": stn}
    for per in (2, 4, 8):
        r["locked%d_unfold" % per] = locked(ya - yc, per)
        r["locked%d_fold" % per] = locked(yb - yc, per)
    ok_psnr = r["psnr_fold"] >= r["psnr_unfold"] - 0.2
    ok_lock = all(r["locked%d_fold" % p] <= max(2 * r["locked%d_unfold" % p], 1e-4) for p in (2, 4, 8))
    ok_neg = r["psnr_neg"] < r["psnr_unfold"] - 3.0
    ok_stats = stb["kernel"] > 0 and stb["torch"] == 0 and stb["kernel_err"] == 0 and stb["built"] == 0
    r["pass"] = ok_psnr and ok_lock and ok_neg and ok_stats
    print("E decode %s -> %s | PSNR vs fp32: unfolded %.2f dB, folded %.2f dB (fold vs unfold %.2f) | locked err "
          "p2 %.1e/%.1e p4 %.1e/%.1e p8 %.1e/%.1e (unfold/fold) | neg swap %.2f dB %s | time fp32 %.1fs unfold %.2fs "
          "fold %.2fs (first runs %.1fs / %.1fs, composites built %d) | stats %s | %s" % (
              tuple(z.shape), tuple(yc.shape), r["psnr_unfold"], r["psnr_fold"], r["psnr_fold_vs_unfold"],
              r["locked2_unfold"], r["locked2_fold"], r["locked4_unfold"], r["locked4_fold"], r["locked8_unfold"],
              r["locked8_fold"], r["psnr_neg"], "fails (ok)" if ok_neg else "PASSES (control broken)", tc, ta, tb,
              ta0, tb0, stb0["built"], stb, "PASS" if r["pass"] else "FAIL"), flush=True)
    return r["pass"], r


for name, fn in (("kernel", part_kernel), ("fold", part_fold), ("e2e", part_e2e)):
    if name not in PARTS:
        continue
    t0 = time.time()
    try:
        ok, data = fn()
    except Exception as exc:   # a crashed part is a failed part, with its reason in the log
        import traceback
        traceback.print_exc()
        ok, data = False, {"error": repr(exc)}
    res[name] = data
    res[name + "_s"] = time.time() - t0
    if not ok:
        fails.append(name)
    print("== part %s %s in %.0f s" % (name, "PASS" if ok else "FAIL", time.time() - t0), flush=True)

tele.stop()
res["verdict"] = "RT6_GATE_PASS" if not fails else "RT6_GATE_FAIL " + ",".join(fails)
if CPU or SMALL:
    res["verdict"] = "RT6_SMOKE_ONLY (%s; not a gate) %s" % ("cpu" if CPU else "small", res["verdict"])
path = os.path.join(OUT, "gate_%s%s.json" % (TS, "_small" if SMALL else ""))
tmp = path + ".tmp"
open(tmp, "w").write(json.dumps(res, indent=1, default=float))
os.replace(tmp, path)
print("json", path)
print(res["verdict"], flush=True)
print("ALL_PASS" if not fails and not (CPU or SMALL) else "SOME_FAIL %s" % (",".join(fails) or "smoke-mode"), flush=True)
sys.exit(0 if not fails else 1)
