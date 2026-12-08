"""RT6: light correctness checks of the v6 cubin on the local RTX 3070 (sm_86 build of the same source) - tiny shapes, a few
launches (the card runs the user's miner: nothing heavy, no timing). Not a substitute for the sm_75 gate on the CMP.
  A  tve6h_conv3x3[_e] vs tve5_conv3x3[_e] (sm_86 build of the v5 source, same K-2 table): torch.equal, both rasters,
     ragged shapes; plus error vs an fp32 reference; negative controls (table slices swapped, input shifted) must differ
  B  tve6u_up2x vs up_fold.fold_conv (fp64, same fp16 composites and inputs): within fp16 output rounding; and vs the
     unfolded fp64 reference; negative controls (phase tables swapped, border classes permuted) must fail
  C  tve_upfold.run / frames on CUDA fp16 through the kernel vs the unfolded fp64 reference (glue: table layout, ring)
usage (dronecv env): python local_test_v6.py V6_SM86_CUBIN V5_SM86_CUBIN
"""
import ctypes
import os
import sys
import types

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
V6, V5 = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.environ["TVE6_CUBIN"] = V6
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tve6  # noqa: E402
import up_fold as U  # noqa: E402

dev = torch.device("cuda")
CL = torch.channels_last_3d
torch.manual_seed(77)
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
ok_all = True


class P5(ctypes.Structure):
    _fields_ = tve6._Params._fields_[:18]


def v5_conv(frames, table, bias, res, raster, variant):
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
    p.res = res.data_ptr() if res is not None else 0
    p.out = out.data_ptr()
    p.in_zstride = frames[0].stride(2)
    p.out_zstride = h * w * n
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, h * w, raster
    fn = tve6._function("tve5_conv3x3" + ("_e" if variant == "e" else ""), dev, V5)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    m = h * w
    gx, gy = (-(-m // 128), n // 128) if raster else (n // 128, -(-m // 128))
    tve6._check(tve6._lib.cuLaunchKernel(fn, gx, gy, z, 128, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
                                         args, None), "launch v5")
    return out


def padded(c, kt, h, w):
    x = torch.zeros(1, c, kt, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = torch.randn(1, c, kt, h, w, device=dev).to(torch.float16)
    return x


print("== A: halo conv v6 vs v5 (sm_86 builds)")
for cin, cout, kt, h, w, use_res in [(128, 128, 1, 37, 101, True), (256, 256, 3, 45, 77, True),
                                     (128, 128, 2, 16, 16, False), (32, 128, 3, 9, 20, True),
                                     (128, 256, 1, 8, 16, False), (64, 128, 3, 24, 40, True), (32, 128, 1, 1, 1, False)]:
    x = padded(cin, kt, h, w)
    wt = (torch.randn(cout, cin, kt, 3, 3, device=dev) * (1.0 / (cin * kt * 9) ** 0.5)).to(torch.float16)
    table = tve6.table_from(wt)
    b = (torch.randn(cout, device=dev) * 0.1).to(torch.float16)
    res = (torch.randn(1, cout, 1, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL) if use_res else None
    frames = [x[:, :, i:i + 1] for i in range(kt)]
    ref = F.conv3d(x.float(), wt.float(), b.float())
    if use_res:
        ref += res.float()
    line = "%3d->%3d kt=%d %3dx%3d res=%d |" % (cin, cout, kt, h, w, use_res)
    shape_ok = True
    for variant in ("e", ""):
        for raster in (0, 1):
            y5 = v5_conv(frames, table, b, res, raster, variant)
            y6 = tve6.conv3x3h(frames, table, b, residual=res, raster=raster, variant=variant)
            torch.cuda.synchronize()
            eq = torch.equal(y5, y6)
            rel = ((y6.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            shape_ok &= eq and rel < 2e-3
            line += " %s/r%d %s rel %.1e" % (variant or "v3", raster, "EQ" if eq else "DIFF(max %.3g)" % (
                (y5.float() - y6.float()).abs().max().item()), rel)
    tbad = table.clone()
    tbad[:, 0, 0, [4, 0]] = tbad[:, 0, 0, [0, 4]]   # centre tap <-> corner tap: changes even a 1x1 output
    nb = torch.equal(tve6.conv3x3h(frames, tbad, b, residual=res), v5_conv(frames, table, b, res, 0, "e"))
    xs = torch.roll(x, shifts=1, dims=4).contiguous(memory_format=CL)
    ns = torch.equal(tve6.conv3x3h([xs[:, :, i:i + 1] for i in range(kt)], table, b, residual=res),
                     v5_conv(frames, table, b, res, 0, "e"))
    neg = (not nb) and (not ns or (h == 1 and w == 1))   # a 1x1 frame shifted by roll is the same frame
    line += " | neg tap-swap %s shift %s" % ("differs" if not nb else "EQUAL(bad)", "differs" if not ns else "equal")
    ok = shape_ok and neg
    ok_all &= ok
    print(line, "PASS" if ok else "FAIL", flush=True)


def rnd_w(c, n, tr):
    w1 = torch.randn(4 * tr * c, c, 1, 1, 1, dtype=torch.float64) / c ** 0.5
    b1 = torch.randn(4 * tr * c, dtype=torch.float64) * 0.1
    w3 = torch.randn(n, c, 3, 3, 3, dtype=torch.float64) / (27 * c) ** 0.5
    b3 = torch.randn(n, dtype=torch.float64) * 0.1
    return w1, b1, w3, b3


def tables(wc, bc):
    n, c, g = wc.shape[1], wc.shape[2], wc.shape[3]
    t = wc.to(torch.float16).reshape(4, n, c // 32, 32, g, 2, 2).permute(0, 1, 4, 2, 5, 6, 3).contiguous().to(dev)
    return t, bc.to(torch.float32).reshape(4, 4, n).contiguous().to(dev)


print("== B: up kernel vs fold_conv (fp64, same fp16 composites)")
for c, n, h, w, sig, tr in [(128, 128, 5, 7, ((0, 0), (0, 0), (0, 0)), 1), (128, 128, 9, 17, ((0, 1), (1, 0), (1, 1)), 2),
                            (128, 128, 8, 16, ((0, 0), (1, 0), (2, 0)), 1), (128, 128, 1, 1, ((0, 0), (0, 1), (1, 0)), 2),
                            (256, 256, 12, 20, ((0, 1), (1, 0), (1, 1)), 2), (32, 128, 3, 33, ((0, 0), (0, 0), (0, 0)), 1)]:
    w1, b1, w3, b3 = rnd_w(c, n, tr)
    wc, bc = U.fold_weights(w1, b1, w3, b3, tr, sig)
    wc16 = U.round_fp16(wc, "rn")
    g = wc.shape[3]
    xs16 = [torch.randn(c, h, w, dtype=torch.float64).to(torch.float16) for _ in range(g)]
    pads = [U.pad_frame(xx.double()) for xx in xs16]
    ref = U.fold_conv(pads, wc16, bc)                         # fp64 with the fp16 composites
    frames = []
    for pf in pads:
        t = torch.empty((1, c, 1, h + 2, w + 2), dtype=torch.float16, device=dev, memory_format=CL)
        t.copy_(pf[None, :, None].to(torch.float16))
        frames.append(t)
    tab, btab = tables(wc16, bc)
    out = torch.empty((1, n, 1, 2 * h, 2 * w), dtype=torch.float16, device=dev, memory_format=CL)
    tve6.up_conv(frames, tab, btab, out)
    torch.cuda.synchronize()
    y = out[0, :, 0].double().cpu()
    d = (y - ref).abs()
    # bound: one fp16 ulp of the exact value (the single output rounding, ties may go either way after fp32
    # accumulation) + the tensor core's fp32 accumulation error, absolute, relative to the output scale (a near-zero
    # result after cancellation keeps the accumulation error of the large terms; cuDNN/v5 behave the same)
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -14))) - 10)
    tol = 1.01 * ulp + 2e-6 * ref.abs().max()
    rel = (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    within = bool((d <= tol).all())
    flips = int((y != ref.to(torch.float16).double()).sum())
    # negative controls
    tab_sw = tab[[0, 2, 1, 3]].contiguous()
    o2 = torch.empty_like(out)
    tve6.up_conv(frames, tab_sw, btab, o2)
    btab_bad = btab[:, [0, 2, 1, 3]].contiguous()
    o3 = torch.empty_like(out)
    tve6.up_conv(frames, tab, btab_bad, o3)
    torch.cuda.synchronize()
    r2 = ((o2[0, :, 0].double().cpu() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    d3 = (o3[0, :, 0].double().cpu() - ref).abs()
    edge_only = bool((d3[:, 2:-2, 2:-2] <= tol[:, 2:-2, 2:-2]).all()) if h > 2 and w > 2 else True
    cls_ok = d3.max().item() > 1e-3 if (h > 1 and w > 1) else True   # 1x1: every pixel is a corner (class 3)
    neg = r2 > 1e-2 and cls_ok and edge_only
    ok = within and rel < 6e-4 and neg
    ok_all &= ok
    print("C=%d N=%d %2dx%2d G=%d tr=%d | rel %.2e max %.2e within(1ulp+acc) %s, fp16 flips vs fp64 %d/%d | neg swap "
          "%.2e, classes max %.2e edge-only %s | %s" % (c, n, h, w, g, tr, rel, d.max().item(), within, flips, y.numel(),
                                                         r2, d3.max().item(), edge_only, "PASS" if ok else "FAIL"),
          flush=True)


print("== C: tve_upfold glue on CUDA fp16 (kernel) vs unfolded fp64 reference")
import tve_upfold  # noqa: E402

tve_upfold._kernel_mod = lambda: tve6


class MS:
    def __init__(self, name):
        self.name = name


class FakeCache:
    """CausalMemoryCache's ring API (plain, unpacked) for the glue test."""
    def __init__(self):
        self.r = {}

    def __contains__(self, k):
        return k in self.r

    def discard(self, k):
        self.r.pop(k, None)

    def push_frames(self, k, fr, keep):
        self.r.setdefault(k, []).append(fr.clone(memory_format=CL))
        self.r[k] = self.r[k][-keep:]

    def keep_last(self, k, keep):
        if k in self.r:
            self.r[k] = self.r[k][-keep:]

    def for_each_frame(self, k, fn):
        for i, f in enumerate(self.r[k]):
            fn(i, f)


class UpFake:
    pass


for c, n, tr, h, w in [(128, 128, 2, 6, 10), (128, 128, 1, 7, 9)]:
    w1, b1, w3, b3 = rnd_w(c, n, tr)
    up = UpFake()   # an Upsample3D stand-in (weak-referenceable, like the nn.Module)
    up.temporal_up, up.temporal_ratio = tr == 2, tr
    up.upscale_conv = types.SimpleNamespace(weight=w1.to(torch.float16).to(dev), bias=b1.to(torch.float16).to(dev))
    up.conv = UpFake()   # hashable like the nn.Module (ring key)
    up.conv.weight, up.conv.bias = w3.to(torch.float16).to(dev), b3.to(torch.float16).to(dev)
    x16 = torch.randn(c, 4, h, w, dtype=torch.float64).to(torch.float16)
    wq = [t.to(torch.float16).double() for t in (w1, b1, w3, b3)]
    ref = U.ref_upsample(x16.double(), *wq, tr)                 # whole video, DISABLED/INIT semantics
    xs = x16.to(dev)[None].contiguous(memory_format=CL)
    for k0 in tve_upfold.stats:
        tve_upfold.stats[k0] = 0
    mc = FakeCache()
    outs = [tve_upfold.run(up, [xs[:, :, :2].contiguous(memory_format=CL)], MS("INITIALIZING"), mc)]
    for i in (2, 3):
        if tr == 2:
            for box in tve_upfold.frames(up, [xs[:, :, i:i + 1].contiguous(memory_format=CL)], MS("ACTIVE"), mc):
                outs.append(box[0])
        else:
            outs.append(tve_upfold.run(up, [xs[:, :, i:i + 1].contiguous(memory_format=CL)], MS("ACTIVE"), mc))
    torch.cuda.synchronize()
    y = torch.cat([o[0].double().cpu() for o in outs], dim=1)
    rel = ((y - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    ok = y.shape == ref.shape and rel < 2e-3 and tve_upfold.stats["kernel"] > 0 and tve_upfold.stats["torch"] == 0
    ok_all &= ok
    print("glue tr=%d C=%d %dx%d frames out %d | rel vs fp64 unfolded %.2e | stats %s | %s" % (
        tr, c, h, w, y.shape[1], rel, tve_upfold.stats, "PASS" if ok else "FAIL"), flush=True)

print("LOCAL_V6_PASS" if ok_all else "LOCAL_V6_FAIL")
