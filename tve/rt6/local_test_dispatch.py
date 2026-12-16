"""RT6: light RTX 3070 (sm_86 builds of the same sources) check of the deploy dispatcher tve_rt_rt6.py against the v5
runtime (default path = tve5c_*, as prod would run it): torch.equal on the call forms vae.py uses (z > 1 multi-frame
windows, KT 1/2/3, residual, filter_cl, a fresh summed head filter, variants), routing (v6 above the pixel threshold, v5
below / for "w"), refusals, and a negative control (a corrupted table must break equality).
usage (dronecv env): python local_test_dispatch.py PKG_PARENT_DIR   (PKG_PARENT_DIR/seedvr/{tve_rt,tve5_rt,tve6_rt}.py)
"""
import importlib
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.abspath(sys.argv[1]))
os.environ.pop("TVE6_CUBIN", None)
os.environ.pop("TVE_K2_CACHE_MB", None)
if len(sys.argv) > 2 and sys.argv[2] == "k2":   # exercise the dispatcher's K-2 cache path (TVE_K2_CACHE_MB > 0)
    os.environ["TVE_K2_CACHE_MB"] = "256"
import torch  # noqa: E402

D = importlib.import_module("seedvr.tve_rt")
V5 = importlib.import_module("seedvr.tve5_rt")
V6 = importlib.import_module("seedvr.tve6_rt")
dev = torch.device("cuda")
CL = torch.channels_last_3d
torch.manual_seed(11)
ok_all = True


def buf(c, f, h, w):
    b = torch.zeros(1, c, f, h + 2, w + 2, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    b[:, :, :, 1:-1, 1:-1] = torch.randn(1, c, f, h, w, device=dev).to(torch.float16)
    return b


def wcl(n, c, kt):
    w = (torch.randn(n, c, kt, 3, 3, device=dev) / (c * kt * 9) ** 0.5).to(torch.float16)
    return w.contiguous(memory_format=CL)


cases = [  # c, n, kt, frames in buffer, h, w, residual, variant, expect route
    (128, 128, 3, 5, 96, 120, True, None, "v6"),     # z = 3 output frames from one buffer
    (512, 512, 3, 4, 40, 256, False, None, "v6"),    # z = 2, raster 1 (14 MB filter)
    (256, 256, 1, 3, 100, 128, True, "", "v6"),      # z = 3, kt 1, v3 variant
    (128, 256, 2, 2, 80, 130, False, "e", "v6"),     # kt 2, ragged width
    (256, 256, 3, 3, 45, 77, True, None, "v5"),      # below the threshold
    (128, 128, 1, 1, 120, 120, True, "w", "v5"),     # variant w: v5 only
]
for c, n, kt, nf, h, w, use_res, var, route in cases:
    b = buf(c, nf, h, w)
    zt = nf - kt + 1
    frames = [b[:, :, i:i + zt] for i in range(kt)]
    wt = wcl(n, c, kt)
    bias = (torch.randn(n, device=dev) * 0.1).to(torch.float16)
    res = (torch.randn(1, n, zt, h, w, device=dev) * 0.5).to(torch.float16).contiguous(memory_format=CL) if use_res else None
    before = dict(D.stats)
    y = D.conv3x3(frames, wt, bias, residual=res, filter_cl=wt, variant=var)
    y5 = V5.conv3x3(frames, wt, bias, residual=res, filter_cl=wt, variant=var)
    torch.cuda.synchronize()
    took = [k for k in D.stats if D.stats[k] != before[k]]
    eq = torch.equal(y, y5)
    ok = eq and took == [route]
    ok_all &= ok
    print("c=%d n=%d kt=%d z=%d %dx%d res=%d var=%r | route %s (want %s) | equal to v5 %s | %s" % (
        c, n, kt, zt, h, w, use_res, var, took, route, eq, "PASS" if ok else "FAIL"), flush=True)

# causal head: a fresh summed filter per call (vae.py _tve_taps without memory), kt 1, z 1
c, n = 256, 256
w3 = wcl(n, c, 3)
for i in range(3):
    b = buf(c, 1, 128, 96)
    hf = w3.sum(dim=2, keepdim=True).contiguous(memory_format=CL)
    y = D.conv3x3([b], hf, None, filter_cl=hf)
    y5 = V5.conv3x3([b], hf, None, filter_cl=hf)
    torch.cuda.synchronize()
    ok = torch.equal(y, y5)
    ok_all &= ok
    print("head temp filter #%d | equal %s | %s" % (i, ok, "PASS" if ok else "FAIL"), flush=True)

# refusal: C = 48 -> both raise ValueError (vae.py falls back to cuDNN)
try:
    b = buf(48, 1, 120, 120)
    D.conv3x3([b], wcl(128, 48, 1), None)
    print("C=48 not refused | FAIL")
    ok_all = False
except ValueError as e:
    print("C=48 refused: %s | PASS" % e)

# negative control: corrupted K-walk table must break equality
real = V6.table_from
V6.table_from = lambda src: torch.roll(real(src), shifts=1, dims=3).contiguous()
b = buf(128, 1, 120, 120)
wt = wcl(128, 128, 1)
neg_eq = torch.equal(D.conv3x3([b], wt, None, filter_cl=wt), V5.conv3x3([b], wt, None, filter_cl=wt))
V6.table_from = real
print("NEG corrupted table -> equal %s | %s" % (neg_eq, "PASS (differs)" if not neg_eq else "FAIL"))
ok_all &= not neg_eq
# kill switch
D.ON = False
b4 = dict(D.stats)
D.conv3x3([b], wt, None, filter_cl=wt)
ks = D.stats["v5"] == b4["v5"] + 1 and D.stats["v6"] == b4["v6"]
D.ON = True
print("kill switch CMP50_TVE6=0 -> v5 %s" % ("PASS" if ks else "FAIL"))
ok_all &= ks
print("stats", D.stats, "k2", V5.k2_cache_info())
print("DISPATCH_LOCAL_PASS" if ok_all else "DISPATCH_LOCAL_FAIL")
