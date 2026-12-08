"""K1 CPU checks (no GPU): the v5 runtime's host logic with a fake driver, and the kernel's filter addressing as a model.
usage: CUDA_VISIBLE_DEVICES= python -B k1_cpu.py TVE_PY
  A1  table_from: element [n][f][c//32][t9][c%32] == w[n][c][f][dy][dx] for every element (several shapes)
  A2  kernel address model: the K walk of conv_body (advance/gload, both families) reads, per K tile, chunk and row,
      the SAME filter element from the K-2 table as from the channels_last_3d filter (= v4), every tile of every shape
  A3  NEG for A2: a table with two 32-channel slices swapped (the gate's K-2 control) is caught by the model
  D*  dispatch with a fake driver (frames on CPU, launch captured): family per call, pointers, grid, raster
  C*  K-2 cache policy: second-sighting admission, temporaries never admitted, benefit order with eviction, stability
      over cyclic passes, weakref death, _version change
  L*  alignment: 2-byte-offset frame / out / residual / table and an odd bias -> ValueError (no launch)
Prints one line per check and K1_CPU ALL_PASS / SOME_FAIL.
"""
import contextlib
import ctypes
import importlib.util
import sys
import types

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print("%-66s %s  %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def load(budget_mb=None, r1=None):
    import os
    for k, v in (("TVE_K2_CACHE_MB", budget_mb), ("TVE_K2_R1_GAIN", r1)):
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    spec = importlib.util.spec_from_file_location("tve_v5_cpu", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # fake driver: no CUDA; frames on CPU accepted; the launch records (kernel name, grid, block, params)
    m._frame_view_ok = lambda t: (t.shape[0] == 1 and t.stride(1) == 1 and t.stride(4) == t.shape[1]
                                  and t.stride(3) == t.shape[4] * t.shape[1] and t.dtype == torch.float16)
    m.LAUNCH = []
    m._function = lambda name, dev, cubin=None: name

    class Lib:
        @staticmethod
        def cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sh, stream, args, extra):
            p = ctypes.cast(args[0], ctypes.POINTER(m._Params)).contents
            m.LAUNCH.append((fn, (gx, gy, gz), bx, {f: getattr(p, f) for f, _ in m._Params._fields_}))
            return 0
    m._lib = Lib()

    class FakeCuda:
        @staticmethod
        def device(d):
            return contextlib.nullcontext()

        @staticmethod
        def current_stream(d=None):
            return types.SimpleNamespace(cuda_stream=0)

    class TorchProxy:
        cuda = FakeCuda()

        def __getattr__(self, k):
            return getattr(torch, k)
    m.torch = TorchProxy()
    return m


CL = torch.channels_last_3d
g = torch.Generator().manual_seed(5)


def rnd(*s):
    return torch.randn(*s, generator=g).to(torch.float16)


T = load()

# ---- A1 table_from
ok = True
for n, c, kt in ((128, 32, 1), (128, 64, 3), (256, 96, 2), (128, 512, 3)):
    w = rnd(n, c, kt, 3, 3)
    tb = T.table_from(w)
    nn, cc, ff, dy, dx = torch.meshgrid(torch.arange(n), torch.arange(c), torch.arange(kt), torch.arange(3),
                                        torch.arange(3), indexing="ij")
    got = tb[nn, ff, cc // 32, dy * 3 + dx, cc % 32]
    ok &= tuple(tb.shape) == (n, kt, c // 32, 9, 32) and tb.is_contiguous() and torch.equal(got, w)
check("A1 table_from element map (4 shapes)", ok)


# ---- A2 kernel address model (tve_conv_v5.cu conv_body: advance(), gload(), bbase)
def walk(C, KT, k2):
    """[(tile, koff)] in the kernel's order; koff = element offset added to bbase for this tile."""
    BK = 32
    ntiles = KT * 9 * (C // BK)
    f = c0 = t9 = koff = 0
    out = []
    for kt in range(ntiles):
        if not k2:
            koff = (f * 9 + t9) * C + c0
        out.append((kt, koff, f, c0, t9))
        if kt + 1 < ntiles:  # advance()
            if k2:
                koff += BK
            t9 += 1
            if t9 == 9:
                t9 = 0
                c0 += BK
                if c0 == C:
                    c0 = 0
                    f += 1
    return out


def model_ok(C, KT, table_swapped=False, nrows=(0, 1, 77, 127)):
    """Every filter element the kernel loads (row n, tile, chunk 0..3, 8 halves) through the K-2 table equals the one
    loaded through the channels_last filter."""
    n_out = 128
    w = rnd(n_out, C, KT, 3, 3)
    wcl_flat = w.permute(0, 2, 3, 4, 1).reshape(n_out, -1)        # channels_last_3d memory order [N][KT][3][3][C]
    tb = T.table_from(w)
    if table_swapped:
        tb = tb.clone()
        tb[:, 0, 0, [0, 1]] = tb[:, 0, 0, [1, 0]]                     # the gate's K-2 control: two slices swapped
    tb_flat = tb.reshape(n_out, -1)
    ktot = KT * 9 * C
    a, b = walk(C, KT, False), walk(C, KT, True)
    if len(a) != len(b) or wcl_flat.shape[1] != ktot or tb_flat.shape[1] != ktot:
        return False, "walk lengths"
    for (kt, ko4, f, c0, t9), (_, ko5, f5, c05, t95) in zip(a, b):
        if (f, c0, t9) != (f5, c05, t95):
            return False, "tile order differs at %d" % kt
        for chunk in range(4):
            for n in nrows:
                e4 = wcl_flat[n, ko4 + chunk * 8: ko4 + chunk * 8 + 8]
                e5 = tb_flat[n, ko5 + chunk * 8: ko5 + chunk * 8 + 8]
                if not torch.equal(e4, e5):
                    return False, "tile %d chunk %d row %d" % (kt, chunk, n)
    return True, "%d tiles" % len(a)


ok, det = True, []
for C in (32, 64, 128, 256, 512):
    for KT in (1, 2, 3):
        r, d = model_ok(C, KT)
        ok &= r
        det.append("C%d/KT%d:%s" % (C, KT, d if not r else "ok"))
check("A2 K-2 table reads == channels_last reads, every tile (15 shapes)", ok, " ".join(x for x in det if "ok" not in x))
r, d = model_ok(128, 3, table_swapped=True)
check("A3 NEG model with two table slices swapped -> mismatch", not r, d)


# ---- D* dispatch with the fake driver
def frames_cpu(c, kt, h, w, z=1):
    x = torch.zeros(1, c, kt + z - 1, h + 2, w + 2, dtype=torch.float16).contiguous(memory_format=CL)
    return x, [x[:, :, i:i + z] for i in range(kt)]


def call(mod, frames, wt, **kw):
    mod.LAUNCH.clear()
    mod.conv3x3(frames, wt, **kw)
    return mod.LAUNCH[-1]


x, fr = frames_cpu(64, 3, 10, 14)
wt = rnd(128, 64, 3, 3, 3)
wcl = wt.contiguous(memory_format=CL)
b = rnd(128)
L = call(T, fr, wt, bias=b, filter_cl=wcl)
check("D1 budget 0: tve5c_conv3x3_e, filter = the channels_last tensor itself",
      L[0] == "tve5c_conv3x3_e" and L[3]["w"] == wcl.data_ptr() and T.k2_cache_info()["build"] == 0,
      "%s w==wcl %s builds %d" % (L[0], L[3]["w"] == wcl.data_ptr(), T.k2_cache_info()["build"]))
L2 = call(T, fr, wt, bias=b, filter_cl=wcl)
check("D2 budget 0, repeated call: still tve5c, no table, no seen entries",
      L2[0] == "tve5c_conv3x3_e" and T.k2_cache_info()["seen"] == 0 and T.k2_cache_info()["entries"] == 0)
tb = T.table_from(wcl)
L = call(T, fr, wt, bias=b, filter_cl=wcl, filter_k2=tb, variant="w")
check("D3 filter_k2 given: tve5_conv3x3_w reads the table", L[0] == "tve5_conv3x3_w" and L[3]["w"] == tb.data_ptr())
L = call(T, fr, wt, bias=b, filter_cl=wcl, k2=True)
check("D4 k2=True: tve5_ with a per-call table", L[0] == "tve5_conv3x3_e" and L[3]["w"] not in (wcl.data_ptr(),))
L = call(T, fr, wt, bias=b, k2=False)
check("D5 weight not channels_last, no filter_cl: tve5c on a CL copy", L[0] == "tve5c_conv3x3_e"
      and L[3]["w"] != wt.data_ptr())
P = L[3]
check("D6 params: H W Wp C N KT M raster zstrides", (P["H"], P["W"], P["Wp"], P["C"], P["N"], P["KT"], P["M"],
                                                     P["raster"], P["in_zstride"], P["out_zstride"])
      == (10, 14, 16, 64, 128, 3, 140, 0, fr[0].stride(2), 140 * 128), str(P))
check("D7 grid raster 0 = (N/128, ceil(M/128), Z), block 128", L[1] == (1, 2, 1) and L[2] == 128, str(L[1:3]))
wbig = rnd(512, 512, 3, 3, 3)
xb, frb = frames_cpu(512, 3, 6, 40, z=2)
L = call(T, frb, wbig)
check("D8 512->512 kt3 (14 MB filter): raster 1, grid (ceil(M/128), 4, Z=2)", L[3]["raster"] == 1
      and L[1] == (2, 4, 2), str(L[1]))
try:
    T.conv3x3(fr, wt, out=torch.empty(1, 128, 1, 10, 14, dtype=torch.float32).contiguous(memory_format=CL))
    check("D9 fp32 out -> ValueError", False, "no error")
except ValueError as e:
    check("D9 fp32 out -> ValueError", "fp16" in str(e), str(e))

# ---- C* cache policy (fresh module with a budget)
x, fr = frames_cpu(32, 1, 30, 30)          # m*z = 900, raster 0
xs, frs = frames_cpu(32, 1, 10, 10)        # m*z = 100
one = 128 * 32 * 9 * 2                     # one table (N=128, C=32, KT=1) = 73728 B
T2 = load(budget_mb=one / 1048576.0)
wa, wb = rnd(128, 32, 1, 3, 3), rnd(128, 32, 1, 3, 3)
fam = lambda frames, w: call(T2, frames, w)[0]  # noqa: E731
s1, s2, s3 = fam(fr, wa), fam(fr, wa), fam(fr, wa)
inf = T2.k2_cache_info()
check("C1 second sighting admits: tve5c, tve5_, tve5_ (hit)", (s1, s2, s3) == ("tve5c_conv3x3_e", "tve5_conv3x3_e",
                                                                           "tve5_conv3x3_e")
      and inf["admit"] == 1 and inf["hit"] == 1 and inf["bytes"] == one, "%s %s" % ((s1, s2, s3), inf))
outs = [fam(fr, wa.sum(dim=2, keepdim=True).contiguous(memory_format=CL)) for _ in range(6)]
inf2 = T2.k2_cache_info()
check("C2 fresh temporary every call (head's summed filter): never admitted, no build",
      set(outs) == {"tve5c_conv3x3_e"} and inf2["admit"] == 1 and inf2["build"] == inf["build"]
      and inf2["seen"] <= 1, "%s" % inf2)
T3 = load(budget_mb=one / 1048576.0)
fam3 = lambda frames, w: call(T3, frames, w)[0]  # noqa: E731
wlow, whigh, wmid = rnd(128, 32, 1, 3, 3), rnd(128, 32, 1, 3, 3), rnd(128, 32, 1, 3, 3)
seq = []
for _ in range(5):  # cyclic walk: low (100 px), high (900 px), mid (150 px)
    seq.append((fam3(frs, wlow), fam3(fr, whigh), fam3(frames_cpu(32, 1, 10, 15)[1], wmid)))
inf3 = T3.k2_cache_info()
cached = [k for k in T3._k2]
check("C3 benefit order: 900 px evicts 100 px; 150 px (not > 2 x 900) rejected; settles",
      cached == [id(whigh)] and inf3["evict"] == 1 and seq[-1] == ("tve5c_conv3x3_e", "tve5_conv3x3_e",
                                                                   "tve5c_conv3x3_e")
      and seq[-2] == seq[-1], "cached high=%s %s last %s" % (cached == [id(whigh)], inf3, seq[-1]))
T4 = load(budget_mb=one / 1048576.0)
fam4 = lambda frames, w: call(T4, frames, w)[0]  # noqa: E731
wa4, wb4 = rnd(128, 32, 1, 3, 3), rnd(128, 32, 1, 3, 3)
for _ in range(3):
    fam4(fr, wa4)
    fam4(frames_cpu(32, 1, 20, 30)[1], wb4)   # 600 px: not > 2 x 900 -> cannot evict
inf4 = T4.k2_cache_info()
check("C4 hysteresis: 600-px candidate cannot evict a 900-px entry (no thrash)", list(T4._k2) == [id(wa4)]
      and inf4["evict"] == 0 and inf4["reject"] >= 1, str(inf4))
del wa4
import gc  # noqa: E402
gc.collect()
inf5 = T4.k2_cache_info()
check("C5 source tensor dies -> entry gone, bytes 0", inf5["entries"] == 0 and inf5["bytes"] == 0, str(inf5))
T6 = load(budget_mb=1.0)
w6 = rnd(128, 32, 1, 3, 3)
call(T6, fr, w6)
L = call(T6, fr, w6)
t_before = T6._k2[id(w6)][2].clone()
w6.mul_(2)                                   # in-place: _version changes
fams = [call(T6, fr, w6)[0], call(T6, fr, w6)[0]]
t_after = T6._k2[id(w6)][2]
check("C6 in-place change: stale table dropped, rebuilt from the new values",
      fams == ["tve5c_conv3x3_e", "tve5_conv3x3_e"] and torch.equal(t_after, T6.table_from(w6))
      and not torch.equal(t_after, t_before), str(fams))
T7 = load(budget_mb=1.0, r1=0.0)
check("C7 k2_score: raster 1 x TVE_K2_R1_GAIN (0 here), raster 0 = pixels", T7.k2_score(10, 3, 1) == 0.0
      and T7.k2_score(10, 3, 0) == 30.0 and T.k2_score(10, 3, 1) == 3.0)

# ---- L* alignment (no launch on any of them)
x, fr = frames_cpu(64, 1, 10, 14)
wt = rnd(128, 64, 1, 3, 3).contiguous(memory_format=CL)


def offset_view(t, like_cl=True):
    """the same shape/strides as ``t``, data_ptr shifted by one fp16 element (2 bytes)"""
    st = torch.empty(t.numel() + 64, dtype=t.dtype)
    v = st.as_strided(t.shape, t.stride(), storage_offset=1)
    v.copy_(t)
    return v


def expect_align(name, **kw):
    T.LAUNCH.clear()
    try:
        T.conv3x3(**kw)
        check(name, False, "no error")
    except ValueError as e:
        check(name, "aligned" in str(e) and not T.LAUNCH, str(e))


fo = offset_view(fr[0])
check("L0 offset view is 2 bytes off and passes the frame-view check", fo.data_ptr() % 16 == 2 and T._frame_view_ok(fo))
expect_align("L1 frame 2 B off -> ValueError", frames=[fo], weight=wt, filter_cl=wt)
outo = offset_view(torch.empty(1, 128, 1, 10, 14, dtype=torch.float16).contiguous(memory_format=CL))
expect_align("L2 out 2 B off -> ValueError", frames=fr, weight=wt, filter_cl=wt, out=outo)
reso = offset_view(torch.zeros(1, 128, 1, 10, 14, dtype=torch.float16).contiguous(memory_format=CL))
expect_align("L3 residual 2 B off -> ValueError", frames=fr, weight=wt, filter_cl=wt, residual=reso)
tbo = offset_view(T.table_from(wt))
expect_align("L4 K-2 table 2 B off -> ValueError", frames=fr, weight=wt, filter_k2=tbo)
bo = torch.empty(129, dtype=torch.float16)[1:]
expect_align("L5 fp16 bias 2 B off (half2 reads) -> ValueError", frames=fr, weight=wt, filter_cl=wt, bias=bo)
T.LAUNCH.clear()
T.conv3x3(fr, wt, filter_cl=wt, bias=torch.empty(130, dtype=torch.float16)[2:])
check("L6 control: bias 4 B off is fine for half2 -> launched", len(T.LAUNCH) == 1)

fails = [n for n, ok in RESULTS if not ok]
print("K1_CPU %s (%d checks, %d failed)" % ("ALL_PASS" if not fails else "SOME_FAIL", len(RESULTS), len(fails)))
