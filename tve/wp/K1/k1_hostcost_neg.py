"""v5f (prototype of cheaper v5 host checks, k1_hostcost.py) against v5 on the CPU, no CUDA:
  E: for aligned inputs v5f launches the same kernel name with the same grid, block and parameter-block bytes as v5
     (kt 1/2/3, bias / residual on and off, raster 0/1, z 1 and 3, variants);
  N: every misaligned pointer v5 rejects, v5f rejects too, with the same ValueError message (frames 0..2, filter, out,
     residual by 2 bytes; bias by 2 bytes), and a control: the aligned call after them still launches.
usage: python k1_hostcost_neg.py V4_TVE_PY V5_TVE_PY"""
import ctypes
import sys

sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "50"]
import k1_hostcost as H  # noqa: E402

torch, V5, CL = H.torch, H.V5, H.CL
REC = []


class RecLaunch:
    @staticmethod
    def cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sh, stream, args, extra):
        p = ctypes.cast(args[0], ctypes.POINTER(V5._Params)).contents
        REC.append((fn, gx, gy, gz, bx, by, bz, sh, stream, ctypes.string_at(ctypes.addressof(p), ctypes.sizeof(p))))
        return 0


V5._lib = RecLaunch()
for key in list(V5._fn):  # the "function" is its name, so a wrong kernel choice shows in the record
    V5._fn[key] = (key[2], None, None)
V5._fn_raw.clear()
fails = []


def check(name, ok, detail=""):
    print("%-4s %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)
    if not ok:
        fails.append(name)


def mis(t, off_elems=1):
    """the same tensor values' layout, but starting off_elems fp16 elements (2 bytes each) into a bigger buffer"""
    base = torch.zeros(t.numel() + 64, dtype=t.dtype)
    v = torch.as_strided(base, t.shape, t.stride(), storage_offset=off_elems)
    v.copy_(t)
    return v


def make(cin, cout, kt, z, h, w, use_b, use_r):
    g = torch.Generator().manual_seed(cin + cout + kt + z + h)
    buf = torch.randn(1, cin, z + kt - 1, h + 2, w + 2, generator=g).to(torch.float16).contiguous(memory_format=CL)
    frames = [buf[:, :, i:i + z] for i in range(kt)]
    wcl = (torch.randn(cout, cin, kt, 3, 3, generator=g) * 0.05).to(torch.float16).contiguous(memory_format=CL)
    b = (torch.randn(cout, generator=g) * 0.1).to(torch.float16) if use_b else None
    r = (torch.randn(1, cout, z, h, w, generator=g).to(torch.float16).contiguous(memory_format=CL) if use_r else None)
    out = torch.empty((1, cout, z, h, w), dtype=torch.float16).contiguous(memory_format=CL)
    return frames, wcl, b, r, out


# E: same launch record
n_cases = 0
for kt in (1, 2, 3):
    for z in (1, 3):
        for use_b in (False, True):
            for use_r in (False, True):
                for raster in (None, 0, 1):
                    for variant in (None, "", "w"):
                        frames, wcl, b, r, out = make(64, 128, kt, z, 9, 13, use_b, use_r)
                        REC.clear()
                        V5.conv3x3(frames, wcl, b, residual=r, out=out, filter_cl=wcl, raster=raster, variant=variant)
                        V5.conv3x3_fast(frames, wcl, b, residual=r, out=out, filter_cl=wcl, raster=raster,
                                        variant=variant)
                        n_cases += 1
                        if len(REC) != 2 or REC[0] != REC[1]:
                            check("E kt%d z%d b%d r%d raster %s variant %s" % (kt, z, use_b, use_r, raster, variant),
                                  False, "records differ: %s" % ([x[:9] for x in REC],))
check("E v5f launch == v5 launch (name, grid, block, stream, parameter bytes)", not fails, "%d cases" % n_cases)
# self-control of E: a v5f with one parameter changed (output frame stride + 8) must give a different record
_src = H.FAST_SRC.replace("p.out_zstride = m * n", "p.out_zstride = m * n + 8")
assert _src != H.FAST_SRC
_ns = {}
exec(compile(_src.replace("def conv3x3_fast(", "def conv3x3_off("), "<off>", "exec"), V5.__dict__, _ns)
frames, wcl, b, r, out = make(64, 128, 3, 3, 9, 13, True, True)
REC.clear()
V5.conv3x3(frames, wcl, b, residual=r, out=out, filter_cl=wcl)
_ns["conv3x3_off"](frames, wcl, b, residual=r, out=out, filter_cl=wcl)
check("E self-control: v5f with out_zstride+8 -> record differs", len(REC) == 2 and REC[0] != REC[1])

# N: misaligned pointers
frames, wcl, b, r, out = make(64, 128, 3, 1, 9, 13, True, True)
kw = dict(residual=r, out=out, filter_cl=wcl)
cases = {
    "frame0": lambda: ([mis(frames[0])] + frames[1:], wcl, b, kw),
    "frame1": lambda: (frames[:1] + [mis(frames[1])] + frames[2:], wcl, b, kw),
    "frame2": lambda: (frames[:2] + [mis(frames[2])], wcl, b, kw),
    "filter": lambda: (frames, mis(wcl), b, dict(kw, filter_cl=None)),
    "out": lambda: (frames, wcl, b, dict(kw, out=mis(out))),
    "residual": lambda: (frames, wcl, b, dict(kw, residual=mis(r))),
    "bias": lambda: (frames, wcl, mis(b), kw),
}
for name, mk in cases.items():
    fr, w_, b_, kw_ = mk()
    if name == "filter":  # weight (not channels_last) path: pass a misaligned channels_last filter as the weight
        kw_ = dict(kw_, filter_cl=w_)
    msgs = []
    for f in (V5.conv3x3, V5.conv3x3_fast):
        REC.clear()
        try:
            f(fr, w_, b_, **kw_)
            msgs.append("no error, %d launches" % len(REC))
        except ValueError as e:
            msgs.append("ValueError: %s" % e if not REC else "ValueError AFTER a launch")
    check("N %-8s misaligned -> v5 and v5f raise the same ValueError, no launch" % name,
          msgs[0] == msgs[1] and msgs[0].startswith("ValueError: TVE"), msgs[1])
REC.clear()
V5.conv3x3_fast(frames, wcl, b, **kw)
check("N control: aligned call after them launches once", len(REC) == 1)
# negative control of this checker: a deliberately broken v5f (alignment test removed) must be caught by N
src = H.FAST_SRC.replace("if (a0 | a1 | a2 | aw | ar | ao) & 15 or ab & 3:", "if False:")
assert src != H.FAST_SRC
ns = {}
exec(compile(src.replace("def conv3x3_fast(", "def conv3x3_broken("), "<broken>", "exec"), V5.__dict__, ns)
REC.clear()
try:
    ns["conv3x3_broken"]([mis(frames[0])] + frames[1:], wcl, b, **kw)
    caught = False
except ValueError:
    caught = True
check("N self-control: v5f without the OR test does NOT raise (so N above can fail)", not caught and len(REC) == 1)
print("HOSTCOST_NEG %s (%d failed)" % ("ALL_PASS" if not fails else "SOME_FAIL", len(fails)), flush=True)
sys.exit(0 if not fails else 1)
