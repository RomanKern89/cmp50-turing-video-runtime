"""V1 CPU checks (no GPU): the V1 vae.py against the current one with the REAL module code and a fake TVE runtime.
usage: CUDA_VISIBLE_DEVICES= python -B v1_cpu.py COMFY_ROOT VAE_A VAE_B TVE_RT
  COMFY_ROOT  tree comfy is imported from (read only: run with -B so no .pyc is written there)
  VAE_A       the current vae.py (prod copy), VAE_B = tve_patch.py V1 output, TVE_RT = prod tve_rt.py (for supported())
The fake runtime does what the kernel does to the values (conv over the KT frame pointers + bias + residual) on the CPU
in fp32 and checks the frame views like tve_rt.conv3x3 (NDHWC strides, one shared frame stride), so the V1 changes
run exactly as in the VAE: _ck_buffered -> _ck_taps -> _tve_taps -> push_frames.
Checks (each prints PASS/FAIL): push_frames unit cases U1-U4, sequences A vs A (determinism), A vs B (TVE path,
declined shape = conv_out path, TVE off), op counts (the copies are gone), negative controls N1-N3 (must differ).
"""
import collections
import importlib.util
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT, PA, PB, PRT = sys.argv[1:5]
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, ROOT)
os.environ["CMP50_TVE"] = "1"
os.environ.setdefault("SEEDVR2_RESIDENT", "1")
os.environ.setdefault("SEEDVR2_CACHE_QUANT_BYTES", "4611686018427387904")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402

assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES= (CPU only)"
torch.set_num_threads(4)
try:
    import comfy.options  # noqa: E402
    comfy.options.enable_args_parsing()
except Exception as e:  # older trees parse argv anyway
    print("note: comfy.options:", e)
CL = torch.channels_last_3d
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print("%-58s %s  %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def load(path, tag):
    spec = importlib.util.spec_from_file_location("comfy.ldm.seedvr.vae", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.V1TAG = tag
    return m


spec = importlib.util.spec_from_file_location("tve_rt_real", PRT)
RT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RT)


class FakeRT:
    """tve_rt.conv3x3 on the CPU: same argument checks (minus CUDA/fp16), same values up to fp32 summation order."""
    supported = staticmethod(RT.supported)
    calls = []

    @staticmethod
    def conv3x3(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None):
        kt = len(frames)
        n, c = weight.shape[0], weight.shape[1]
        if weight.shape[2] != kt or tuple(weight.shape[3:]) != (3, 3):
            raise ValueError("TVE: weight %s does not match %d frames" % (tuple(weight.shape), kt))
        f0 = frames[0]
        _, c_in, z, hp, wp = f0.shape
        if c_in != c or not RT.supported(c, n, kt):
            raise ValueError("TVE: unsupported conv C=%d N=%d KT=%d" % (c, n, kt))
        for f in frames:
            st = f.stride()
            if f.shape != f0.shape or not (st[1] == 1 and st[4] == c and st[3] == wp * c):
                raise ValueError("TVE: frame view %s strides %s not NDHWC" % (tuple(f.shape), st))
            if f.stride(2) != f0.stride(2):
                raise ValueError("TVE: frames must share the output-frame stride")
        wcl = filter_cl if filter_cl is not None else weight.contiguous(memory_format=CL)
        if tuple(wcl.shape) != tuple(weight.shape) or not wcl.is_contiguous(memory_format=CL):
            raise ValueError("TVE: filter must be channels_last_3d")
        outs = [F.conv3d(torch.cat([f[:, :, zi:zi + 1] for f in frames], dim=2), wcl, bias) for zi in range(z)]
        o = torch.cat(outs, dim=2)
        if residual is not None:
            if residual.shape != o.shape or not residual.is_contiguous(memory_format=CL):
                raise ValueError("TVE: residual must match out")
            o = o + residual
        FakeRT.calls.append([f.data_ptr() for f in frames])
        return o.contiguous(memory_format=CL)


class OpCount(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.n[getattr(func, "__name__", str(func))] += 1
        return func(*args, **(kwargs or {}))


A = load(PA, "A")
B = load(PB, "B")
check("modules: A has no V1, B has V1", "CMP50 TVE V1" not in open(PA, encoding="utf-8").read()
      and "CMP50 TVE V1" in open(PB, encoding="utf-8").read()
      and "own" in B.CausalMemoryCache.push_frames.__code__.co_varnames
      and "own" not in A.CausalMemoryCache.push_frames.__code__.co_varnames)

# ---------------------------------------------------------------- U: push_frames unit cases (CPU tensors, never packed)
g = torch.Generator().manual_seed(7)
C, H, W = 32, 6, 10


def frame(t=1):
    x = torch.zeros(1, C, t, H + 2, W + 2).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = torch.randn(1, C, t, H, W, generator=g)
    return x


def ring(cache, key):
    return [cache._get_entry(s) for s in cache._rings[key]]


key = "conv"
ca, cb = A.CausalMemoryCache(), B.CausalMemoryCache()
old = [frame(), frame()]
for c_, m in ((ca, A), (cb, B)):
    c_.push_frames(key, torch.cat(old, dim=2).contiguous(memory_format=CL), 2)
buf = frame()
ca.push_frames(key, buf, 2)
cb.push_frames(key, [buf], 2, own=True)
ra, rb = ring(ca, key), ring(cb, key)
check("U1 own, one frame: B keeps buf itself, A a copy",
      rb[-1] is buf and ra[-1].data_ptr() != buf.data_ptr() and len(ra) == len(rb) == 2
      and all(torch.equal(x, y) and x.stride() == y.stride() for x, y in zip(ra, rb))
      and list(ca._rings[key]) == list(cb._rings[key]),
      "strides %s / %s" % (ra[-1].stride(), rb[-1].stride()))

ca, cb = A.CausalMemoryCache(), B.CausalMemoryCache()
buf = frame()
ca.push_frames(key, buf.expand(-1, -1, 2, -1, -1), 3)
cb.push_frames(key, [buf, buf], 3, own=True)
ra, rb = ring(ca, key), ring(cb, key)
check("U2 own, causal head: 2 entries = buf, strides as A's copies",
      len(ra) == len(rb) == 2 and rb[0] is buf and rb[1] is buf and ra[0].stride(2) != 0
      and all(torch.equal(x, y) and x.stride() == y.stride() for x, y in zip(ra, rb))
      and list(ca._rings[key]) == list(cb._rings[key]),
      "A stride(2) %d, B stride(2) %d" % (ra[0].stride(2), rb[0].stride(2)))

big = frame(4)
cb = B.CausalMemoryCache()
cb.push_frames(key, big[:, :, -2:], 2)
snap = [e.clone() for e in ring(cb, key)]
big.fill_(5.0)
check("U3 default (own=False) still copies a view of a shared buffer",
      all(torch.equal(e, s) for e, s in zip(ring(cb, key), snap))
      and all(e.data_ptr() != big.data_ptr() for e in ring(cb, key)))

big = frame(4)
cb = B.CausalMemoryCache()
view = big[:, :, -1:]
cb.push_frames(key, [view], 2, own=True)
snap = ring(cb, key)[-1].clone()
big.fill_(5.0)
check("U4 NEG: own=True on a buffer written later -> entry changes",
      not torch.equal(ring(cb, key)[-1], snap), "(must change: the precondition of own=True)")

# ---------------------------------------------------------------- sequences through _ck_buffered (real module code)
STEPS = [(1, False), (1, True), (1, False), (1, True), (4, False), (1, True), (1, False), (1, False)]
CIN = 32
gen = torch.Generator().manual_seed(1234)
SRC = [torch.randn(1, CIN, t, H, W, generator=gen) for t, _ in STEPS]


def res_for(cout, i):
    t, r = STEPS[i]
    if not r:
        return None
    gg = torch.Generator().manual_seed(100 + i)
    return torch.randn(1, cout, t, H, W, generator=gg).contiguous(memory_format=CL)


def make_conv(mod, cout):
    conv = mod.InflatedCausalConv3d(CIN, cout, kernel_size=3, padding=1)
    gg = torch.Generator().manual_seed(42 + cout)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=gg) * (CIN * 27) ** -0.5)
        conv.bias.copy_(torch.randn(cout, generator=gg) * 0.1)
    return conv


def run_seq(mod, cout, tve_on):
    mod._tve, mod._TVE_ON = FakeRT, tve_on
    conv = make_conv(mod, cout)
    cache = mod.CausalMemoryCache(offload=False)
    n0 = dict(mod._tve_n)
    FakeRT.calls = []
    outs, ops, newbufs = [], [], []
    for i, (t, _) in enumerate(STEPS):
        x = SRC[i]
        state = mod.MemoryState.INITIALIZING if i == 0 else mod.MemoryState.ACTIVE
        seen = []

        def write_body(dst, x=x, seen=seen):
            seen.append(dst)
            dst.zero_()
            dst[:, :, :, 1:-1, 1:-1].copy_(x)
        with torch.no_grad(), OpCount() as oc:
            out = conv._ck_buffered(x.new_empty(0), x.shape, state, cache, write_body, residual=res_for(cout, i))
        outs.append(out.clone())
        ops.append(oc.n)
        newbufs.append(seen[0].data_ptr() if t == 1 else None)
    delta = {k: mod._tve_n[k] - n0[k] for k in n0}
    entries = ring(cache, conv)
    return dict(outs=outs, ops=ops, delta=delta, ring=entries, ring_ptrs=[e.data_ptr() for e in entries],
                newbufs=newbufs, calls=list(FakeRT.calls))


def same_outs(r1, r2):
    bad = [i for i, (a, b) in enumerate(zip(r1["outs"], r2["outs"])) if not torch.equal(a, b)]
    return not bad and len(r1["outs"]) == len(r2["outs"]), bad


for cout, tve_on, label in ((128, True, "TVE path 32->128"), (3, True, "TVE declines 32->3 (conv_out path)"),
                            (128, False, "TVE off 32->128")):
    ra1, ra2, rb = run_seq(A, cout, tve_on), run_seq(A, cout, tve_on), run_seq(B, cout, tve_on)
    ok, bad = same_outs(ra1, ra2)
    check("S0 %s: A vs A (determinism)" % label, ok, "bad steps %s" % bad)
    ok, bad = same_outs(ra1, rb)
    check("S1 %s: A vs B outputs bit-equal (%d steps)" % (label, len(STEPS)), ok, "bad steps %s" % bad)
    check("S2 %s: counters A == B, err 0" % label, ra1["delta"] == rb["delta"] and rb["delta"]["err"] == 0,
          "A %s B %s" % (ra1["delta"], rb["delta"]))
    check("S3 %s: final ring values A == B" % label,
          len(ra1["ring"]) == len(rb["ring"]) and all(torch.equal(x, y) and x.stride() == y.stride()
                                                      for x, y in zip(ra1["ring"], rb["ring"])))
    if tve_on and cout == 128:
        # the last two steps are t=1: B's ring holds exactly the bufs written by those steps, A's holds copies
        # (compared step by step: a copy is made while its buf is alive, so it never shares the buf's address)
        last_b, last_a = rb["newbufs"][-2:], ra1["newbufs"][-2:]
        check("S4 %s: B ring = the steps' own bufs (no copy), A ring = copies" % label,
              rb["ring_ptrs"] == last_b and all(p != q for p, q in zip(ra1["ring_ptrs"], last_a)),
              "B ring %s bufs %s" % (rb["ring_ptrs"], last_b))
        # step 1's kernel: the head (step 0's buf) as t-2 AND t-1 - in B the same tensor twice, in A two copies
        cb1, ca1 = rb["calls"][1], ra1["calls"][1]
        check("S5 %s: B step 1 kernel reads the head buf twice + its own buf" % label,
              cb1[0] == cb1[1] == rb["newbufs"][0] and cb1[2] == rb["newbufs"][1] and ca1[0] != ca1[1],
              "B %s A %s" % (cb1, ca1))
    # op counts: the copies V1 removes. TVE steps: clone -1 (head -2), contiguous -1, sum -1 at the head
    dif = []
    for i, (oa, ob) in enumerate(zip(ra1["ops"], rb["ops"])):
        dif.append(tuple(ob[k] - oa[k] for k in ("clone", "contiguous", "sum")))
    if tve_on and cout == 128:
        want = [(-2, -1, -1)] + [(-1, -1, 0) if t == 1 else (0, 0, 0) for t, _ in STEPS[1:]]
    else:
        want = [(-2, 0, 0)] + [(-1, 0, 0) if t == 1 else (0, 0, 0) for t, _ in STEPS[1:]]
    check("S6 %s: op count B-A (clone, contiguous, sum) as designed" % label, dif == want, "got %s" % dif)

# ---------------------------------------------------------------- negative controls (must FAIL the equality)
src_b = open(PB, encoding="utf-8").read()
d = os.path.dirname(os.path.abspath(PB))


def variant(name, old, new):
    assert src_b.count(old) == 1, (name, src_b.count(old))
    p = os.path.join(d, "vae_v1_neg_%s.py" % name)
    open(p, "w", encoding="utf-8").write(src_b.replace(old, new))
    return load(p, name)


NX = variant("expand", "memory_cache.push_frames(conv, [buf, buf], 3, own=True)",
             "memory_cache.push_frames(conv, [buf.expand(-1, -1, 2, -1, -1)[:, :, j:j + 1] for j in range(2)], 3, "
             "own=True)")
NA = variant("alias", "            memory_cache.push_frames(conv, [buf], 2, own=True)\n",
             "            memory_cache.push_frames(conv, [buf], 2, own=True)\n"
             "            buf[:, :, :, 1:2, 1:-1].zero_()   # NEGATIVE CONTROL: the owner writes the kept buffer\n")
ra = run_seq(A, 128, True)
rx = run_seq(NX, 128, True)
ok, bad = same_outs(ra, rx)
check("N1 NEG head as expand view (no copy): kernel check trips",
      rx["delta"]["err"] > 0 and rx["delta"] != ra["delta"], "err %d, outputs differ at %s" % (rx["delta"]["err"], bad))
rn = run_seq(NA, 128, True)
ok, bad = same_outs(ra, rn)
check("N2 NEG kept buffer written after the push: outputs differ", not ok, "differ at steps %s" % bad)
o = ra["outs"][3].clone()
o[0, 5, 0, 2, 3] = torch.nextafter(o[0, 5, 0, 2, 3], torch.tensor(float("inf")))
check("N3 NEG comparator: one ulp in one element -> not equal", not torch.equal(o, ra["outs"][3]))

fails = [n for n, ok in RESULTS if not ok]
print("V1_CPU %s (%d checks, %d failed)" % ("ALL_PASS" if not fails else "SOME_FAIL", len(RESULTS), len(fails)))
