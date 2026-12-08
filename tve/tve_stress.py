"""TVE lifetime stress test (REVIEW-LEAD 1.1 b, package V1): the kernel launch is asynchronous, and the inputs that die
right after it (the oldest ring frame, a temporary fp16 bias, the head's summed filter, the residual) go back to torch's
caching allocator while the kernel may not even have started. That is safe only because the allocator hands a freed
block to the next allocation on the SAME stream, whose work is queued after the kernel. This test makes the window as
wide as it gets and checks the result bit for bit.

usage (root, ComfyUI venv, one free GPU):  tve_stress.py RT_DIR [REPS] [--cpu-dry]
  RT_DIR   directory with tve_rt.py (or tve.py) and tve_conv.cubin - the runtime under test (prod copy in the V1 gate)
  REPS     repetitions of the lifetime case per shape (default 200)
  --cpu-dry  no GPU: the kernel replaced by a CPU conv with the same argument checks; checks the harness logic only
             (P0, P1, P2, N2, N3; the stream cases P3/N1 need CUDA and are reported SKIP)
Cases, per shape (decoder shapes at tile 1024: taps 512->512 at 128x128, taps 128->128 at 1024x1024, head 256->256
at 512x512 with the summed filter, buffered 256->256 at 256x256 over a 6-frame buffer, 4 output frames):
  P0  determinism: two launches on persistent inputs are bit-equal (else nothing below means anything)
  P1  lifetime x REPS: fresh inputs -> GPU busy-wait (_sleep) -> launch -> del the dying inputs -> allocate tensors of
      the same sizes and fill them with junk (same stream) -> result == reference. Also counts the reps in which the
      junk really landed in a freed input block (the hazard is exercised, not assumed).
  P2  ring as V1 keeps it (push_frames own=True: the fresh buf itself, the head as [buf, buf]), 24 frames, junk churn
      after every step: every output == the output from persistent frames; the old clone ring the same
  P3  a side stream that waits for the compute stream (as CausalMemoryCache._transfer_stream does) overwrites an input
      after the launch: result unchanged
Negative controls (must show a mismatch):
  N1  the oldest ring frame overwritten on a side stream that does NOT wait, before the compute stream reaches the
      kernel ("overwritten before synchronization")
  N2  the ring keeps the buffer (own=True) but its owner writes it after the push (own=True used against its rule)
  N3  comparator: one ulp in one element of the reference
Prints one line per case and TVE_STRESS ALL_PASS / SOME_FAIL.
"""
import importlib.util
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
RT_DIR = args[0]
REPS = int(args[1]) if len(args) > 1 else 200
CPU = "--cpu-dry" in sys.argv
CL = torch.channels_last_3d
JUNK = 3.0
RESULTS = []
t_start = time.time()


def check(name, ok, detail="", skip=False):
    RESULTS.append((name, True if skip else bool(ok)))
    print("%-62s %s  %s" % (name, "SKIP" if skip else ("PASS" if ok else "FAIL"), detail), flush=True)


path = os.path.join(RT_DIR, "tve_rt.py")
if not os.path.exists(path):
    path = os.path.join(RT_DIR, "tve.py")
spec = importlib.util.spec_from_file_location("tve_rt_stress", path)
RT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RT)


def conv_cpu(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None):
    """--cpu-dry stand-in for RT.conv3x3: the same view checks, a CPU conv over the frame pointers."""
    kt = len(frames)
    n, c = weight.shape[0], weight.shape[1]
    f0 = frames[0]
    _, c_in, z, hp, wp = f0.shape
    if weight.shape[2] != kt or c_in != c or not RT.supported(c, n, kt):
        raise ValueError("TVE: unsupported")
    for f in frames:
        st = f.stride()
        if f.shape != f0.shape or not (st[1] == 1 and st[4] == c and st[3] == wp * c) or f.stride(2) != f0.stride(2):
            raise ValueError("TVE: frame view")
    wcl = filter_cl if filter_cl is not None else weight.contiguous(memory_format=CL)
    o = torch.cat([F.conv3d(torch.cat([f[:, :, zi:zi + 1] for f in frames], dim=2), wcl,
                            None if bias is None else bias.to(wcl.dtype)) for zi in range(z)], dim=2)
    if residual is not None:
        o = o + residual
    return o.contiguous(memory_format=CL)


conv3x3 = conv_cpu if CPU else RT.conv3x3
if CPU:
    assert not torch.cuda.is_available(), "--cpu-dry: run with CUDA_VISIBLE_DEVICES="
    dev, dt = torch.device("cpu"), torch.float32
    torch.set_num_threads(4)
else:
    dev, dt = torch.device("cuda"), torch.float16
    print(torch.__version__, torch.cuda.get_device_name(0), "runtime", path, flush=True)
HAS_SLEEP = (not CPU) and hasattr(torch.cuda, "_sleep")
SLEEP_P1 = int(4e6)    # ~2 ms at 1.97 GHz: the frees and refills are queued long before the kernel starts
SLEEP_N1 = int(4e7)    # ~20 ms: the side-stream overwrite surely runs first


def busy(cycles):
    if HAS_SLEEP:
        torch.cuda._sleep(cycles)


def sync():
    if not CPU:
        torch.cuda.synchronize()


g = torch.Generator(device="cpu").manual_seed(20261208)


def padded(c, t, h, w):
    """(1, C, T, H+2, W+2) NDHWC with a zero spatial border, like the VAE's conv buffers."""
    x = torch.zeros(1, c, t, h + 2, w + 2, dtype=dt, device=dev).contiguous(memory_format=CL)
    x[:, :, :, 1:-1, 1:-1] = (torch.randn(1, c, t, h, w, generator=g) * 0.5).to(dev, dt)
    return x


def weights(cin, cout, kt=3):
    w = (torch.randn(cout, cin, kt, 3, 3, generator=g) * (cin * kt * 9) ** -0.5).to(dev, dt)
    return w.contiguous(memory_format=CL), (torch.randn(cout, generator=g) * 0.1).to(dev, torch.float32)


if CPU:
    SHAPES = [("taps 32->128 10x14 kt3 +res", "taps", 32, 128, 10, 14, True),
              ("head 32->128 12x9 kt1", "head", 32, 128, 12, 9, False),
              ("buf 32->128 8x8 kt3 z4 +res", "buf", 32, 128, 8, 8, True)]
else:
    SHAPES = [("taps 512->512 128x128 kt3 +res", "taps", 512, 512, 128, 128, True),
              ("taps 128->128 1024x1024 kt3", "taps", 128, 128, 1024, 1024, False),
              ("head 256->256 512x512 kt1 (summed filter)", "head", 256, 256, 512, 512, False),
              ("buf 256->256 256x256 kt3 z4 +res (one buffer)", "buf", 256, 256, 256, 256, True)]


class Case:
    """Masters stay alive for the reference; every launch gets fresh copies of the parts that die in the VAE."""

    def __init__(self, kind, cin, cout, h, w, res):
        self.kind = kind
        self.w, self.b = weights(cin, cout)
        if kind == "taps":
            self.masters = [padded(cin, 1, h, w) for _ in range(3)]
            z = 1
        elif kind == "head":
            self.masters = [padded(cin, 1, h, w)]
            z = 1
        else:
            self.masters = [padded(cin, 6, h, w)]   # halo 2 + 4 new frames, windows of 4
            z = 4
        self.res = (torch.randn(1, cout, z, h, w, generator=g) * 0.5).to(dev, dt).contiguous(memory_format=CL) \
            if res else None

    def filt(self):
        """The filter as the VAE hands it: the head's summed filter is a fresh temporary each call."""
        if self.kind == "head":
            return self.w.sum(dim=2, keepdim=True).contiguous(memory_format=CL)
        return self.w

    def frames(self, ins):
        if self.kind == "buf":
            return [ins[0][:, :, i:i + 4] for i in range(3)]
        return list(ins)

    def launch(self, ins, wf, bias, res):
        return conv3x3(self.frames(ins), wf, bias, residual=res, filter_cl=wf)

    def reference(self):
        out = self.launch(self.masters, self.filt(), self.b.clone(), self.res)
        sync()
        return out.clone()


def lifetime(case, ref, reps):
    mism = reuse = 0
    for _ in range(reps):
        ins = [m.clone(memory_format=CL) for m in case.masters]       # ring entries / buf: fresh blocks
        wf = case.filt()                                              # head: temporary summed filter
        bias = case.b.clone()                                         # fp32 -> runtime makes a temporary fp16 copy
        res = case.res.clone(memory_format=CL) if case.res is not None else None
        busy(SLEEP_P1)
        out = case.launch(ins, wf, bias, res)
        dying = {t.data_ptr() for t in ins}
        if res is not None:
            dying.add(res.data_ptr())
        if case.kind == "head":
            dying.add(wf.data_ptr())
        like = list(ins) + ([res] if res is not None else []) + ([wf] if case.kind == "head" else [])
        shapes = [(t.shape, t.dtype) for t in like]
        del ins, res, bias, like
        if case.kind == "head":
            del wf
        junk = [torch.empty(s, dtype=d, device=dev, memory_format=CL).fill_(JUNK) if len(s) == 5
                else torch.empty(s, dtype=d, device=dev).fill_(JUNK) for s, d in shapes]
        reuse += any(j.data_ptr() in dying for j in junk)
        del junk
        if not torch.equal(out, ref):
            mism += 1
        del out
    return mism, reuse


def ring_sim(cin, cout, h, w, steps=24, own=True, corrupt=False):
    """V1's ring for one conv: frame 0 = head (summed filter, ring [buf, buf]); frame t = kernel over ring[-2:] + buf,
    then the ring keeps buf itself (own) or a copy, oldest dropped at once; junk churn of the same size after each step.
    Returns (number of outputs differing from the persistent-frame reference, steps)."""
    wcl, b = weights(cin, cout)
    whead = wcl.sum(dim=2, keepdim=True).contiguous(memory_format=CL)
    xs = [padded(cin, 1, h, w) for _ in range(steps)]
    refs = []
    for t in range(steps):
        if t == 0:
            refs.append(conv3x3([xs[0]], whead, b, filter_cl=whead))
        else:
            refs.append(conv3x3([xs[max(t - 2, 0)], xs[t - 1], xs[t]], wcl, b, filter_cl=wcl))
    sync()
    refs = [r.clone() for r in refs]
    ring, bad = [], 0
    for t in range(steps):
        buf = xs[t].clone(memory_format=CL)          # _ck_taps: torch.empty + write_body
        busy(SLEEP_P1)
        if t == 0:
            out = conv3x3([buf], whead, b, filter_cl=whead)
            ring = [buf, buf] if own else [buf.clone(memory_format=CL), buf.clone(memory_format=CL)]
        else:
            out = conv3x3([ring[-2], ring[-1], buf], wcl, b, filter_cl=wcl)
            ring.append(buf if own else buf.clone(memory_format=CL))
            ring = ring[-2:]                           # the oldest frame dies right after the launch
        if corrupt:
            buf[:, :, :, 1:2, 1:-1].zero_()            # N2: the owner writes the buffer the ring kept
        del buf
        junk = torch.empty_like(xs[t], memory_format=CL).fill_(JUNK)
        del junk
        bad += not torch.equal(out, refs[t])
        del out
    return bad, steps


def side_overwrite(case, ref, reps, wait):
    side = torch.cuda.Stream()
    mism = 0
    for _ in range(reps):
        ins = [m.clone(memory_format=CL) for m in case.masters]
        busy(SLEEP_N1)
        out = case.launch(ins, case.filt(), case.b.clone(), case.res)
        if wait:
            side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            ins[0].fill_(JUNK)                         # the oldest ring frame (frame t-2 / the buffer's head)
        torch.cuda.synchronize()
        mism += not torch.equal(out, ref)
        del ins, out
    return mism


for name, kind, cin, cout, h, w, res in SHAPES:
    t0 = time.time()
    case = Case(kind, cin, cout, h, w, res)
    ref = case.reference()
    again = case.reference()
    check("P0 %s determinism" % name, torch.equal(ref, again))
    mism, reuse = lifetime(case, ref, REPS)
    check("P1 %s lifetime x%d" % (name, REPS), mism == 0 and (reuse > 0 or CPU),
          "mismatches %d, junk landed in a freed input block in %d/%d reps, %.1f s" % (
              mism, reuse, REPS, time.time() - t0))
    if CPU:
        check("P3 %s side stream waits" % name, True, "needs CUDA", skip=True)
        check("N1 %s NEG side stream overwrites before sync" % name, True, "needs CUDA", skip=True)
    else:
        m3 = side_overwrite(case, ref, 10, wait=True)
        check("P3 %s side stream waits, then overwrites" % name, m3 == 0, "mismatches %d/10" % m3)
        if HAS_SLEEP:
            m1 = side_overwrite(case, ref, 10, wait=False)
            check("N1 %s NEG side stream overwrites before sync" % name, m1 > 0, "mismatches %d/10 (must be > 0)" % m1)
        else:
            check("N1 %s NEG" % name, False, "torch.cuda._sleep missing: the race window cannot be forced")
    del case, ref, again
    if not CPU:
        torch.cuda.empty_cache()

rc = (32, 128, 10, 14) if CPU else (512, 512, 128, 128)
bad, n = ring_sim(*rc, own=True)
check("P2 ring as V1 keeps it (own, head [buf, buf]) %dx%d" % rc[2:], bad == 0, "mismatches %d/%d" % (bad, n))
bad, n = ring_sim(*rc, own=False)
check("P2b ring with copies (pre-V1)", bad == 0, "mismatches %d/%d" % (bad, n))
bad, n = ring_sim(*rc, own=True, corrupt=True)
check("N2 NEG ring keeps buf but the owner writes it after the push", bad > 0, "mismatches %d/%d (must be > 0)" % (bad, n))
case = Case("taps", *((32, 128, 6, 6) if CPU else (128, 128, 64, 64)), False)
ref = case.reference()
o = ref.clone()
bits = o.view(torch.int16 if dt == torch.float16 else torch.int32)   # same element size: a bit view of the values
bits[0, 3, 0, 2, 2] += 1                                               # one ulp
check("N3 NEG comparator: one ulp in one element", not torch.equal(o, ref) and (o != ref).sum().item() == 1)
if not CPU:
    print("peak alloc %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
fails = [n for n, ok in RESULTS if not ok]
print("TVE_STRESS %s (%d checks, %d failed, %.1f s)" % ("ALL_PASS" if not fails else "SOME_FAIL", len(RESULTS),
                                                       len(fails), time.time() - t_start), flush=True)
