"""RT6 / V2 runtime: the folded Upsample3D for ComfyUI's SeedVR2 VAE, behind CMP50_TVE_UPFOLD=1 (see fold_patch.py).
Installed next to vae.py as comfy/ldm/seedvr/tve_upfold.py with the math as tve_upfold_math.py (= rt6/up_fold.py) and,
for the GPU kernel, the TVE v6 runtime as tve6_rt.py (= rt6/tve6.py) + tve_conv_v6.cubin.

What it replaces: Upsample3D.run / Upsample3D.frames (vae.py:1079-1117). The 1x1 expansion, the pixel shuffle and the
hi-res buffer are gone; each output frame is ONE convolution over the low-res input: per output phase (a, b) a 2x2 window,
over the 1-3 low-res frames the three causal taps read, with a composite filter and border-class biases (math and proof:
up_fold.py, fold_test.py). The conv's cache ring keeps the padded LOW-res frames it still needs (at most 2) instead of two
padded hi-res frames: they are pushed into the same CausalMemoryCache under the key ("upfold", conv), so the same int8
packing / host offload policy applies (a 4x smaller frame each); the descriptor ring [(frame id, temporal phase)] sits in
a side dict of that cache object. A frame that is both in the ring and fresh in the call (frames(): phase 1 after phase 0)
is read fresh - exact where prod reads its packed copy.

Numerics: composites are built in float64 on the CPU from the stored weights (deterministic, identical on every card),
rounded to fp16 once (env CMP50_TVE_UPFOLD_ROUND: 'sum' = sum-preserving over the taps of each (phase, n, c), default;
'rn' = nearest), border biases kept fp32 and added before the single output rounding (kernel). The fold changes the order
of the sums, so the result is NOT bit-equal to the unfolded path; gates: fp32 reference + negative controls.
env CMP50_TVE_UPFOLD_KERNEL=0 forces the torch path (any device/dtype; fp16 on CUDA then computes in fp32).
env CMP50_TVE_UPFOLD_CACHE=DIR keeps built composites on disk keyed by the weights' content hash (one build per model).
Only batch 1 with caching (vae.py's slicing runs one video at a time); a batch > 1 is folded per video when nothing is
cached (MemoryState.DISABLED), otherwise ValueError.
"""
import hashlib
import os
import weakref

import torch

try:
    from . import tve_upfold_math as M   # installed next to vae.py
except ImportError:                       # rt6 directory (tests)
    import up_fold as M

VERSION = "upfold-1"
ROUND = os.environ.get("CMP50_TVE_UPFOLD_ROUND", "sum")
USE_KERNEL = os.environ.get("CMP50_TVE_UPFOLD_KERNEL", "1") == "1"
CACHE_DIR = os.environ.get("CMP50_TVE_UPFOLD_CACHE", "")
_CL = torch.channels_last_3d
_FAULT = None   # negative controls of the tests only: 'ring_tag' | 'swap_phase' | 'no_edge' (torch path)
stats = {"calls": 0, "frames_out": 0, "kernel": 0, "torch": 0, "built": 0, "disk": 0, "kernel_err": 0}
_states = weakref.WeakKeyDictionary()   # Upsample3D -> {"key": weight signature, "comp": {...}}
_tve6 = None


def _kernel_mod():
    global _tve6
    if _tve6 is None:
        try:
            from . import tve6_rt as m
        except ImportError:
            import tve6 as m
        _tve6 = m
    return _tve6


def _weights(up):
    return up.upscale_conv.weight, up.upscale_conv.bias, up.conv.weight, up.conv.bias


def _wsig(t):
    try:
        ver = t._version
    except RuntimeError:
        ver = None
    return (t.data_ptr(), ver, tuple(t.shape), t.dtype, str(t.device))


def _content_hash(ws, sig):
    h = hashlib.sha256()
    for t in ws:
        h.update(t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    h.update(repr((sig, ROUND, VERSION)).encode())
    return h.hexdigest()[:32]


def composite(up, sig, device, dtype):
    """(Wc, Bc, table) for signature ``sig`` of module ``up`` on ``device``: Wc (4, N, C, G, 2, 2) in the compute dtype
    (fp16 values rounded per ROUND when dtype is fp16), Bc (4, 2, 2, N) fp32 (float64 for float64 runs), table = the
    kernel's K-walk filter (4, N, G, C/32, 2, 2, 32) fp16 contiguous (fp16 on CUDA only) and bias table (4, 4, N) fp32."""
    st = _states.get(up)
    ws = _weights(up)
    key = tuple(_wsig(t) for t in ws)
    if st is None or st["key"] != key:
        st = {"key": key, "comp": {}}
        _states[up] = st
    ck = (sig, str(device), dtype)
    hit = st["comp"].get(ck)
    if hit is not None:
        return hit
    path = None
    wc = bc = None
    if CACHE_DIR and dtype == torch.float16:
        path = os.path.join(CACHE_DIR, "upfold_%s.pt" % _content_hash(ws, sig))
        if os.path.exists(path):
            d = torch.load(path, map_location="cpu")
            wc, bc = d["wc16"].to(torch.float64), d["bc"]
            stats["disk"] += 1
    if wc is None:
        w1, b1, w3, b3 = (t.detach().to("cpu", torch.float64) for t in ws)
        wc, bc = M.fold_weights(w1, b1, w3, b3, up.temporal_ratio, sig)
        if dtype == torch.float16:
            wc = M.round_fp16(wc, ROUND)
        stats["built"] += 1
        if path is not None:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = path + ".tmp%d" % os.getpid()
            torch.save({"wc16": wc.to(torch.float16), "bc": bc.to(torch.float32), "sig": sig, "round": ROUND}, tmp)
            os.replace(tmp, path)
    n, c, g = wc.shape[1], wc.shape[2], wc.shape[3]
    bdt = torch.float64 if dtype == torch.float64 else torch.float32
    entry = {"wc": wc.to(device=device, dtype=dtype), "bc": bc.to(device=device, dtype=bdt), "table": None,
             "btab": None}
    if dtype == torch.float16 and torch.device(device).type == "cuda" and c % 32 == 0:
        entry["table"] = wc.to(torch.float16).reshape(4, n, c // 32, 32, g, 2, 2).permute(
            0, 1, 4, 2, 5, 6, 3).contiguous().to(device)
        entry["btab"] = bc.to(torch.float32).reshape(4, 4, n).contiguous().to(device)
    st["comp"][ck] = entry
    return entry


_fid = [0]


def _new_fid():
    _fid[0] += 1
    return _fid[0]


def _ring_key(up):
    k = up.__dict__.get("_upfold_ring_key")
    if k is None:
        k = up.__dict__["_upfold_ring_key"] = ("upfold", up.conv)
    return k


def _tags(memory_cache):
    d = memory_cache.__dict__.get("_upfold_tags")
    if d is None:
        d = memory_cache.__dict__["_upfold_tags"] = {}
    return d


def _padded(x):
    """(1, C, F, h, w) -> zero-bordered (1, C, F, h+2, w+2) channels_last_3d buffer; returns [(fid, frame view)]."""
    b, c, f, h, w = x.shape
    buf = torch.empty((1, c, f, h + 2, w + 2), dtype=x.dtype, device=x.device, memory_format=_CL)
    buf[:, :, :, 0].zero_()
    buf[:, :, :, -1].zero_()
    buf[:, :, :, :, 0].zero_()
    buf[:, :, :, :, -1].zero_()
    buf[:, :, :, 1:-1, 1:-1].copy_(x)
    return [(_new_fid(), buf[:, :, i:i + 1]) for i in range(f)]


def _conv_one(up, frames, sig, out_view):
    """One output frame (1, N, 1, 2h, 2w) from padded low-res frame views (1, C, 1, h+2, w+2)."""
    f0 = frames[0]
    comp = composite(up, sig, f0.device, f0.dtype)
    if USE_KERNEL and comp["table"] is not None and out_view.is_cuda:
        try:
            _kernel_mod().up_conv(frames, comp["table"], comp["btab"], out_view)
            stats["kernel"] += 1
            return
        except ValueError:
            stats["kernel_err"] += 1
    wk, bk = comp["wc"], comp["bc"]
    cd = torch.float32 if f0.dtype == torch.float16 else f0.dtype
    y = M.fold_conv([fr[0, :, 0].to(cd) for fr in frames], wk.to(cd), bk.to(cd),
                    fault=_FAULT if _FAULT in ("swap_phase", "no_edge") else None)
    out_view.copy_(y[None, :, None])
    stats["torch"] += 1


def _call(up, fresh, body, state_name, memory_cache):
    """vae.py _ck_buffered/_ck_taps over the folded conv. fresh = {fid: frame view} of this call, body = [(fid, t)];
    returns (1, N, len(body), 2h, 2w)."""
    key = _ring_key(up)
    mc = memory_cache
    if mc is not None and state_name != "ACTIVE":
        mc.discard(key)
        _tags(mc).pop(key, None)
    tag = None
    if mc is not None and key in mc:
        tag = _tags(mc).get(key)
    view = {}
    ring_fids = []
    if tag is not None:
        cached = []
        mc.for_each_frame(key, lambda i, fr: cached.append(fr))
        if len(cached) != len(tag["fids"]):
            raise RuntimeError("CMP50 TVE UPFOLD: ring of %d frames, tags for %d" % (len(cached), len(tag["fids"])))
        ring_fids = list(tag["fids"])
        view.update(zip(ring_fids, cached))
        halo = list(tag["desc"])
    else:
        halo = [body[0], body[0]]
    view.update(fresh)                      # fresh wins over a cached copy of the same frame
    seq = halo + body
    _, c, _, hp, wp = next(iter(fresh.values())).shape
    f0 = next(iter(fresh.values()))
    n = up.conv.weight.shape[0]
    out = torch.empty((1, n, len(body), 2 * (hp - 2), 2 * (wp - 2)), dtype=f0.dtype, device=f0.device,
                      memory_format=_CL)
    for k in range(len(body)):
        order, sig = [], []
        for fid, t in seq[k:k + 3]:
            if fid not in order:
                order.append(fid)
            sig.append((order.index(fid), t))
        _conv_one(up, [view[f] for f in order], tuple(sig), out[:, :, k:k + 1])
    if mc is not None and state_name in ("INITIALIZING", "ACTIVE"):
        desc = seq[-2:]
        if _FAULT == "ring_tag" and up.temporal_ratio == 2:
            desc = [(f, 1 - t) for f, t in desc]
        need = []
        for fid, _ in desc:
            if fid not in need:
                need.append(fid)
        push = [f for f in need if f not in ring_fids]
        for f in push:
            mc.push_frames(key, fresh[f], 2)
        mc.keep_last(key, len(need))
        _tags(mc)[key] = {"fids": need, "desc": desc}
    elif mc is not None:
        mc.discard(key)
        _tags(mc).pop(key, None)
    stats["calls"] += 1
    stats["frames_out"] += len(body)
    return out


def run(up, source, memory_state, memory_cache):
    """Upsample3D.run, folded. ``source`` is the 1-list vae.py hands over (emptied here)."""
    x = source.pop()
    state = memory_state.name
    if x.size(0) != 1:
        if state != "DISABLED":
            raise ValueError("CMP50 TVE UPFOLD: batch %d with a causal cache" % x.size(0))
        return torch.cat([run(up, [x[i:i + 1]], memory_state, None) for i in range(x.size(0))])
    drop_head = up.temporal_up and state != "ACTIVE"
    frames = _padded(x)
    del x
    body = [(fid, t) for i, (fid, _) in enumerate(frames) for t in range(up.temporal_ratio)
            if not (drop_head and i == 0 and t > 0)]
    return _call(up, dict(frames), body, state, memory_cache)


def frames(up, source, memory_state, memory_cache):
    """Upsample3D.frames, folded: one boxed output frame per temporal phase of the one input frame."""
    x = source.pop()
    state = memory_state.name
    (fid, fr), = _padded(x)
    del x
    phases = [0] if up.temporal_up and state != "ACTIVE" else range(up.temporal_ratio)
    for k, t in enumerate(phases):
        box = [_call(up, {fid: fr}, [(fid, t)], state if k == 0 else "ACTIVE", memory_cache)]
        yield box
        del box
