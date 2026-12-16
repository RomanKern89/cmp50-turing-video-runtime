"""TVE runtime v5: loads tve_conv_v5.cubin (nvcc 12.8, sm_75) through the CUDA Driver API into the running torch process
and launches it on torch's current stream of the frames' device. No torch extension build, so no CUDA toolkit / torch
ABI coupling.

v5 against v4 (tve.py md5 53e9506e + tve_conv.cubin): the same output bit for bit (K-1: MMA order, K-2: filter table in
the kernel's K walk order, see tve_conv_v5.cu), plus checks v4 left implicit:
  - every pointer the kernel reads or writes with 16-byte vector access must be 16-byte aligned (bias: 4 bytes),
    otherwise ValueError (the VAE patch catches ValueError and falls back to cuDNN) instead of a misaligned-address
    fault that would kill the worker;
  - the module is loaded for, and the kernel launched on, the device of the frames (v4: torch.cuda.current_device()),
    under a device guard, on that device's current stream; out / residual / filter must be on the same device;
  - out must be fp16; ctypes argtypes / restype for every driver call.
The v5 kernels are named tve5_* / tve5c_*: this runtime refuses the v4 cubin and the v4 runtime refuses this one
(cuModuleGetFunction fails).

conv3x3(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None,
        filter_k2=None, cubin=None, k2=None)          (the v4 call forms work unchanged)
  frames    list of KT tensors, each a pre-padded NHWC fp16 frame window: a (1, C, Z, Hp, Wp) channels_last_3d view
            (Z output frames share one frame stride) or a (1, C, 1, Hp, Wp) frame; all on one CUDA device
  weight    (N, C, KT, 3, 3) fp16, any layout
  filter_cl the same filter, fp16 channels_last_3d (v4 API, unchanged)
  filter_k2 an explicit K-walk table (N, KT, C/32, 9, 32) contiguous fp16 - tests and gates only
  k2        None: the K-2 cache decides (below); True: build a table for this call when none is cached (gate timing
            "v5 incl. permute"); False: never a table
  cubin     another cubin with the same kernel names - gate-only builds; default tve_conv_v5.cubin next to this file
  returns   (1, N, Z, Hp-2, Wp-2) fp16 channels_last_3d

Kernel families (same MMA order, bit-identical to each other and to v4): tve5_* read the K-2 table, tve5c_* read the
channels_last_3d filter as v4 does. A call without a table uses tve5c_* and costs no extra copy.

K-2 table cache (env TVE_K2_CACHE_MB, default 0 = no cache: every call is tve5c_*, no new resident memory).
With a budget:
  - a filter tensor is admitted on its SECOND call while it is alive and unchanged; a fresh temporary (the causal
    head's summed filter is a new tensor on every call) is never admitted and costs nothing;
  - admission is in order of benefit: score = pixels per call (max seen) x gain(raster). Per table byte the kernel time
    saved is proportional to pixels x relative gain, and the gain is expected on raster 0 shapes (filter <= 3 MB: the
    blocks in flight stream B from L2); raster 1 shapes share one output-channel slice of B in L2, gain(1) =
    TVE_K2_R1_GAIN (default 0.1, an ESTIMATE until the K1 gate measures it). When the budget is full a candidate
    evicts the lowest-score entries whose score is below score / 2 if that frees enough room, else it is rejected.
    An evicted entry can never evict its evictor (factor 2), so the cyclic VAE walk settles on the best set.
  - entry key: the source tensor's identity (weakref, so a recycled id() cannot hit) and (_version, data_ptr, shape,
    stride, dtype, device); the entry dies with the source tensor. Known holes, with the cache on only: a write through
    .data (e.g. comfy copy_to_param) bumps neither _version nor data_ptr, and inference-mode tensors have no _version
    (in-place writes to them are not seen) - with weight patching keep the cache off.

Lifetime of temporaries (the launch is asynchronous): conv3x3 returns as soon as the kernel is queued. Tensors made
here for one call (the fp16 bias copy, a channels_last copy of the filter, a forced table, a table evicted from the
cache) and tensors the caller drops right after the call (the summed first-frame filter, the oldest cache-ring frame in
vae.py _tve_taps) are freed while the kernel may still read them. That is safe only because torch's caching allocator
gives a freed block to the next allocation on the SAME stream, which runs after this kernel. Keep it so: the kernel
goes on torch.cuda.current_stream(frames' device) (done here); a caller that hands such a block to another stream must
first make that stream wait on this one (wait_stream or record_stream).
"""
import ctypes
import os
import weakref

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.path.join(_HERE, "tve_conv_v5.cubin")
_CL = torch.channels_last_3d
_lib = None
_fn = {}  # (device index, cubin path, kernel name) -> (function, module, image)


class _Params(ctypes.Structure):
    _fields_ = [("in0", ctypes.c_void_p), ("in1", ctypes.c_void_p), ("in2", ctypes.c_void_p),
                ("w", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("res", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("in_zstride", ctypes.c_longlong), ("out_zstride", ctypes.c_longlong),
                ("H", ctypes.c_int), ("W", ctypes.c_int), ("Wp", ctypes.c_int), ("C", ctypes.c_int),
                ("N", ctypes.c_int), ("KT", ctypes.c_int), ("M", ctypes.c_int), ("raster", ctypes.c_int)]


def _driver():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL("libcuda.so.1")
        vp, u = ctypes.c_void_p, ctypes.c_uint
        lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorName.restype = ctypes.c_int
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        # (f, gridXYZ, blockXYZ, sharedMemBytes, hStream, kernelParams, extra)
        lib.cuLaunchKernel.argtypes = [vp, u, u, u, u, u, u, u, vp, vp, vp]
        lib.cuLaunchKernel.restype = ctypes.c_int
        _lib = lib
    return _lib


def _check(rc, what):
    if rc != 0:
        name = ctypes.c_char_p()
        _lib.cuGetErrorName(rc, ctypes.byref(name))
        raise RuntimeError("TVE %s failed: %d %s" % (what, rc, name.value))


def _function(name, device, cubin=None):
    """The kernel in the primary context of ``device`` (one module per device and cubin)."""
    path = os.path.abspath(cubin or _CUBIN)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, path, name)
    hit = _fn.get(key)
    if hit is not None:
        return hit[0]
    lib = _driver()
    torch.cuda.init()
    with torch.cuda.device(idx):
        torch.zeros(1, device=torch.device("cuda", idx))  # makes torch's primary context of idx current on this thread
        with open(path, "rb") as fh:
            data = fh.read()
        mod = ctypes.c_void_p()
        _check(lib.cuModuleLoadData(ctypes.byref(mod), data), "cuModuleLoadData %s" % path)
        fn = ctypes.c_void_p()
        _check(lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction %s" % name)
    _fn[key] = (fn, mod, data)  # keep the image alive with the module
    return fn


def _frame_view_ok(t):
    """(1, C, Z, Hp, Wp) with NDHWC strides: channel stride 1, W stride C, H stride Wp*C."""
    b, c, z, hp, wp = t.shape
    st = t.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == wp * c and t.dtype == torch.float16 and t.is_cuda


def _check_aligned(named, align=16):
    """ValueError unless every (name, tensor) starts on an ``align``-byte boundary (the kernel's vector width)."""
    for name, t in named:
        if t.data_ptr() % align:
            raise ValueError("TVE: %s pointer not %d-byte aligned (data_ptr %% %d = %d)"
                             % (name, align, align, t.data_ptr() % align))


def supported(c_in, n_out, kt, kh=3, kw=3, stride=(1, 1, 1)):
    return (c_in % 32 == 0 and n_out % 128 == 0 and kt in (1, 2, 3) and kh == 3 and kw == 3
            and tuple(stride) == (1, 1, 1))


# ---- K-2 filter table and its cache ----------------------------------------------------------------------------------
def table_from(src):
    """(N, C, KT, 3, 3) filter, any layout -> K-walk table (N, KT, C/32, 9, 32) contiguous, same dtype and device.
    Element [n][f][c//32][dy*3+dx][c%32] = src[n][c][f][dy][dx]: a pure copy."""
    n, c, kt = src.shape[0], src.shape[1], src.shape[2]
    return src.permute(0, 2, 3, 4, 1).reshape(n, kt, 9, c // 32, 32).permute(0, 1, 3, 2, 4).contiguous()


def _env_float(name, default):
    v = os.environ.get(name)  # empty counts as unset (ERR-143811)
    return float(v) if v else default


K2_CACHE_BYTES = int(_env_float("TVE_K2_CACHE_MB", 0.0) * 1048576)
K2_R1_GAIN = _env_float("TVE_K2_R1_GAIN", 0.1)
K2_EVICT_FACTOR = 2.0
_k2 = {}       # id(src) -> [weakref to src, signature, table, score]
_k2_seen = {}  # id(src) -> [weakref to src, signature, score]: seen once, no table yet
_k2_info = {"hit": 0, "build": 0, "admit": 0, "evict": 0, "reject": 0, "entries": 0, "bytes": 0}


def _signature(t):
    try:
        ver = t._version
    except RuntimeError:  # inference-mode tensors have no version counter: identity + data_ptr only
        ver = None
    return (ver, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _k2_remove(key, ref=None):
    ent = _k2.get(key)
    if ent is not None and (ref is None or ent[0] is ref):
        del _k2[key]
        _k2_info["entries"] -= 1
        _k2_info["bytes"] -= ent[2].numel() * ent[2].element_size()


def _seen_remove(key, ref=None):
    ent = _k2_seen.get(key)
    if ent is not None and (ref is None or ent[0] is ref):
        del _k2_seen[key]


def k2_score(m, z, raster):
    """Benefit of a cached table per byte (see the module doc): pixels per call x gain(raster)."""
    return float(m) * float(z) * (1.0 if not raster else K2_R1_GAIN)


def _k2_lookup(src, score):
    """The cached K-2 table of ``src`` (admitting it when the policy says so), or None -> the tve5c_ kernel."""
    if K2_CACHE_BYTES <= 0:
        return None
    key = id(src)
    sig = _signature(src)
    ent = _k2.get(key)
    if ent is not None:
        if ent[0]() is src and ent[1] == sig:
            if score > ent[3]:
                ent[3] = score
            _k2_info["hit"] += 1
            return ent[2]
        _k2_remove(key)  # the same tensor changed, or a recycled id() of a dead tensor
    seen = _k2_seen.get(key)
    if seen is None or seen[0]() is not src or seen[1] != sig:
        try:
            ref = weakref.ref(src, lambda r, k=key: _seen_remove(k, r))
        except TypeError:  # a tensor type without weak references: never cached
            return None
        _k2_seen[key] = [ref, sig, score]
        return None
    score = max(score, seen[2])
    seen[2] = score
    nbytes = src.numel() * src.element_size()
    room = K2_CACHE_BYTES - _k2_info["bytes"]
    victims = []
    if nbytes > room:
        for sc, k in sorted((e[3], k) for k, e in _k2.items() if e[3] * K2_EVICT_FACTOR < score):
            if room >= nbytes:
                break
            victims.append(k)
            room += _k2[k][2].numel() * _k2[k][2].element_size()
        if room < nbytes:
            _k2_info["reject"] += 1
            return None
    for k in victims:
        _k2_remove(k)  # stream order makes freeing a table a queued kernel still reads safe (module doc)
        _k2_info["evict"] += 1
    table = table_from(src)
    _k2_info["build"] += 1
    _k2[key] = [weakref.ref(src, lambda r, k=key: _k2_remove(k, r)), sig, table, score]
    _seen_remove(key)
    _k2_info["admit"] += 1
    _k2_info["entries"] += 1
    _k2_info["bytes"] += nbytes
    return table


def filter_table(src):
    """The K-walk table of ``src``: the cached one if present, else a fresh copy (not admitted)."""
    ent = _k2.get(id(src))
    if ent is not None and ent[0]() is src and ent[1] == _signature(src):
        return ent[2]
    _k2_info["build"] += 1
    return table_from(src)


def k2_cache_info():
    return dict(_k2_info, budget=K2_CACHE_BYTES, seen=len(_k2_seen))


def clear_cache():
    for key in list(_k2):
        _k2_remove(key)
    _k2_seen.clear()


# weights above this many bytes do not stay in the 6 MB L2 next to the activations: walk pixels first, so the blocks in
# flight share one output-channel slice of the filter (3x3x3 512->512: 14 MB, 28 -> ? TFLOPS)
RASTER_WEIGHT_BYTES = 3 * 1024 * 1024


# kernel variants (both families): name suffix -> (suffix, pixels per block, threads per block); "" is v3
VARIANTS = {"": ("conv3x3", 128, 128), "e": ("conv3x3_e", 128, 128),
            "w": ("conv3x3_w", 256, 256), "we": ("conv3x3_we", 256, 256)}
FAMILY = {True: "tve5_", False: "tve5c_"}  # K-2 table / channels_last_3d filter
# "e" (staged coalesced epilogue) measured 16:12Z on the decoder shapes: 128->128 1440p +residual 58.6 TF vs v3 48.0,
# 256->256 720p 63.6 vs 54.4, 256->128 1440p 66.5 vs 59.9, never worse than v3 by more than 4 % except tiny 3x3x3
# (96x160: 60-65 vs 67). "w"/"we" (256 px, 1 block/SM) lose everywhere. Same selection rule as v4.
DEFAULT_VARIANT = os.environ.get("TVE_VARIANT", "e")


def conv3x3(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None,
            filter_k2=None, cubin=None, k2=None):
    kt = len(frames)
    n, c = weight.shape[0], weight.shape[1]
    if weight.shape[2] != kt or weight.shape[3:] != (3, 3):
        raise ValueError("TVE: weight %s does not match %d frames" % (tuple(weight.shape), kt))
    f0 = frames[0]
    dev = f0.device
    _, c_in, z, hp, wp = f0.shape
    if c_in != c or not supported(c, n, kt):
        raise ValueError("TVE: unsupported conv C=%d N=%d KT=%d" % (c, n, kt))
    for f in frames:
        if f.shape != f0.shape or not _frame_view_ok(f) or f.device != dev:
            raise ValueError("TVE: frame view %s strides %s not NDHWC fp16" % (tuple(f.shape), f.stride()))
        if f.stride(2) != f0.stride(2):
            raise ValueError("TVE: frames must share the output-frame stride")
        if (hp * wp * c) >= 2 ** 31:
            raise ValueError("TVE: frame too large for 32-bit offsets")
    if z > 1 and f0.stride(2) % 8:
        raise ValueError("TVE: output-frame stride %d is not a multiple of 16 bytes" % f0.stride(2))
    h, w = hp - 2, wp - 2
    m = h * w
    if raster is None:
        raster = 1 if n * c * kt * 9 * 2 > RASTER_WEIGHT_BYTES else 0  # v3 (tap-inner K): 3x3x3 512ch 46 -> 61 TF
    raster = int(raster)
    if filter_k2 is not None:
        wk = filter_k2
        if (wk.dtype != torch.float16 or wk.device != dev or tuple(wk.shape) != (n, kt, c // 32, 9, 32)
                or not wk.is_contiguous()):
            raise ValueError("TVE: filter_k2 must be a contiguous fp16 (N, KT, C/32, 9, 32) table on the frames' device")
        use_k2 = True
    else:
        src = filter_cl if filter_cl is not None else weight
        if src.dtype != torch.float16 or src.device != dev or tuple(src.shape) != tuple(weight.shape):
            raise ValueError("TVE: filter must be fp16 %s on the frames' device" % (tuple(weight.shape),))
        if filter_cl is not None and not filter_cl.is_contiguous(memory_format=_CL):
            raise ValueError("TVE: filter_cl must be channels_last_3d")
        if k2 is None:
            wk = _k2_lookup(src, k2_score(m, z, raster))
        else:
            wk = filter_table(src) if k2 else None
        use_k2 = wk is not None
        if not use_k2:
            wk = filter_cl if filter_cl is not None else weight.contiguous(memory_format=_CL)
    if out is None:
        out = torch.empty((1, n, z, h, w), dtype=torch.float16, device=dev, memory_format=_CL)
    if not (out.is_contiguous(memory_format=_CL) and out.shape == (1, n, z, h, w) and out.dtype == torch.float16
            and out.device == dev):
        raise ValueError("TVE: out must be fp16 channels_last_3d (1, N, Z, H, W) on the frames' device")
    if residual is not None and not (residual.shape == out.shape and residual.is_contiguous(memory_format=_CL)
                                     and residual.dtype == torch.float16 and residual.device == dev):
        raise ValueError("TVE: residual must match out")
    if bias is not None:
        bias = bias.to(torch.float16).contiguous()
        if bias.device != dev or bias.numel() != n:
            raise ValueError("TVE: bias must have N=%d elements on the frames' device" % n)
        _check_aligned((("bias", bias),), 4)  # read as half2
    _check_aligned([("frame%d" % i, f) for i, f in enumerate(frames)] + [("filter", wk), ("out", out)]
                   + ([("residual", residual)] if residual is not None else []))
    p = _Params()
    p.in0 = frames[0].data_ptr()
    p.in1 = frames[1].data_ptr() if kt > 1 else 0
    p.in2 = frames[2].data_ptr() if kt > 2 else 0
    p.w = wk.data_ptr()
    p.bias = bias.data_ptr() if bias is not None else 0
    p.res = residual.data_ptr() if residual is not None else 0
    p.out = out.data_ptr()
    p.in_zstride = f0.stride(2)
    p.out_zstride = m * n
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, m, raster
    suffix, bm, nt = VARIANTS[DEFAULT_VARIANT if variant is None else variant]
    fn = _function(FAMILY[use_k2] + suffix, dev, cubin)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    gx, gy = (-(-m // bm), n // 128) if raster else (n // 128, -(-m // bm))
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, stream, args, None), "cuLaunchKernel")
    return out
