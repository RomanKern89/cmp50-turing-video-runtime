"""TVE runtime: loads tve_conv.cubin (nvcc 12.8, sm_75) through the CUDA Driver API into the running torch process and
launches it on torch's current stream. No torch extension build, so no CUDA toolkit / torch ABI coupling.

conv3x3(frames, weight, bias=None, residual=None, out=None)
  frames   list of KT tensors, each a pre-padded NHWC fp16 frame window: a (1, C, Z, Hp, Wp) channels_last_3d view
           (Z output frames share one frame stride) or a (1, C, 1, Hp, Wp) frame; all on one CUDA device
  weight   (N, C, KT, 3, 3) fp16, any layout (made channels_last_3d once per call - cache it upstream)
  returns  (1, N, Z, Hp-2, Wp-2) fp16 channels_last_3d
"""
import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CL = torch.channels_last_3d
_lib = None
_fn = {}


class _Params(ctypes.Structure):
    _fields_ = [("in0", ctypes.c_void_p), ("in1", ctypes.c_void_p), ("in2", ctypes.c_void_p),
                ("w", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("res", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("in_zstride", ctypes.c_longlong), ("out_zstride", ctypes.c_longlong),
                ("H", ctypes.c_int), ("W", ctypes.c_int), ("Wp", ctypes.c_int), ("C", ctypes.c_int),
                ("N", ctypes.c_int), ("KT", ctypes.c_int), ("M", ctypes.c_int), ("raster", ctypes.c_int)]


def _check(rc, what):
    if rc != 0:
        name = ctypes.c_char_p()
        _lib.cuGetErrorName(rc, ctypes.byref(name))
        raise RuntimeError("TVE %s failed: %d %s" % (what, rc, name.value))


def _function(name="tve_conv3x3", cubin=None):
    """The kernel in the current device's context (one module per device)."""
    global _lib
    dev = torch.cuda.current_device()
    key = (dev, name)
    if key in _fn:
        return _fn[key]
    if _lib is None:
        _lib = ctypes.CDLL("libcuda.so.1")
        _lib.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    torch.cuda.init()
    torch.zeros(1, device="cuda")  # makes torch's primary context current on this thread
    data = open(cubin or os.path.join(_HERE, "tve_conv.cubin"), "rb").read()
    mod = ctypes.c_void_p()
    _check(_lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data)), "cuModuleLoadData")
    fn = ctypes.c_void_p()
    _check(_lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction")
    _fn[key] = (fn, data)  # keep the image alive with the module
    return _fn[key]


def _frame_view_ok(t):
    """(1, C, Z, Hp, Wp) with NDHWC strides: channel stride 1, W stride C, H stride Wp*C."""
    b, c, z, hp, wp = t.shape
    st = t.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == wp * c and t.dtype == torch.float16 and t.is_cuda


def supported(c_in, n_out, kt, kh=3, kw=3, stride=(1, 1, 1)):
    return (c_in % 32 == 0 and n_out % 128 == 0 and kt in (1, 2, 3) and kh == 3 and kw == 3
            and tuple(stride) == (1, 1, 1))


# weights above this many bytes do not stay in the 6 MB L2 next to the activations: walk pixels first, so the blocks in
# flight share one output-channel slice of the filter (3x3x3 512->512: 14 MB, 28 -> ? TFLOPS)
RASTER_WEIGHT_BYTES = 3 * 1024 * 1024


# kernel variants in the v4 cubin: name -> (function, pixels per block, threads per block); "" is v3
VARIANTS = {"": ("tve_conv3x3", 128, 128), "e": ("tve_conv3x3_e", 128, 128),
            "w": ("tve_conv3x3_w", 256, 256), "we": ("tve_conv3x3_we", 256, 256)}
# "e" (staged coalesced epilogue) measured 16:12Z on the decoder shapes: 128->128 1440p +residual 58.6 TF vs v3 48.0,
# 256->256 720p 63.6 vs 54.4, 256->128 1440p 66.5 vs 59.9, never worse than v3 by more than 4 % except tiny 3x3x3
# (96x160: 60-65 vs 67). "w"/"we" (256 px, 1 block/SM) lose everywhere.
DEFAULT_VARIANT = os.environ.get("TVE_VARIANT", "e")


def conv3x3(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None):
    kt = len(frames)
    n, c = weight.shape[0], weight.shape[1]
    if weight.shape[2] != kt or weight.shape[3:] != (3, 3):
        raise ValueError("TVE: weight %s does not match %d frames" % (tuple(weight.shape), kt))
    f0 = frames[0]
    _, c_in, z, hp, wp = f0.shape
    if c_in != c or not supported(c, n, kt):
        raise ValueError("TVE: unsupported conv C=%d N=%d KT=%d" % (c, n, kt))
    for f in frames:
        if f.shape != f0.shape or not _frame_view_ok(f) or f.device != f0.device:
            raise ValueError("TVE: frame view %s strides %s not NDHWC fp16" % (tuple(f.shape), f.stride()))
        if f.stride(2) != f0.stride(2):
            raise ValueError("TVE: frames must share the output-frame stride")
        if (hp * wp * c) >= 2 ** 31:
            raise ValueError("TVE: frame too large for 32-bit offsets")
    h, w = hp - 2, wp - 2
    m = h * w
    wcl = filter_cl if filter_cl is not None else weight.contiguous(memory_format=_CL)
    if (wcl.dtype != torch.float16 or wcl.device != f0.device or tuple(wcl.shape) != tuple(weight.shape)
            or not wcl.is_contiguous(memory_format=_CL)):
        raise ValueError("TVE: filter must be fp16 channels_last_3d on the frames' device")
    if out is None:
        out = torch.empty((1, n, z, h, w), dtype=torch.float16, device=f0.device, memory_format=_CL)
    if not (out.is_contiguous(memory_format=_CL) and out.shape == (1, n, z, h, w)):
        raise ValueError("TVE: out must be channels_last_3d (1, N, Z, H, W)")
    if residual is not None and not (residual.shape == out.shape and residual.is_contiguous(memory_format=_CL)
                                     and residual.dtype == torch.float16):
        raise ValueError("TVE: residual must match out")
    if bias is not None:
        bias = bias.to(torch.float16).contiguous()
    p = _Params()
    p.in0 = frames[0].data_ptr()
    p.in1 = frames[1].data_ptr() if kt > 1 else 0
    p.in2 = frames[2].data_ptr() if kt > 2 else 0
    p.w = wcl.data_ptr()
    p.bias = bias.data_ptr() if bias is not None else 0
    p.res = residual.data_ptr() if residual is not None else 0
    p.out = out.data_ptr()
    p.in_zstride = f0.stride(2)
    p.out_zstride = m * n
    if raster is None:
        raster = 1 if n * c * kt * 9 * 2 > RASTER_WEIGHT_BYTES else 0  # v3 (tap-inner K): 3x3x3 512ch 46 -> 61 TF
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, m, int(raster)
    fname, bm, nt = VARIANTS[DEFAULT_VARIANT if variant is None else variant]
    fn, _ = _function(fname)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    stream = torch.cuda.current_stream().cuda_stream
    gx, gy = (-(-m // bm), n // 128) if raster else (n // 128, -(-m // bm))
    _check(_lib.cuLaunchKernel(fn, gx, gy, z, nt, 1, 1, 0, ctypes.c_void_p(stream), args, None),
           "cuLaunchKernel")
    return out
