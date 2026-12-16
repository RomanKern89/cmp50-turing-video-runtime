"""TVE v6 runtime (RT6): loads tve_conv_v6.cubin through the CUDA Driver API into the running torch process and launches
it on torch's current stream of the frames' device (same mechanism as tve.py v5; own copy so that changes to tve.py in
the k1v1 zone do not move this one). On Windows (local sm_86 correctness checks only) the driver is nvcuda.dll.

conv3x3h(frames, table, bias=None, residual=None, out=None, raster=None, variant="e", cubin=None)
    K-3 halo-tile conv (tve6h_*): the v5 conv with the K-2 table, expected bit-identical to tve.conv3x3(...,
    filter_k2=table, variant=same) - see tve_conv_v6.cu.
    frames  list of KT (1, C, Z, Hp, Wp) channels_last_3d fp16 views (pre-padded), one device, one frame stride
    table   (N, KT, C/32, 9, 32) contiguous fp16 (table_from(weight))
    returns (1, N, Z, Hp-2, Wp-2) fp16 channels_last_3d
up_conv(frames, table, btab, out, cubin=None)
    folded Upsample3D output frame (tve6u_up2x): frames = G (1..3) padded low-res (1, C, 1, h+2, w+2) channels_last_3d
    fp16 views, table (4, N, G, C/32, 2, 2, 32) contiguous fp16 (phase, n, frame, slice, ty, tx, c), btab (4, 4, N)
    contiguous fp32 (phase, border class edge_row*2 + edge_col, n), out (1, N, 1, 2h, 2w) fp16 with channels_last_3d
    strides (a frame of a larger buffer is fine). Written in place, returns out.
Both raise ValueError for anything the kernel cannot take (callers fall back). Lifetime of temporaries: as tve.py (the
launch is asynchronous; freed blocks are reused on the same stream only).
"""
import ctypes
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.environ.get("TVE6_CUBIN") or os.path.join(_HERE, "tve_conv_v6.cubin")
_CL = torch.channels_last_3d
_lib = None
_fn = {}
TH, TW = 8, 16


class _Params(ctypes.Structure):
    _fields_ = [("in0", ctypes.c_void_p), ("in1", ctypes.c_void_p), ("in2", ctypes.c_void_p),
                ("w", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("res", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("in_zstride", ctypes.c_longlong), ("out_zstride", ctypes.c_longlong),
                ("H", ctypes.c_int), ("W", ctypes.c_int), ("Wp", ctypes.c_int), ("C", ctypes.c_int),
                ("N", ctypes.c_int), ("KT", ctypes.c_int), ("M", ctypes.c_int), ("raster", ctypes.c_int),
                ("btab", ctypes.c_void_p), ("tiles_x", ctypes.c_int), ("pad_", ctypes.c_int)]


assert ctypes.sizeof(_Params) == 120


def _driver():
    global _lib
    if _lib is None:
        lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        vp, u = ctypes.c_void_p, ctypes.c_uint
        lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorName.restype = ctypes.c_int
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [vp, u, u, u, u, u, u, u, vp, vp, vp]
        lib.cuLaunchKernel.restype = ctypes.c_int
        _lib = lib
    return _lib


def _check(rc, what):
    if rc != 0:
        name = ctypes.c_char_p()
        _lib.cuGetErrorName(rc, ctypes.byref(name))
        raise RuntimeError("TVE6 %s failed: %d %s" % (what, rc, name.value))


def _function(name, device, cubin=None):
    path = os.path.abspath(cubin or _CUBIN)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, path, name)
    hit = _fn.get(key)
    if hit is not None:
        return hit[0]
    lib = _driver()
    torch.cuda.init()
    with torch.cuda.device(idx):
        torch.zeros(1, device=torch.device("cuda", idx))
        with open(path, "rb") as fh:
            data = fh.read()
        mod = ctypes.c_void_p()
        _check(lib.cuModuleLoadData(ctypes.byref(mod), data), "cuModuleLoadData %s" % path)
        fn = ctypes.c_void_p()
        _check(lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction %s" % name)
    _fn[key] = (fn, mod, data)
    return fn


def _frame_view_ok(t):
    b, c, z, hp, wp = t.shape
    st = t.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == wp * c and t.dtype == torch.float16 and t.is_cuda


def _check_aligned(named, align=16):
    for name, t in named:
        if t.data_ptr() % align:
            raise ValueError("TVE6: %s pointer not %d-byte aligned (data_ptr %% %d = %d)"
                             % (name, align, align, t.data_ptr() % align))


def table_from(src):
    """(N, C, KT, 3, 3) -> K-walk table (N, KT, C/32, 9, 32) contiguous (= tve.table_from)."""
    n, c, kt = src.shape[0], src.shape[1], src.shape[2]
    return src.permute(0, 2, 3, 4, 1).reshape(n, kt, 9, c // 32, 32).permute(0, 1, 3, 2, 4).contiguous()


def _frames_ok(frames, what):
    f0 = frames[0]
    dev = f0.device
    for f in frames:
        if f.shape != f0.shape or not _frame_view_ok(f) or f.device != dev:
            raise ValueError("TVE6 %s: frame view %s strides %s not NDHWC fp16" % (what, tuple(f.shape), f.stride()))
        if f.stride(2) != f0.stride(2):
            raise ValueError("TVE6 %s: frames must share the output-frame stride" % what)
    _, c, z, hp, wp = f0.shape
    if hp * wp * c >= 2 ** 31:
        raise ValueError("TVE6 %s: frame too large for 32-bit offsets" % what)
    return dev, c, z, hp, wp


RASTER_WEIGHT_BYTES = 3 * 1024 * 1024
VARIANTS = {"": "tve6h_conv3x3", "e": "tve6h_conv3x3_e"}


def conv3x3h(frames, table, bias=None, residual=None, out=None, raster=None, variant="e", cubin=None):
    kt = len(frames)
    dev, c, z, hp, wp = _frames_ok(frames, "conv3x3h")
    n = table.shape[0]
    if not (1 <= kt <= 3 and c % 32 == 0 and n % 128 == 0):
        raise ValueError("TVE6: unsupported conv C=%d N=%d KT=%d" % (c, n, kt))
    if (table.dtype != torch.float16 or table.device != dev or tuple(table.shape) != (n, kt, c // 32, 9, 32)
            or not table.is_contiguous()):
        raise ValueError("TVE6: table must be a contiguous fp16 (N, KT, C/32, 9, 32) tensor on the frames' device")
    if z > 1 and frames[0].stride(2) % 8:
        raise ValueError("TVE6: output-frame stride is not a multiple of 16 bytes")
    h, w = hp - 2, wp - 2
    m = h * w
    if raster is None:
        raster = 1 if n * c * kt * 9 * 2 > RASTER_WEIGHT_BYTES else 0
    if out is None:
        out = torch.empty((1, n, z, h, w), dtype=torch.float16, device=dev, memory_format=_CL)
    if not (out.is_contiguous(memory_format=_CL) and out.shape == (1, n, z, h, w) and out.dtype == torch.float16
            and out.device == dev):
        raise ValueError("TVE6: out must be fp16 channels_last_3d (1, N, Z, H, W) on the frames' device")
    if residual is not None and not (residual.shape == out.shape and residual.is_contiguous(memory_format=_CL)
                                     and residual.dtype == torch.float16 and residual.device == dev):
        raise ValueError("TVE6: residual must match out")
    if bias is not None:
        bias = bias.to(torch.float16).contiguous()
        if bias.device != dev or bias.numel() != n:
            raise ValueError("TVE6: bias must have N=%d elements on the frames' device" % n)
        _check_aligned((("bias", bias),), 4)
    _check_aligned([("frame%d" % i, f) for i, f in enumerate(frames)] + [("table", table), ("out", out)]
                   + ([("residual", residual)] if residual is not None else []))
    tiles_x, tiles_y = -(-w // TW), -(-h // TH)
    p = _Params()
    p.in0 = frames[0].data_ptr()
    p.in1 = frames[1].data_ptr() if kt > 1 else 0
    p.in2 = frames[2].data_ptr() if kt > 2 else 0
    p.w = table.data_ptr()
    p.bias = bias.data_ptr() if bias is not None else 0
    p.res = residual.data_ptr() if residual is not None else 0
    p.out = out.data_ptr()
    p.in_zstride = frames[0].stride(2)
    p.out_zstride = m * n
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, kt, m, int(raster)
    p.btab = 0
    p.tiles_x = tiles_x
    fn = _function(VARIANTS[variant], dev, cubin)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    tiles = tiles_x * tiles_y
    gx, gy = (tiles, n // 128) if raster else (n // 128, tiles)
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(_lib.cuLaunchKernel(fn, gx, gy, z, 128, 1, 1, 0, stream, args, None), "cuLaunchKernel")
    return out


def up_conv(frames, table, btab, out, cubin=None):
    g = len(frames)
    dev, c, z, hp, wp = _frames_ok(frames, "up_conv")
    if z != 1:
        raise ValueError("TVE6 up_conv: one low-res frame per view")
    h, w = hp - 2, wp - 2
    n = table.shape[1]
    if not (1 <= g <= 3 and c % 32 == 0 and n % 128 == 0):
        raise ValueError("TVE6: unsupported up conv C=%d N=%d G=%d" % (c, n, g))
    if (table.dtype != torch.float16 or table.device != dev or tuple(table.shape) != (4, n, g, c // 32, 2, 2, 32)
            or not table.is_contiguous()):
        raise ValueError("TVE6: up table must be contiguous fp16 (4, N, G, C/32, 2, 2, 32) on the frames' device")
    if btab.dtype != torch.float32 or btab.device != dev or tuple(btab.shape) != (4, 4, n) or not btab.is_contiguous():
        raise ValueError("TVE6: btab must be contiguous fp32 (4, 4, N) on the frames' device")
    st = out.stride()
    if not (out.dtype == torch.float16 and out.device == dev and tuple(out.shape) == (1, n, 1, 2 * h, 2 * w)
            and st[1] == 1 and st[4] == n and st[3] == 2 * w * n):
        raise ValueError("TVE6: out must be an fp16 (1, N, 1, 2h, 2w) channels_last_3d frame")
    if 4 * h * w * n >= 2 ** 31:
        raise ValueError("TVE6: output frame too large for 32-bit pixel offsets")
    _check_aligned([("frame%d" % i, f) for i, f in enumerate(frames)] + [("table", table), ("btab", btab),
                                                                          ("out", out)])
    tiles_x, tiles_y = -(-w // TW), -(-h // TH)
    p = _Params()
    p.in0 = frames[0].data_ptr()
    p.in1 = frames[1].data_ptr() if g > 1 else 0
    p.in2 = frames[2].data_ptr() if g > 2 else 0
    p.w = table.data_ptr()
    p.bias = 0
    p.res = 0
    p.out = out.data_ptr()
    p.in_zstride = 0
    p.out_zstride = 0
    p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M, p.raster = h, w, wp, c, n, g, h * w, 0
    p.btab = btab.data_ptr()
    p.tiles_x = tiles_x
    fn = _function("tve6u_up2x", dev, cubin)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(p), ctypes.c_void_p))
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(_lib.cuLaunchKernel(fn, 4 * (n // 128), tiles_x * tiles_y, 1, 128, 1, 1, 0, stream, args, None),
               "cuLaunchKernel")
    return out
