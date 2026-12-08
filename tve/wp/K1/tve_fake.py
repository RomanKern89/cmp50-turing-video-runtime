"""Fake CUDA driver for tve_bench5.py --cpu-dry (harness test, NOT a kernel test): the runtimes' host code runs as in
production (argument checks, K-2 cache, family / cubin choice, ctypes parameter block), and the "launch" computes the
convolution on the CPU from the raw pointers in the parameter block, reading the filter in the layout the chosen family
reads (tve5_*: K-2 table, tve5c_* and v4 tve_*: channels_last_3d). The kswap cubin is imitated by a 2^-9 relative
change of the result, so the gate's negative-control logic is exercised. Variants and rasters do not change the math.
"""
import contextlib
import ctypes
import os
import types

import numpy as np

STREAM = types.SimpleNamespace(cuda_stream=0)
CALLS = {}


def _arr(ptr, n):
    """n fp16 elements at host address ptr, as a numpy float16 view (no copy)"""
    return np.ctypeslib.as_array((ctypes.c_uint16 * n).from_address(ptr)).view(np.float16)


def _kernel(name, cubin, p, nz):
    k2 = name.startswith("tve5_")
    H, W, Wp, C, N, KT, M = p.H, p.W, p.Wp, p.C, p.N, p.KT, p.M
    hp = H + 2
    ins = [p.in0, p.in1, p.in2][:KT]
    w = _arr(p.w, N * KT * 9 * C).astype(np.float32)
    if k2:
        w = w.reshape(N, KT, C // 32, 9, 32).transpose(0, 1, 3, 2, 4).reshape(N, KT, 9, C)
    else:
        w = w.reshape(N, KT, 9, C)
    for z in range(nz):
        acc = np.zeros((M, N), np.float32)
        for f in range(KT):
            fr = _arr(ins[f] + 2 * z * p.in_zstride, hp * Wp * C).astype(np.float32).reshape(hp, Wp, C)
            for t9 in range(9):
                dy, dx = divmod(t9, 3)
                acc += fr[dy:dy + H, dx:dx + W, :].reshape(M, C) @ w[:, f, t9, :].T
        if p.bias:
            acc += _arr(p.bias, N).astype(np.float32)
        if p.res:
            acc += _arr(p.res + 2 * z * p.out_zstride, M * N).astype(np.float32).reshape(M, N)
        if "kswap" in cubin:
            acc *= 1.0 + 2.0 ** -9
        _arr(p.out + 2 * z * p.out_zstride, M * N).reshape(M, N)[:] = acc.astype(np.float16)


def install(v4, v5, torch):
    class Lib:
        @staticmethod
        def cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, sh, stream, args, extra):
            p = ctypes.cast(args[0], ctypes.POINTER(v5._Params)).contents
            CALLS[fn] = CALLS.get(fn, 0) + 1
            _kernel(fn[0], fn[1], p, gz)
            return 0

        @staticmethod
        def cuGetErrorName(rc, ref):
            return 0

    class FakeCuda:
        @staticmethod
        def device(d):
            return contextlib.nullcontext()

        @staticmethod
        def current_stream(d=None):
            return STREAM

        @staticmethod
        def init():
            return None

    class TorchProxy:
        cuda = FakeCuda()

        def __getattr__(self, k):
            return getattr(torch, k)

    def view_ok(t):
        b, c, z, hp, wp = t.shape
        st = t.stride()
        return b == 1 and st[1] == 1 and st[4] == c and st[3] == wp * c and t.dtype == torch.float16

    def fn5(name, device, cubin=None):
        base = os.path.basename(cubin or v5._CUBIN)
        if not name.startswith("tve5") or base == "tve_conv.cubin":
            raise RuntimeError("TVE cuModuleGetFunction %s failed: 500 b'CUDA_ERROR_NOT_FOUND' (fake)" % name)
        return (name, base)

    def fn4(name="tve_conv3x3", cubin=None):
        return (name, "tve_conv.cubin"), None

    for m, fn in ((v4, fn4), (v5, fn5)):
        m.torch = TorchProxy()
        m._frame_view_ok = view_ok
        m._function = fn
        m._lib = Lib()
