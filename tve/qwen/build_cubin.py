# -*- coding: utf-8 -*-
"""Сборка qwen_elem.cu (и gguf_dequant.cu: --src) библиотекой NVRTC, которая идёт вместе с torch: nvcc и установка CUDA не нужны.

  python build_cubin.py                 -> qwen_elem_sm75.cubin (для CMP 50HX)
  python build_cubin.py --arch sm_86 --out КАТАЛОГ/qwen_elem_sm86.cubin     (проверка на RTX 3070)
  python build_cubin.py --ptx --out КАТАЛОГ/qwen_elem_sm75.ptx              (PTX той же цели)
-fmad=false: слитное умножение-сложение только там, где оно написано в исходнике явно.
"""
import argparse
import ctypes as C
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def library():
    import torch
    root = os.path.dirname(torch.__file__)
    pats = [os.path.join(root, "lib", "nvrtc64_*.dll"), os.path.join(root, "lib", "libnvrtc*.so*"),
            os.path.join(os.path.dirname(root), "nvidia", "**", "libnvrtc.so*")]
    found = [p for pat in pats for p in sorted(glob.glob(pat, recursive=True)) if "builtins" not in p]
    if not found:
        raise SystemExit("рядом с torch нет NVRTC")
    return C.CDLL(found[0]), found[0]


def build(src, arch, ptx=False):
    lib, path = library()
    ver = (C.c_int(), C.c_int())
    lib.nvrtcVersion(C.byref(ver[0]), C.byref(ver[1]))
    lib.nvrtcGetErrorString.restype = C.c_char_p
    prog = C.c_void_p()

    def ok(rc, what):
        if rc:
            n = C.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value or 1)
            lib.nvrtcGetProgramLog(prog, log)
            raise SystemExit("%s: %s\n%s" % (what, lib.nvrtcGetErrorString(rc).decode(), log.value.decode(errors="replace")))
    ok(lib.nvrtcCreateProgram(C.byref(prog), src, b"kernel.cu", 0, None, None), "create")
    opts = [b"--gpu-architecture=" + arch.encode(), b"-fmad=false"]
    ok(lib.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*opts)), "compile")
    size, get = (lib.nvrtcGetPTXSize, lib.nvrtcGetPTX) if ptx else (lib.nvrtcGetCUBINSize, lib.nvrtcGetCUBIN)
    n = C.c_size_t()
    ok(size(prog, C.byref(n)), "size")
    buf = C.create_string_buffer(n.value)
    ok(get(prog, buf), "get")
    return buf.raw, "NVRTC %d.%d (%s)" % (ver[0].value, ver[1].value, os.path.basename(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_75")
    ap.add_argument("--ptx", action="store_true")
    ap.add_argument("--src", default=os.path.join(HERE, "qwen_elem.cu"))
    ap.add_argument("--out", default=os.path.join(HERE, "qwen_elem_sm75.cubin"))
    a = ap.parse_args()
    with open(a.src, "rb") as f:
        data, who = build(f.read(), a.arch, a.ptx)
    with open(a.out, "wb") as f:
        f.write(data)
    print("BUILD_OK %s %s %d bytes -> %s" % (who, a.arch, len(data), a.out))
