#!/usr/bin/python3
"""vfcard.py - per-card V/F setter (NVML by UUID, read-back verified). Run as root.
  vfcard.py get UUID                -> "UUID core <c> mem <m> sm <MHz>"
  vfcard.py set UUID CAP CORE       -> lock range 210..CAP and core offset CORE on THIS card only; mem offset untouched
Limits (refuse otherwise): CAP 1500..2100, CORE 0..300.
"""
import ctypes
import sys

nv = ctypes.CDLL("libnvidia-ml.so.1")
nv.nvmlErrorString.restype = ctypes.c_char_p


def chk(rc, what):
    if rc != 0:
        raise SystemExit("%s: rc=%d %s" % (what, rc, nv.nvmlErrorString(rc).decode()))


def offs(h):
    c, m = ctypes.c_int(), ctypes.c_int()
    chk(nv.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(c)), "getGpc")
    chk(nv.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(m)), "getMem")
    return c.value, m.value


def main():
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("get", "set") or (a[0] == "set" and len(a) != 4):
        print(__doc__)
        return 2
    chk(nv.nvmlInit_v2(), "init")
    try:
        h = ctypes.c_void_p()
        chk(nv.nvmlDeviceGetHandleByUUID(a[1].encode(), ctypes.byref(h)), "handleByUUID(%s)" % a[1])
        if a[0] == "set":
            cap, core = int(a[2]), int(a[3])
            if not (1500 <= cap <= 2100 and 0 <= core <= 300):
                print("REFUSED out of limits", a)
                return 2
            mem = offs(h)[1]
            chk(nv.nvmlDeviceSetGpuLockedClocks(h, ctypes.c_uint(210), ctypes.c_uint(cap)), "lock")
            chk(nv.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(core)), "setGpc")
            got = offs(h)
            if got != (core, mem):
                raise SystemExit("read-back %s want %s" % (got, (core, mem)))
        sm = ctypes.c_uint()
        nv.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(sm))
        c, m = offs(h)
        print("%s core %d mem %d sm %d" % (a[1], c, m, sm.value))
    finally:
        nv.nvmlShutdown()
    return 0


sys.exit(main())
