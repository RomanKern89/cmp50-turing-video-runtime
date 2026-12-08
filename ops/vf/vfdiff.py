#!/usr/bin/env python3
"""vfdiff.py A.mov B.mov - per-frame difference of two 2560x1440 yuv444p12le masters (CPU decode, nice).
Prints, for every differing frame: index, index mod 3 (0 = real SR frame, 1/2 = RIFE), differing samples,
max |diff| in 12-bit units, PSNR (peak 4095). Summary by mod-3 class."""
import subprocess
import sys

import numpy as np

W, H = 2560, 1440
FR = W * H * 3 * 2


def reader(p):
    return subprocess.Popen(["nice", "-n", "19", "ffmpeg", "-v", "error", "-threads", "4", "-i", p, "-map", "0:v:0",
                             "-f", "rawvideo", "-pix_fmt", "yuv444p12le", "-"], stdout=subprocess.PIPE)


def main():
    pa, pb = reader(sys.argv[1]), reader(sys.argv[2])
    i = 0
    cls = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    worst = []
    while True:
        a = pa.stdout.read(FR)
        b = pb.stdout.read(FR)
        if len(a) < FR or len(b) < FR:
            break
        x = np.frombuffer(a, np.uint16).astype(np.int32)
        y = np.frombuffer(b, np.uint16).astype(np.int32)
        d = np.abs(x - y)
        nd = int((d > 0).sum())
        cls[i % 3][0] += 1
        if nd:
            cls[i % 3][1] += 1
            mse = float((d.astype(np.float64) ** 2).mean())
            psnr = 10 * np.log10(4095.0 ** 2 / mse)
            hist = np.bincount(np.minimum(d[d > 0], 9))[1:]
            print("frame %3d mod3=%d diff_samples=%d (%.4f%%) max=%d psnr=%.1f dB |d| 1..9+: %s"
                  % (i, i % 3, nd, 100.0 * nd / d.size, int(d.max()), psnr, hist.tolist()), flush=True)
            worst.append(psnr)
        i += 1
    print("frames %d; differing by class (mod3: total, differing): %s; min psnr %s"
          % (i, cls, ("%.1f" % min(worst)) if worst else "-"))


main()
