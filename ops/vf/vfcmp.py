#!/usr/bin/python3
"""vfcmp.py A.mov B.mov [LABEL] - decode both masters (ffmpeg framemd5 on the native decoded frames, CPU, nice 19)
and compare frame by frame. Prints "VFCMP LABEL match K/N (A n=.., B n=..) first_diff=I"; exit 0 only if N>0,
both frame counts equal and every frame hash is equal."""
import subprocess
import sys


def hashes(p):
    out = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-threads", "4", "-i", p, "-map", "0:v:0",
                          "-f", "framemd5", "-"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("ffmpeg failed on %s: %s" % (p, out.stderr[-400:]))
    hs = []
    for ln in out.stdout.splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = [x.strip() for x in ln.split(",")]
        hs.append((parts[3], parts[4], parts[5]))  # pts, size, md5 (dts dropped)
    return hs


def main():
    a, b = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else "cmp"
    ha, hb = hashes(a), hashes(b)
    n = min(len(ha), len(hb))
    match = sum(1 for i in range(n) if ha[i] == hb[i])
    first = next((i for i in range(n) if ha[i] != hb[i]), -1)
    print("VFCMP %s match %d/%d (A n=%d, B n=%d) first_diff=%d" % (label, match, n, len(ha), len(hb), first), flush=True)
    return 0 if (n > 0 and len(ha) == len(hb) and match == n) else 1


sys.exit(main())
