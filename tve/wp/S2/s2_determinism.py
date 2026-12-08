# -*- coding: utf-8 -*-
"""S2: is the STOCK ProRes encode (VideoFromComponents.save_to, the code SaveVideo runs) deterministic?
Same frames, separate processes, glibc MALLOC_PERTURB_ = 0 / 85 / 170 (fills fresh heap memory with a pattern).
If the output depends on the pattern, the encoder reads uninitialized memory.

  parent: python -B s2_determinism.py WORKDIR            (runs children, prints a table)
  child:  python -B s2_determinism.py --child W H N OUT  (encodes, prints packet md5 list as JSON)
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

sys.path.insert(0, "/opt/ai/ComfyUI")
SIZES = [(2560, 1440, 3), (1280, 720, 3), (640, 352, 3), (642, 362, 3), (2562, 1442, 2), (2560, 1442, 2)]
PERTURB = ["0", "85", "170"]


def frames(w, h, n):
    import torch
    g = torch.Generator().manual_seed(11)
    x = torch.rand(n, 3, h, w, generator=g)
    x[:, :, : h // 2, :] = torch.linspace(0, 1, w).view(1, 1, 1, w)
    return x.movedim(1, -1)


def churn(seed):
    """Dirty the heap: allocate blocks of random bytes of many sizes and free them (with MALLOC_MMAP_THRESHOLD_
    raised these come from the heap, so the next frame buffers of FFmpeg reuse non-zero memory)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    blocks = [rng.integers(0, 256, size=int(s), dtype=np.uint8) for s in rng.integers(100_000, 9_000_000, size=24)]
    del blocks


def child(w, h, n, out, reps=3):
    from fractions import Fraction
    import av
    from comfy_api.latest import InputImpl, Types
    x = frames(w, h, n)
    outs = []
    for r in range(reps):
        churn(r)
        v = InputImpl.VideoFromComponents(Types.VideoComponents(images=x, audio=None, frame_rate=Fraction(60.0)),
                                          bit_depth=8, color_space="sRGB", chroma_subsampling=None)
        o = out if r == 0 else out.replace(".mov", "_r%d.mov" % r)
        v.save_to(o, format=Types.VideoContainer("mov"), codec=Types.VideoCodec("prores"), metadata=None, crf=None)
        with av.open(o) as c:
            outs.append([hashlib.md5(bytes(p)).hexdigest()[:12] for p in c.demux(video=0) if p.size])
    print("MD5S " + json.dumps(outs), flush=True)


def diff_box(a, b):
    """Bounding box of differing decoded Y samples between two files (first differing frame)."""
    import av
    import numpy as np
    with av.open(a) as ca, av.open(b) as cb:
        for i, (fa, fb) in enumerate(zip(ca.decode(video=0), cb.decode(video=0))):
            pa, pb = fa.planes[0], fb.planes[0]
            ya = np.frombuffer(pa, np.uint16).reshape(pa.height, pa.line_size // 2)[:, :pa.width]
            yb = np.frombuffer(pb, np.uint16).reshape(pb.height, pb.line_size // 2)[:, :pb.width]
            d = ya.astype(np.int32) != yb.astype(np.int32)
            if d.any():
                ys, xs = np.nonzero(d)
                return {"frame": i, "x": [int(xs.min()), int(xs.max())], "y": [int(ys.min()), int(ys.max())],
                        "n_diff": int(d.sum()), "w": pa.width, "h": pa.height}
    return None


def main(work):
    os.makedirs(work, exist_ok=True)
    rows = []
    for w, h, n in SIZES:
        res, files = {}, {}
        for pt in PERTURB:
            out = os.path.join(work, "det_%dx%d_p%s.mov" % (w, h, pt))
            env = dict(os.environ, MALLOC_PERTURB_=pt, MALLOC_MMAP_THRESHOLD_="33554432")
            r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--child", str(w), str(h), str(n), out],
                               capture_output=True, text=True, env=env)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("MD5S ")]
            res[pt] = json.loads(line[0][5:]) if line else [["ERR rc=%d %s" % (r.returncode, r.stderr[-200:])]]
            for k, m in enumerate(res[pt]):
                files[(pt, k)] = out if k == 0 else out.replace(".mov", "_r%d.mov" % k)
        ref = res["0"][0]
        variants = {json.dumps(m) for pt in PERTURB for m in res[pt]}
        same = len(variants) == 1
        box = None
        if not same:
            other = next(key for key in files if res[key[0]][key[1]] != ref)
            box = diff_box(files[("0", 0)], files[other])
        row = {"size": "%dx%d" % (w, h), "mult16": w % 16 == 0 and h % 16 == 0, "frames": n,
               "encodes": sum(len(res[pt]) for pt in PERTURB), "distinct_outputs": len(variants),
               "identical": same, "md5_ref": ref, "diff_box": box}
        rows.append(row)
        print("DET " + json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(work, "determinism.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        main(sys.argv[1])
