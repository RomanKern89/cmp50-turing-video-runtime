"""RT4 copy bandwidth on the card of the GPU window (CUDA_VISIBLE_DEVICES set by gpuwin.sh): pinned vs pageable.

usage: rt3_bw.py OUT.json [CODE_DIR]
Measures (256 MB, median of 5): D2H into pinned, D2H into pageable, H2D from pinned, H2D from pageable, and the RT3
PinnedStager path (D2H through 64 MB pinned slots into a pageable destination, CPU copy in the caller) - the path the
lanczos node uses. Bytes are checked after each pattern. ~1 GB of host RAM, 512 MB of VRAM, < 30 s.
"""
import json
import os
import statistics
import sys
import time

import torch

OUT = sys.argv[1]
CODE = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import rt3_core as C  # noqa: E402

assert torch.cuda.is_available(), "no CUDA device (run inside the GPU window)"
dev = torch.device("cuda", 0)
NB = 256 << 20
src = torch.randint(-32768, 32767, (NB // 2,), dtype=torch.int16, device=dev)
pin = torch.empty(NB // 2, dtype=torch.int16, pin_memory=True)
pag = torch.empty(NB // 2, dtype=torch.int16)
pag.fill_(0)   # touch the pages: first-touch faults are not the copy
back = torch.empty(NB // 2, dtype=torch.int16, device=dev)
ref = src.cpu()


def timed(fn, reps=5):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    return NB / statistics.median(ts) / 1e9


res = {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "bytes": NB,
       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
res["d2h_pinned_gbs"] = timed(lambda: pin.copy_(src, non_blocking=True))
res["d2h_pinned_ok"] = bool(torch.equal(pin, ref))
res["d2h_pageable_gbs"] = timed(lambda: pag.copy_(src))
res["d2h_pageable_ok"] = bool(torch.equal(pag, ref))
res["h2d_pinned_gbs"] = timed(lambda: back.copy_(pin, non_blocking=True))
res["h2d_pinned_ok"] = bool(torch.equal(back, src))
back.zero_()
res["h2d_pageable_gbs"] = timed(lambda: back.copy_(pag))
res["h2d_pageable_ok"] = bool(torch.equal(back, src))
pag.zero_()
st = C.PinnedStager(dev, slot_bytes=64 << 20, slots=3)
step = (32 << 20) // 2


def stager():
    for i in range(0, src.numel(), step):
        st.put(pag[i:i + step], src[i:i + step])
    st.flush()


stager()   # allocates the pinned slots once
res["stager_pageable_gbs"] = timed(stager)
res["stager_pageable_ok"] = bool(torch.equal(pag, ref))
st.close()
res["pinned_over_pageable_d2h"] = res["d2h_pinned_gbs"] / res["d2h_pageable_gbs"]
json.dump(res, open(OUT, "w"), indent=1)
print(" ".join("%s=%s" % (k, ("%.3f" % v) if isinstance(v, float) else v) for k, v in res.items()))
