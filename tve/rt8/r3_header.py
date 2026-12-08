# -*- coding: utf-8 -*-
"""RT8: read-only summary of the safetensors header of the SeedVR2 7B int8 file (no tensor data read, no GPU).
Prints: metadata keys, quant metadata (per-layer formats), dtype/shape histogram, block-0 key list, linear layer
shapes with their quant format. Usage: python r3_header.py FILE"""
import json
import struct
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = sys.argv[1]
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
meta = hdr.pop("__metadata__", {}) or {}
print("header bytes", n, "tensors", len(hdr))
print("metadata keys:", sorted(meta.keys()))
qmeta = None
for k, v in meta.items():
    if "quant" in k.lower():
        try:
            qmeta = json.loads(v)
        except Exception:  # noqa: BLE001
            qmeta = v
        s = v if len(v) < 600 else v[:600] + "..."
        print("META", k, "=", s)
# dtype histogram + bytes
cnt = Counter()
byt = Counter()
for k, v in hdr.items():
    cnt[v["dtype"]] += 1
    a, b = v["data_offsets"]
    byt[v["dtype"]] += b - a
for d in cnt:
    print("dtype %-6s tensors %5d  bytes %.3f GB" % (d, cnt[d], byt[d] / 1e9))
# keys of block 0 and block 35
for blk in ("blocks.0.", "blocks.20.", "blocks.35."):
    ks = sorted(k for k in hdr if k.startswith(blk) or (".%s" % blk) in k)
    print("== keys", blk, len(ks))
    for k in ks:
        v = hdr[k]
        print("  %-60s %-5s %s" % (k, v["dtype"], v["shape"]))
# non-block keys
print("== non-block keys")
for k in sorted(hdr):
    if "blocks." not in k:
        print("  %-60s %-5s %s" % (k, hdr[k]["dtype"], hdr[k]["shape"]))
# comfy_quant per-layer markers (tensor keys ending in .comfy_quant are uint8 json blobs) -> read them
cq = [k for k in hdr if k.endswith("comfy_quant")]
print("comfy_quant tensors:", len(cq))
fmt = Counter()
if cq:
    with open(path, "rb") as f:
        for k in cq:
            a, b = hdr[k]["data_offsets"]
            f.seek(8 + n + a)
            raw = f.read(b - a)
            try:
                j = json.loads(bytes(raw).decode("utf-8"))
            except Exception:  # noqa: BLE001
                j = {"raw": raw[:80].hex()}
            fmt[json.dumps(j, sort_keys=True)] += 1
    for k, v in fmt.most_common():
        print("  format %5d x %s" % (v, k))
# int8 weights: shape histogram (per block type)
shp = Counter()
for k, v in hdr.items():
    if v["dtype"] == "I8" and k.endswith(".weight"):
        base = k.split("blocks.")[-1]
        base = ".".join(base.split(".")[1:]) if k.startswith("blocks.") or "blocks." in k else k
        shp[(base, tuple(v["shape"]))] += 1
print("== int8 weight kinds (name without block index, shape, count)")
for (b, s), c in sorted(shp.items()):
    print("  %-40s %-16s x%d" % (b, s, c))
print("HEADER_DONE")
