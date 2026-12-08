import json, struct, sys, glob, collections
p = sys.argv[1]
with open(p, "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(n))
rows = []
for k, v in hdr.items():
    if k == "__metadata__":
        continue
    s = v["shape"]
    if len(s) == 5 and s[3:] == [3, 3]:
        rows.append((k, s))
print("file", p, "tensors", len(hdr) - 1, "3x3 conv weights", len(rows))
for part in ("encoder", "decoder"):
    sel = [(k, s) for k, s in rows if k.startswith(part + ".")]
    cnt = collections.Counter((s[1], s[0], s[2]) for k, s in sel)
    print(part, len(sel), "convs; (C_in, N_out, KT): count ->", dict(sorted(cnt.items())))
    for k, s in sel:
        print("  ", k, s)
