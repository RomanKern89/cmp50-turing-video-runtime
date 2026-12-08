"""RT3: encode a gate raw master (uint16, S2/RT3 raw format) exactly like the prod graph's CreateVideo + SaveVideo(prores)
and compare it packet by packet with a reference ProRes file (the prod SR master). CPU only: run OUTSIDE GPU windows.

usage:
  rt3_master_cmp.py --gate GATE_DIR --variant rt3|stock [--root /opt/ai/ComfyUI] [--keep]
      raw = <run_<variant>.json raw_base>_<variant>.json, reference = /data/ep01/sr4k/<shot>/sr.mov; compared only when
      its win.json "src" equals the gate window and its chunk law equals the gate's (else SKIP, never PASS).
  rt3_master_cmp.py --raw RAW_JSON --ref REF.mov --out OUT.json [--root R] [--keep] [--encode-only]
Frame source = S2's rule: frame i = (u + 0.5) / 65535 as float32, which SaveVideo's (f * 65535).clamp(0, 65535) ->
uint16 maps back to u for every u (checked for all 65536 values before encoding). The encode imports comfy_api from
--root read-only (same code path as SaveVideo). Packets are compared by md5 of the payload; stream geometry too.
Note: ProRes 4444 is 12-bit, so a raw difference below one 12-bit step may not reach the packets - the raw comparison of
the full gate is the strict check, this one ties the RT3 output to the real prod artifact.
Prints "RT3_MASTER PASS|FAIL|SKIP ..." last; writes OUT.json (default <gate>/master_<variant>.json).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from fractions import Fraction

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class RawFrames:
    """Lazy frame sequence (as S2's prores_async.RawFrames): frame i = (u + 0.5) / 65535 (float32)."""

    def __init__(self, path, n, h, w):
        import numpy as np
        self._np = np
        self._mm = np.memmap(path, dtype="<u2", mode="r", shape=(n, h, w, 3))
        self.shape = (n, h, w, 3)
        self.ndim = 4
        self.served = 0

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        import torch
        for i in range(self.shape[0]):
            u = torch.from_numpy(self._np.asarray(self._mm[i], dtype=self._np.float32))
            self.served += 1
            yield (u + 0.5) / 65535


def roundtrip_ok():
    import numpy as np
    import torch
    u = torch.arange(65536, dtype=torch.float32)
    f = (u + 0.5) / 65535
    back = (f.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
    return bool((back == np.arange(65536, dtype=np.uint16)).all())


def stock_save(frames, fps, out_part, metadata, root):
    """CreateVideo(images, fps) + SaveVideo(format=auto, codec=prores) of cmp50_video.add_master, from tree `root`."""
    if root not in sys.path:
        sys.path.insert(0, root)
    from comfy_api.latest import InputImpl, Types
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=None, frame_rate=Fraction(fps)),
                                          bit_depth=8, color_space="sRGB", chroma_subsampling=None)
    video.save_to(out_part, format=Types.VideoContainer("mov"), codec=Types.VideoCodec("prores"), metadata=metadata,
                  crf=None)


def packets(path):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        geo = {"codec": cc.name, "profile": getattr(cc, "profile", None), "pix_fmt": cc.pix_fmt, "width": cc.width,
               "height": cc.height, "time_base": str(s.time_base), "rate": str(s.average_rate)}
        md = [(p.pts, hashlib.md5(bytes(p)).hexdigest(), p.size) for p in c.demux(s) if p.size]
    return geo, md


def frame_diff(a, b, idx):
    """Decode frame idx of both files to rgb48 (same swscale path for both) -> max |d| and PSNR."""
    import av
    import numpy as np

    def get(p):
        with av.open(p) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i == idx:
                    return fr.to_ndarray(format="rgb48le")
        return None
    try:
        x, y = get(a), get(b)
    except Exception as e:  # noqa: BLE001
        return {"frame": idx, "note": "decode failed: %r" % (e,)}
    if x is None or y is None or x.shape != y.shape:
        return {"frame": idx, "note": "not decodable or shape differs"}
    d = x.astype(np.int64) - y.astype(np.int64)
    mse = float((d * d).mean())
    return {"frame": idx, "max_abs_rgb48": int(np.abs(d).max()), "differing_samples": int((d != 0).sum()),
            "psnr_db_rgb48": (float("inf") if mse == 0 else round(10 * float(np.log10(65535.0 ** 2 / mse)), 2))}


def compare(raw_json, ref, out_json, root, keep, extra=None, encode_only=False):
    side = json.load(open(raw_json))
    res = {"raw_json": raw_json, "raw": side["raw"], "ref": ref, "root": root, "frames": side["frames"],
           "fps": side["fps"], "utc0": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res.update(extra or {})
    res["roundtrip_all_u16"] = roundtrip_ok()
    if not res["roundtrip_all_u16"]:
        res["verdict"] = "FAIL"
        res["why"] = "(u + 0.5) / 65535 does not map back to u for every u16"
        return res
    if os.path.getsize(side["raw"]) != side["bytes"]:
        res["verdict"] = "FAIL"
        res["why"] = "raw size %d != %d" % (os.path.getsize(side["raw"]), side["bytes"])
        return res
    enc = os.path.splitext(side["raw"])[0] + ".enc.mov"
    part = enc + ".part"
    t0 = time.time()
    frames = RawFrames(side["raw"], side["frames"], side["height"], side["width"])
    stock_save(frames, float(side["fps"]), part, side.get("metadata"), root)
    os.replace(part, enc)
    res["encode_s"] = round(time.time() - t0, 2)
    res["frames_served"] = frames.served
    res["encoded"] = enc
    res["encoded_bytes"] = os.path.getsize(enc)
    if encode_only:
        res["verdict"] = "ENCODED"
        return res
    ge, pe = packets(enc)
    gr, pr = packets(ref)
    res["geo_enc"], res["geo_ref"] = ge, gr
    res["packets_enc"], res["packets_ref"] = len(pe), len(pr)
    neq = [i for i, (x, y) in enumerate(zip(pe, pr)) if x[1] != y[1]]
    res["packets_equal"] = len(pe) - len(neq) if len(pe) == len(pr) else sum(x[1] == y[1] for x, y in zip(pe, pr))
    res["first_differing"] = neq[:10]
    ok = ge == gr and len(pe) == len(pr) == side["frames"] and not neq
    if neq:
        res["diff_first"] = frame_diff(enc, ref, neq[0])
    res["verdict"] = "PASS" if ok else "FAIL"
    res["md5_enc"] = hashlib.md5("".join(x[1] for x in pe).encode()).hexdigest()
    res["md5_ref"] = hashlib.md5("".join(x[1] for x in pr).encode()).hexdigest()
    if not keep:
        os.remove(enc)
        res["encoded"] = None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate")
    ap.add_argument("--variant", choices=("rt3", "stock"))
    ap.add_argument("--raw")
    ap.add_argument("--ref")
    ap.add_argument("--out")
    ap.add_argument("--root", default="/opt/ai/ComfyUI")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    a = ap.parse_args()
    extra = {}
    if a.gate:
        run = json.load(open(os.path.join(a.gate, "run_%s.json" % a.variant)))
        raw_json = "%s_%s.json" % (run["raw_base"], a.variant)
        shot = run["shot"]
        ref = a.ref or "/data/ep01/sr4k/%s/sr.mov" % shot
        out = a.out or os.path.join(a.gate, "master_%s.json" % a.variant)
        extra = {"gate": a.gate, "variant": a.variant, "shot": shot, "window": run["window"], "chunk": run["chunk"]}
        wj = os.path.join(os.path.dirname(ref), "win.json")
        win = json.load(open(wj)) if os.path.exists(wj) else None
        extra["ref_win"] = win
        why = None
        if not os.path.exists(ref) or win is None:
            why = "no prod master %s or its win.json" % ref
        elif list(win.get("src", [])) != list(run["window"]):
            why = "prod window %s != gate window %s" % (win.get("src"), run["window"])
        elif win.get("chunks") and run["chunk"].get("frames_per_chunk") is not None and (
                win["chunks"].get("frames_per_chunk") != run["chunk"].get("frames_per_chunk")
                or win["chunks"].get("overlap") != run["chunk"].get("overlap")):
            why = "prod chunk %s != gate chunk %s" % (win.get("chunks"), run["chunk"])
        if why:
            res = dict(extra, verdict="SKIP", why=why)
            json.dump(res, open(out, "w"), indent=1)
            print("RT3_MASTER SKIP %s %s: %s" % (shot, a.variant, why))
            return 0
    else:
        if not (a.raw and a.ref and a.out):
            ap.error("--gate/--variant or --raw/--ref/--out")
        raw_json, ref, out = a.raw, a.ref, a.out
    res = compare(raw_json, ref, out, a.root, a.keep, extra, a.encode_only)
    json.dump(res, open(out, "w"), indent=1)
    print("RT3_MASTER %s %s %s: packets %s/%s equal (enc %s, ref %s), geometry %s, roundtrip %s, encode %.1fs%s" % (
        res["verdict"], res.get("shot", "-"), res.get("variant", "-"), res.get("packets_equal"), res.get("packets_ref"),
        res.get("packets_enc"), res.get("packets_ref"), res.get("geo_enc") == res.get("geo_ref"),
        res.get("roundtrip_all_u16"), res.get("encode_s", 0),
        (", first differing %s, %s" % (res["first_differing"][:4], res.get("diff_first"))) if res.get("first_differing") else
        ("" if res["verdict"] in ("PASS", "ENCODED") else ", " + str(res.get("why")))))
    return 0 if res["verdict"] in ("PASS", "ENCODED") else 1


if __name__ == "__main__":
    sys.exit(main())
