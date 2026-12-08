"""RT6: pull the decoder's upsampler weights (and the whole decoder's conv shapes) out of the SeedVR2 VAE file, CPU only.
usage: extract_up.py SRC.safetensors OUT_DIR
  OUT_DIR/up_weights.safetensors  decoder.up_blocks.{0,1,2}.upsamplers.0.* (fp16 as stored)
  OUT_DIR/decoder_convs.txt       every decoder/encoder conv weight: name, shape, dtype (for the FLOP table)
Reads the file lazily (safe_open), never touches a GPU.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
keep = {}
lines = []
with safe_open(src, framework="pt", device="cpu") as f:
    keys = sorted(f.keys())
    for k in keys:
        sl = f.get_slice(k)
        shape = tuple(sl.get_shape())
        if ("conv" in k or "upsamplers" in k) and k.endswith("weight") or k.endswith("bias") and "upsamplers" in k:
            lines.append("%s %s %s" % (k, shape, sl.get_dtype()))
        if k.startswith("decoder.up_blocks.") and ".upsamplers.0." in k:
            keep[k] = f.get_tensor(k).contiguous()
print("keys total", len(keys))
for k, v in sorted(keep.items()):
    print("KEEP", k, tuple(v.shape), v.dtype)
save_file(keep, os.path.join(out, "up_weights.safetensors"))
with open(os.path.join(out, "decoder_convs.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("convs listed", len(lines))
print("EXTRACT_DONE")
