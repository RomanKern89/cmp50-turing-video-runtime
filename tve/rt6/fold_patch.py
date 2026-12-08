"""RT6 / V2: install the folded Upsample3D into ComfyUI's SeedVR2 VAE, env-gated (CMP50_TVE_UPFOLD=1); without the
variable vae.py behaves exactly as before (one `is not None` test per upsampler call).
usage (root): fold_patch.py [--root DIR] [--src DIR] [--check]
              fold_patch.py --in FILE --out FILE        (text transform only: no runtime copy, no backup)
  vae.py: a loader before `class Upsample3D` and one early exit at the top of Upsample3D.frames and Upsample3D.run.
          Independent of tve_patch.py (k1v1 zone, not edited): it touches none of its anchors and works on a vae.py with
          or without the TVE base/V1 patch.
  runtime files copied next to vae.py (comfy/ldm/seedvr/):
    tve_upfold.py        <- SRC/tve_upfold.py   (the folded run/frames, composite cache, ring in CausalMemoryCache)
    tve_upfold_math.py   <- SRC/up_fold.py      (fold math)
    tve6_rt.py, tve_conv_v6.cubin <- SRC/tve6.py, SRC/tve_conv_v6.cubin   (only if present: the GPU up kernel;
                                                                         without them the torch path runs)
  --root  ComfyUI tree (default /opt/ai/ComfyUI-dev: the dev instance; prod only by the main agent's decision)
  --src   directory with the runtime files (default /home/lmserver/rt6)
Backup: vae.py.bak-upfold-<stamp>; every edit is an exact unique replacement (refuses otherwise); result must parse.
env at run time: CMP50_TVE_UPFOLD=1 on; CMP50_TVE_UPFOLD_ROUND=sum|rn; CMP50_TVE_UPFOLD_KERNEL=0 torch path;
CMP50_TVE_UPFOLD_CACHE=DIR composite cache on disk.
"""
import ast
import hashlib
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 >= len(sys.argv):
            sys.exit("%s needs a value" % name)
        return sys.argv[i + 1]
    return default


MARK = "CMP50 TVE UPFOLD"
LOADER = '''# ---- CMP50 TVE UPFOLD (RT6/V2) - env-gated: CMP50_TVE_UPFOLD=1 -------------------------------------------------
# The upsamplers as one folded low-res convolution per output phase (tve_upfold.py, proof: tve/rt6/fold_test.py).
_TVE_UPFOLD = None
if __import__("os").environ.get("CMP50_TVE_UPFOLD") == "1":
    from comfy.ldm.seedvr import tve_upfold as _TVE_UPFOLD
    __import__("logging").warning("CMP50 TVE UPFOLD on: %s round=%s kernel=%s", _TVE_UPFOLD.VERSION,
                                  _TVE_UPFOLD.ROUND, _TVE_UPFOLD.USE_KERNEL)


class Upsample3D(nn.Module):'''

EDITS = [
    ("\nclass Upsample3D(nn.Module):", "\n" + LOADER),
    ('''        x = source.pop()
        b, c, _, h, w = x.shape
        sr = self.spatial_ratio
        phases = [0] if self.temporal_up and memory_state != MemoryState.ACTIVE else range(self.temporal_ratio)''',
     '''        if _TVE_UPFOLD is not None:   # CMP50 TVE UPFOLD
            yield from _TVE_UPFOLD.frames(self, source, memory_state, memory_cache)
            return
        x = source.pop()
        b, c, _, h, w = x.shape
        sr = self.spatial_ratio
        phases = [0] if self.temporal_up and memory_state != MemoryState.ACTIVE else range(self.temporal_ratio)'''),
    ('''        sr, tr = self.spatial_ratio, self.temporal_ratio
        drop_head = self.temporal_up and memory_state != MemoryState.ACTIVE
        x = source[0]''',
     '''        if _TVE_UPFOLD is not None:   # CMP50 TVE UPFOLD
            return _TVE_UPFOLD.run(self, source, memory_state, memory_cache)
        sr, tr = self.spatial_ratio, self.temporal_ratio
        drop_head = self.temporal_up and memory_state != MemoryState.ACTIVE
        x = source[0]'''),
]


def transform(s):
    """(new text, applied?)."""
    if MARK in s:
        return s, False
    for old, new in EDITS:
        c = s.count(old)
        if c != 1:
            sys.exit("UPFOLD anchor found %d times: %r" % (c, old[:80]))
        s = s.replace(old, new)
    if s.count(MARK) != 4:
        sys.exit("UPFOLD marker count %d, expected 4" % s.count(MARK))
    ast.parse(s)
    return s, True


def sha(b):
    return hashlib.sha256(b).hexdigest()


if __name__ == "__main__":
    ROOT = _arg("--root", "/opt/ai/ComfyUI-dev")
    D = ROOT + "/comfy/ldm/seedvr"
    SRC = _arg("--src", "/home/lmserver/rt6")
    VAE = D + "/vae.py"
    IN, OUT = _arg("--in"), _arg("--out")
    if IN or OUT:
        if not (IN and OUT) or os.path.abspath(IN) == os.path.abspath(OUT):
            sys.exit("--in and --out go together and must differ")
        src = open(IN, "rb").read()
        s, done = transform(src.decode("utf-8"))
        tmp = OUT + ".tmp"
        open(tmp, "wb").write(s.encode("utf-8"))
        os.replace(tmp, OUT)
        print("TRANSFORM %s: %s -> %s  sha256 %s -> %s" % ("upfold" if done else "nothing", IN, OUT, sha(src),
                                                            sha(s.encode("utf-8"))))
        sys.exit(0)
    src = open(VAE, "rb").read()
    s, done = transform(src.decode("utf-8"))
    files = [("tve_upfold.py", "tve_upfold.py"), ("up_fold.py", "tve_upfold_math.py")]
    files += [(a, b) for a, b in (("tve6.py", "tve6_rt.py"), ("tve_conv_v6.cubin", "tve_conv_v6.cubin"))
              if os.path.exists(os.path.join(SRC, a))]
    missing = [a for a, _ in files if not os.path.exists(os.path.join(SRC, a))]
    if missing:
        sys.exit("missing runtime files in %s: %s" % (SRC, missing))
    if "--check" in sys.argv:
        print("CHECK_OK (dry run, nothing written): vae.py %s, sha256 %s -> %s; files %s" % (
            "would be patched" if done else "already patched", sha(src), sha(s.encode("utf-8")),
            ", ".join("%s->%s" % f for f in files)))
        sys.exit(0)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for a, b in files:
        dst = os.path.join(D, b)
        if os.path.exists(dst):
            shutil.copy2(dst, dst + ".bak-upfold-" + stamp)
        shutil.copy2(os.path.join(SRC, a), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    if done:
        shutil.copy2(VAE, VAE + ".bak-upfold-" + stamp)
        tmp = VAE + ".tmp"
        open(tmp, "wb").write(s.encode("utf-8"))
        os.replace(tmp, VAE)
    print("UPFOLD_INSTALLED vae.py %s sha256 %s -> %s; files %s" % (
        "patched" if done else "already patched", sha(src), sha(open(VAE, "rb").read()),
        ", ".join(b for _, b in files)))
