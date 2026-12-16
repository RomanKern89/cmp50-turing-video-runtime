"""Negative-control mutant: an RT3-patched vae.py (or the block) WITHOUT the inference-mode propagation in the stager's
worker thread (= the 20:25Z gate failure). usage: mk_mutant_noim.py IN.py OUT.py"""
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
b = open(src, "rb").read()
old = b"            with _rt3_torch.inference_mode(im):   # the caller's mode: dst may be an inference tensor\n"
new = b"            if True:   # MUTANT: no inference-mode propagation (negative control)\n"
assert b.count(old) == 1, "propagation line found %d times in %s" % (b.count(old), src)
tmp = dst + ".tmp"
open(tmp, "wb").write(b.replace(old, new))
os.replace(tmp, dst)
print("mutant %s -> %s (propagation line replaced)" % (src, dst))
