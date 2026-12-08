"""RT3 patch over comfy/ldm/seedvr/vae.py (the output of tve/tve_patch.py, V1): tile blend on the card.

usage: rt3_patch.py --in FILE --out FILE [--block FILE]     text transform only (no runtime copy, no backup)
       rt3_patch.py --check FILE                            exit 0 when FILE carries the RT3 patch, 1 otherwise

The patch inserts tve/rt3/rt3_blend_block.py verbatim above tiled_vae(), adds the keyword arguments rt3=None and
rt3_out=None to tiled_vae / decode_tiled / encode_tiled, and a 9-line dispatch at the top of tiled_vae(). The stock
body of tiled_vae() is kept unchanged and still runs when RT3 is off (rt3=None and CMP50_RT3 != "1"), for the
single-tile case and after any _Rt3Fallback. Anchors must match exactly once; the result must parse.
"""
import ast
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "RT3-BLEND v1"


def _arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 >= len(sys.argv):
            sys.exit("%s needs a value" % name)
        return sys.argv[i + 1]
    return default


DISPATCH = (
    '    if _rt3_wanted(x, rt3):   # RT3-BLEND v1: blend on the card (rt3=None follows CMP50_RT3=1)\n'
    '        try:\n'
    '            _rt3_res = _rt3_tiled_vae(x, vae_model, tile_size, tile_overlap, encode, rt3_out)\n'
    '        except _Rt3Fallback as _rt3_e:\n'
    '            _RT3_LOG.warning("RT3 blend: stock path (%s)", _rt3_e)\n'
    '            _rt3_res = None\n'
    '        if _rt3_res is not None:\n'
    '            return _rt3_res\n'
)

DEF_OLD = 'def tiled_vae(x, vae_model, tile_size=(512, 512), tile_overlap=(64, 64), encode=True):\n'
DEF_NEW = 'def tiled_vae(x, vae_model, tile_size=(512, 512), tile_overlap=(64, 64), encode=True, rt3=None, rt3_out=None):\n'
DOC_TAIL = '(6 GiB at 4K/61f)."""\n    _, _, d, h, w = x.shape\n'

EDITS_AFTER_BLOCK = [
    (DOC_TAIL, DOC_TAIL.replace('    _, _, d, h, w = x.shape\n', DISPATCH + '    _, _, d, h, w = x.shape\n')),
    ('    def decode_tiled(self, z, tile_x=32, tile_y=32, overlap=8, tile_t=None, overlap_t=None):\n',
     '    def decode_tiled(self, z, tile_x=32, tile_y=32, overlap=8, tile_t=None, overlap_t=None, rt3=None, rt3_out=None):\n'),
    ('tile_overlap=(min(ov, max(0, tile_h - 8)), min(ov, max(0, tile_w - 8))), encode=False)\n',
     'tile_overlap=(min(ov, max(0, tile_h - 8)), min(ov, max(0, tile_w - 8))), encode=False,\n'
     '                         rt3=rt3, rt3_out=rt3_out)\n'),
    ('    def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):\n',
     '    def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None, rt3=None):\n'),
    ('tile_overlap=(min(overlap, max(0, tile_y - 8)), min(overlap, max(0, tile_x - 8))), encode=True)\n',
     'tile_overlap=(min(overlap, max(0, tile_y - 8)), min(overlap, max(0, tile_x - 8))), encode=True,\n'
     '                         rt3=rt3)\n'),
]


def _apply(s, edits, tag):
    for old, new in edits:
        c = s.count(old)
        if c != 1:
            sys.exit("%s anchor found %d times: %r" % (tag, c, old[:90]))
        s = s.replace(old, new)
    return s


def transform(s, block):
    if MARK in s:
        sys.exit("RT3 patch already present (marker %r)" % MARK)
    if "\r" in s:
        sys.exit("CR in the input: the patch keeps LF line endings only")
    if MARK not in block or "def _rt3_tiled_vae(" not in block:
        sys.exit("block file is not the RT3 blend block")
    # the dispatch first (its anchor is the stock docstring tail; the block repeats `_, _, d, h, w = x.shape`)
    s = _apply(s, EDITS_AFTER_BLOCK[:1], "dispatch")
    s = _apply(s, [(DEF_OLD, block.rstrip("\n") + "\n\n\n" + DEF_NEW)], "block")
    s = _apply(s, EDITS_AFTER_BLOCK[1:], "kwargs")
    ast.parse(s)
    if s.count(MARK) < 3:
        sys.exit("marker count %d, expected >= 3" % s.count(MARK))
    return s


def md5(b):
    return hashlib.md5(b).hexdigest()


def main():
    chk = _arg("--check")
    if chk:
        s = open(chk, encoding="utf-8").read()
        ok = MARK in s and "def _rt3_tiled_vae(" in s and "rt3=None, rt3_out=None):" in s
        print("RT3 patch %s in %s (md5 %s)" % ("present" if ok else "absent", chk, md5(s.encode("utf-8"))))
        sys.exit(0 if ok else 1)
    src, dst = _arg("--in"), _arg("--out")
    if not src or not dst or os.path.abspath(src) == os.path.abspath(dst):
        sys.exit(__doc__)
    block_path = _arg("--block", os.path.join(HERE, "rt3_blend_block.py"))
    raw = open(src, "rb").read()
    block = open(block_path, "rb").read().decode("utf-8")
    out = transform(raw.decode("utf-8"), block).encode("utf-8")
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, dst)
    print("rt3_patch: %s (md5 %s) -> %s (md5 %s), block %s (md5 %s)" % (
        src, md5(raw), dst, md5(out), block_path, md5(block.encode("utf-8"))))


if __name__ == "__main__":
    main()
