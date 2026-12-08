"""Install the TVE K1 kernel into ComfyUI's SeedVR2 VAE, env-gated (CMP50_TVE=1); without the variable nothing changes.
usage (root): tve_patch.py [--root DIR] [--src DIR] [--base-only] [--check]
              tve_patch.py --in FILE --out FILE [--base-only]      (text transform only: no runtime copy, no backup)
  base: copies tve.py -> comfy/ldm/seedvr/tve_rt.py and tve_conv.cubin next to it;
  vae.py: helpers before InflatedCausalConv3d, a TVE attempt in _ck_taps (the 3-frame causal conv as ONE kernel reading
  the two cached frames + the new frame, bias and residual fused) and in _ck_buffered (any stride-1 3x3 conv, residual
  fused). Unsupported shapes (C % 32, N % 128, stride, 1x1x1) keep the original path.
  V1 (2026-12-08, on top of the base; an already patched vae.py is upgraded in place, the runtime files are not touched):
    - push_frames(..., own=True): a list of fresh one-frame buffers is kept as given instead of cloned; used by
      _tve_taps and by _ck_taps' own path for its fresh `buf` (the causal head lists the same tensor twice);
    - _ck_taps: the tap slice of the filter is cut only after the TVE attempt (the kernel never used it).
    Output is bit-identical by construction (no value changes, no write into a kept buffer; see tve/wp/V1/REPORT.md).
  --base-only  the pre-V1 patch (reproduces the 2026-12-08 16:06 install byte for byte)
  --root       ComfyUI tree (default /opt/ai/ComfyUI; the dev instance is /opt/ai/ComfyUI-dev)
Backup: vae.py.bak-tve-<stamp>; every edit is an exact unique replacement (refuses otherwise); result must parse.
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


ROOT = _arg("--root", "/opt/ai/ComfyUI")
D = ROOT + "/comfy/ldm/seedvr"
SRC = _arg("--src", "/home/lmserver/tve")
VAE = D + "/vae.py"
IN, OUT = _arg("--in"), _arg("--out")
BASE_ONLY = "--base-only" in sys.argv

HELPERS = '''
# ---- CMP50 TVE (Turing VAE Engine) - env-gated: CMP50_TVE=1 -------------------------------------------------------
_TVE_ON = __import__("os").environ.get("CMP50_TVE") == "1"
_tve = None
_tve_n = {"taps": 0, "buf": 0, "shape": 0, "err": 0}


def _tve_count(k, msg=None):
    _tve_n[k] += 1
    if msg is not None and _tve_n[k] <= 3:
        __import__("logging").warning("CMP50 TVE fallback: %s", msg)
    if sum(_tve_n.values()) % 5000 == 1:
        __import__("logging").warning("CMP50 TVE calls %s", _tve_n)


def _tve_mod():
    global _tve
    if _tve is None:
        from comfy.ldm.seedvr import tve_rt
        _tve = tve_rt
    return _tve


def _tve_residual_ok(residual, shape, like):
    return (residual is not None and tuple(residual.shape) == tuple(shape) and residual.dtype == like.dtype
            and residual.is_contiguous(memory_format=_CL))


def _tve_buffered(buf, weight_cl, bias, stride, residual):
    """Any stride-1 3x3 conv over a padded NDHWC buffer as one TVE call; (out, residual_fused) or (None, False)."""
    if not _TVE_ON or buf.size(0) != 1 or tuple(stride) != (1, 1, 1) or tuple(weight_cl.shape[3:]) != (3, 3):
        return None, False
    t = _tve_mod()
    n, c, kt = weight_cl.shape[0], weight_cl.shape[1], weight_cl.shape[2]
    if not t.supported(c, n, kt):
        _tve_count("shape")
        return None, False
    zt = buf.size(2) - kt + 1
    shape = (1, n, zt, buf.size(3) - 2, buf.size(4) - 2)
    res = residual if _tve_residual_ok(residual, shape, buf) else None
    try:
        out = t.conv3x3([buf[:, :, i:i + zt] for i in range(kt)], weight_cl, bias, residual=res, filter_cl=weight_cl)
    except ValueError as e:
        _tve_count("err", e)
        return None, False
    _tve_count("buf")
    return out, res is not None


def _tve_taps(conv, buf, weight, bias, residual, memory_state, memory_cache, has_memory):
    """_ck_taps as ONE kernel: frames t-2, t-1 straight from the cache ring and the new frame, all 27 taps in one K loop,
    bias + residual in the epilogue. None when it does not apply (state untouched then)."""
    if not _TVE_ON or buf.size(0) != 1:
        return None
    t = _tve_mod()
    n, c = weight.size(0), weight.size(1)
    if not t.supported(c, n, 3 if has_memory else 1):
        _tve_count("shape")
        return None
    shape = (1, n, 1, buf.size(3) - 2, buf.size(4) - 2)
    if residual is not None and not _tve_residual_ok(residual, shape, buf):
        _tve_count("err", "residual %s" % (tuple(residual.shape),))
        return None
    if has_memory:
        ring = list(memory_cache._rings.get(conv, ()))
        if len(ring) < 2:
            _tve_count("err", "ring of %d" % len(ring))
            return None
        frames = [memory_cache._get_entry(sub) for sub in ring[-2:]] + [buf]
        if any(f.shape != buf.shape for f in frames):
            _tve_count("err", "cached frame %s vs %s" % ([tuple(f.shape) for f in frames], tuple(buf.shape)))
            return None
        wcl = weight.contiguous(memory_format=_CL)
    else:
        frames = [buf]
        wcl = weight.sum(dim=2, keepdim=True).contiguous(memory_format=_CL)
    try:
        out = t.conv3x3(frames, wcl, bias, residual=residual, filter_cl=wcl)
    except ValueError as e:
        _tve_count("err", e)
        return None
    _tve_count("taps")
    if memory_state in (MemoryState.INITIALIZING, MemoryState.ACTIVE):
        if has_memory:
            memory_cache.push_frames(conv, buf, 2)
        else:
            memory_cache.push_frames(conv, buf.expand(-1, -1, 2, -1, -1), 3)
    return out
# ---- end CMP50 TVE --------------------------------------------------------------------------------------------------


class InflatedCausalConv3d(ops.Conv3d):'''

EDITS = [
    ("\nclass InflatedCausalConv3d(ops.Conv3d):", HELPERS),
    ("""            fp16_acc = _fp16_accumulate_wanted(buf)
            if fp16_acc:
                fused = (""",
     """            fp16_acc = _fp16_accumulate_wanted(buf)
            tve_out = _tve_taps(self, buf, weight, bias, residual, memory_state, memory_cache, has_memory)
            if tve_out is not None:
                return tve_out   # residual fused, cache pushed; the finally still uncasts the weight
            if fp16_acc:
                fused = ("""),
    ("""            if (not _fp16_accumulate_wanted(buf) or kt * c * hp * wp > self._CK_MAX_VIEW_ELEMENTS
                    or weight.size(0) * out_hw > self._CK_MAX_VIEW_ELEMENTS):
                out = F.conv3d(buf, weight_cl, bias, stride=stride)   # cuDNN, NDHWC in and out""",
     """            tve_out, tve_fused = _tve_buffered(buf, weight_cl, bias, stride, residual)
            if tve_out is not None:
                out = tve_out
                if tve_fused:
                    fused_residual = residual
            elif (not _fp16_accumulate_wanted(buf) or kt * c * hp * wp > self._CK_MAX_VIEW_ELEMENTS
                    or weight.size(0) * out_hw > self._CK_MAX_VIEW_ELEMENTS):
                out = F.conv3d(buf, weight_cl, bias, stride=stride)   # cuDNN, NDHWC in and out"""),
]

# V1: applied to the base-patched text. Marker "CMP50 TVE V1" (the base marker "CMP50 TVE" is a prefix of it).
V1_MARK = "CMP50 TVE V1"
V1_EDITS = [
    # (1) push_frames(own=True): a caller's fresh one-frame buffers kept as given, no clone
    ('''    def push_frames(self, key, frames, keep):
        """Extend ``key``'s tail by ``frames``, keeping the last ``keep``; each frame is its own entry,
        stored as given (the buffered convs pass frames of their padded buffer, border included)."""
        ring = self._rings.setdefault(key, collections.deque())
        for j in range(frames.size(2)):
            self._ring_serial += 1
            sub = (key, self._ring_serial)
            frame = frames[:, :, j:j + 1]
            if not self._packable(frame):
                frame = frame.clone(memory_format=_CL)   # held or sent to the host: not as a view of the caller's buffer
            self[sub] = frame''',
     '''    def push_frames(self, key, frames, keep, own=False):
        """Extend ``key``'s tail by ``frames``, keeping the last ``keep``; each frame is its own entry,
        stored as given (the buffered convs pass frames of their padded buffer, border included).
        ``own`` (CMP50 TVE V1): ``frames`` is a list of one-frame tensors the caller hands over, each a fresh
        buffer nobody writes again; they are kept as they are instead of copied (the same tensor may be listed
        twice). Readers queued on the stream before the push see the same data: nothing writes the buffer."""
        ring = self._rings.setdefault(key, collections.deque())
        for j in range(len(frames) if own else frames.size(2)):
            self._ring_serial += 1
            sub = (key, self._ring_serial)
            frame = frames[j] if own else frames[:, :, j:j + 1]
            if not own and not self._packable(frame):
                frame = frame.clone(memory_format=_CL)   # held or sent to the host: not as a view of the caller's buffer
            self[sub] = frame'''),
    # (2) _tve_taps: buf is _ck_taps' own fresh frame -> kept without a copy (the head: the same tensor twice, so the
    #     ring entries keep buf's NDHWC strides; an expand view would have frame stride 0 and fail the kernel's check)
    ('''    if memory_state in (MemoryState.INITIALIZING, MemoryState.ACTIVE):
        if has_memory:
            memory_cache.push_frames(conv, buf, 2)
        else:
            memory_cache.push_frames(conv, buf.expand(-1, -1, 2, -1, -1), 3)
    return out''',
     '''    if memory_state in (MemoryState.INITIALIZING, MemoryState.ACTIVE):
        # CMP50 TVE V1: buf is _ck_taps' fresh frame, read by the kernel queued above and never written again, so the
        # ring keeps it as is (no copy); the head lists it twice instead of an expand view (stride 0 would not pass
        # the kernel's frame-stride check on the next call)
        if has_memory:
            memory_cache.push_frames(conv, [buf], 2, own=True)
        else:
            memory_cache.push_frames(conv, [buf, buf], 3, own=True)
    return out'''),
    # (3) _ck_taps: the tap slice only after the TVE attempt
    ('''            tap = weight[:, :, 2:] if has_memory else weight.sum(dim=2, keepdim=True)
            tap = tap.contiguous(memory_format=_CL)
            fp16_acc = _fp16_accumulate_wanted(buf)
            tve_out = _tve_taps(self, buf, weight, bias, residual, memory_state, memory_cache, has_memory)
            if tve_out is not None:
                return tve_out   # residual fused, cache pushed; the finally still uncasts the weight
            if fp16_acc:''',
     '''            fp16_acc = _fp16_accumulate_wanted(buf)
            tve_out = _tve_taps(self, buf, weight, bias, residual, memory_state, memory_cache, has_memory)
            if tve_out is not None:
                return tve_out   # residual fused, cache pushed; the finally still uncasts the weight
            # CMP50 TVE V1: the tap slice is cut only for the paths below; the TVE kernel reads the whole filter
            tap = weight[:, :, 2:] if has_memory else weight.sum(dim=2, keepdim=True)
            tap = tap.contiguous(memory_format=_CL)
            if fp16_acc:'''),
    # (4) _ck_taps' own path (shapes TVE declines, e.g. the decoder's conv_out 128->3): its fresh buf kept, no copy
    ('''                memory_cache.push_frames(self, buf if has_memory else buf.expand(-1, -1, 2, -1, -1), 3)
            del buf''',
     '''                memory_cache.push_frames(self, [buf] if has_memory else [buf, buf], 3, own=True)   # CMP50 TVE V1
            del buf'''),
]


def _apply(s, edits, tag):
    for old, new in edits:
        c = s.count(old)
        if c != 1:
            sys.exit("%s anchor found %d times: %r" % (tag, c, old[:80]))
        s = s.replace(old, new)
    return s


def transform(s):
    """(new text, stages applied); stages: 'base', 'v1'."""
    done = []
    if "CMP50 TVE" not in s:
        s = _apply(s, EDITS, "base")
        done.append("base")
    if not BASE_ONLY and V1_MARK not in s:
        s = _apply(s, V1_EDITS, "V1")
        if s.count(V1_MARK) < 4:
            sys.exit("V1 marker count %d, expected >= 4" % s.count(V1_MARK))
        done.append("v1")
    ast.parse(s)
    return s, done


def sha(b):
    return hashlib.sha256(b).hexdigest()


if IN or OUT:
    if not (IN and OUT) or os.path.abspath(IN) == os.path.abspath(OUT):
        sys.exit("--in and --out go together and must differ")
    src = open(IN, "rb").read()
    s, done = transform(src.decode("utf-8"))
    tmp = OUT + ".tmp"
    open(tmp, "wb").write(s.encode("utf-8"))
    os.replace(tmp, OUT)
    print("TRANSFORM %s: %s -> %s  sha256 %s -> %s" % ("+".join(done) or "nothing", IN, OUT, sha(src),
                                                        sha(s.encode("utf-8"))))
    sys.exit(0)

src = open(VAE, "rb").read()
s, done = transform(src.decode("utf-8"))
if not done:
    print("already patched (%s)" % ("base" if BASE_ONLY else "base + V1"))
    sys.exit(0)
if "--check" in sys.argv:
    print("CHECK_OK (dry run, nothing written): would apply %s to %s, sha256 %s -> %s" % (
        "+".join(done), VAE, sha(src), sha(s.encode("utf-8"))))
    sys.exit(0)
stamp = time.strftime("%Y%m%d-%H%M%S")
shutil.copy2(VAE, VAE + ".bak-tve-" + stamp)
if "base" in done:
    shutil.copy2(SRC + "/tve.py", D + "/tve_rt.py")
    shutil.copy2(SRC + "/tve_conv.cubin", D + "/tve_conv.cubin")
tmp = VAE + ".tmp"
open(tmp, "wb").write(s.encode("utf-8"))
os.replace(tmp, VAE)
print("TVE_PATCHED %s backup %s sha256 %s -> %s" % ("+".join(done), VAE + ".bak-tve-" + stamp, sha(src),
                                                    sha(open(VAE, "rb").read())))
