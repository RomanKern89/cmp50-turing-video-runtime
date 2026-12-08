"""RT3 core (cmp50rt, RUNTIME-DRIVER-PLAN 3.1): exact device replicas of the CPU steps around the SeedVR2 SR graph.

Every function here reproduces a stock CPU expression bit for bit, on any torch device:

* ``pil_lanczos_tables`` / ``lanczos_u8``: Pillow's LANCZOS resample (libImaging/Resample.c: ``precompute_coeffs``,
  ``normalize_coeffs_8bpc``, ``ImagingResampleHorizontal_8bpc`` then ``..._Vertical_8bpc``). The coefficients are
  computed in Python doubles with the same expressions and the same order of summation as the C code; the passes
  are integer only (int32, PRECISION_BITS 22, accumulator seeded with 1 << 21, ``clip8`` = clamp(acc >> 22)), so the
  order of the integer additions does not matter.
* ``quant_u8``: ``np.clip(255. * x, 0, 255).astype(np.uint8)`` (comfy.utils.lanczos input).
* ``u8_to_f32``: ``np.array(img).astype(np.float32) / 255.0`` (comfy.utils.lanczos output) through a 256-entry
  table built with numpy on the CPU (a CUDA division by a CPU scalar multiplies by the reciprocal: not exact).
* ``quant_u16``: ``(frame.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)`` (SaveVideo high bit
  depth, S2 Cmp50ProResRaw.dump).

``PinnedStager`` (RT4) moves device tensors to CPU destinations through page-locked memory on a side stream.
No ComfyUI import at module level: the CPU tests import this file directly.
"""
import math
import threading

import numpy as np
import torch

PRECISION_BITS = 22                 # Resample.c: (32 - 8 - 2)
_ACC_SEED = 1 << (PRECISION_BITS - 1)
LANCZOS_SUPPORT = 3.0


# ------------------------------------------------------------------------------------------------ Pillow LANCZOS

def _sinc(x):
    if x == 0.0:
        return 1.0
    x = x * math.pi
    return math.sin(x) / x


def _lanczos(x):
    # truncated sinc, Resample.c lanczos_filter
    if -3.0 <= x < 3.0:
        return _sinc(x) * _sinc(x / 3)
    return 0.0


def pil_coeffs(in_size, out_size, support=LANCZOS_SUPPORT, filt=_lanczos):
    """precompute_coeffs + normalize_coeffs_8bpc for the box (0, in_size): (ksize, xmin list, count list, int rows)."""
    in_size, out_size = int(in_size), int(out_size)
    if in_size < 1 or out_size < 1:
        raise ValueError("pil_coeffs: sizes must be >= 1, got %r -> %r" % (in_size, out_size))
    if in_size >= (1 << 24):
        raise ValueError("pil_coeffs: in_size %d is not exact as a C float box" % in_size)
    in0 = 0.0
    in1 = float(in_size)                       # box[] is float in C; in1 - in0 is exact below 2**24
    scale = (in1 - in0) / out_size             # (double)(in1 - in0) / outSize
    filterscale = scale
    if filterscale < 1.0:
        filterscale = 1.0
    sup = support * filterscale
    ksize = int(math.ceil(sup)) * 2 + 1
    one = 1 << PRECISION_BITS
    xmins, counts, rows = [], [], []
    for xx in range(out_size):
        center = in0 + (xx + 0.5) * scale
        ww = 0.0
        ss = 1.0 / filterscale
        xmin = int(center - sup + 0.5)         # (int) truncates toward zero, as Python int()
        if xmin < 0:
            xmin = 0
        xmax = int(center + sup + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = []
        for x in range(xmax):
            w = filt((x + xmin - center + 0.5) * ss)
            k.append(w)
            ww += w
        if ww != 0.0:
            k = [v / ww for v in k]
        kk = [(int(-0.5 + v * one) if v < 0 else int(0.5 + v * one)) for v in k]
        kk += [0] * (ksize - xmax)
        xmins.append(xmin)
        counts.append(xmax)
        rows.append(kk)
    return ksize, xmins, counts, rows


_TABLES = {}
_TABLES_LOCK = threading.Lock()


def pil_lanczos_tables(in_size, out_size, device):
    """(ksize, idx[out, ksize] int64, kk[out, ksize] int32) on ``device``; padded taps point at a valid pixel with 0."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (int(in_size), int(out_size), str(device))
    with _TABLES_LOCK:
        hit = _TABLES.get(key)
    if hit is not None:
        return hit
    ksize, xmins, counts, rows = pil_coeffs(in_size, out_size)
    idx = np.empty((out_size, ksize), dtype=np.int64)
    for xx in range(out_size):
        for x in range(ksize):
            idx[xx, x] = min(xmins[xx] + x, in_size - 1) if x < counts[xx] else min(xmins[xx], in_size - 1)
    kk = np.asarray(rows, dtype=np.int64)
    if kk.min() < -(1 << 31) or kk.max() >= (1 << 31):
        raise OverflowError("pil_lanczos_tables: coefficient outside int32")
    out = (ksize, torch.from_numpy(idx).to(device), torch.from_numpy(kk.astype(np.int32)).to(device))
    with _TABLES_LOCK:
        _TABLES[key] = out
    return out


def _resample_pass(src, dim, in_size, out_size):
    """One 8 bpc pass of Resample.c along ``dim`` of an int32 tensor holding 0..255; returns int32 0..255."""
    ksize, idx, kk = pil_lanczos_tables(in_size, out_size, src.device)
    shape = [1] * src.dim()
    shape[dim] = out_size
    acc = None
    for x in range(ksize):
        term = src.index_select(dim, idx[:, x]).mul_(kk[:, x].view(shape))
        if acc is None:
            acc = term.add_(_ACC_SEED)
        else:
            acc.add_(term)
        del term
    # clip8: clip8_lookups[in >> PRECISION_BITS] == clamp(floor(in / 2**22), 0, 255)
    return acc.bitwise_right_shift_(PRECISION_BITS).clamp_(0, 255)


def lanczos_u8(u8, width, height):
    """Pillow ``Image.resize((width, height), LANCZOS)`` of uint8 images (N, C, H, W) with C in (1, 3): uint8 out.

    RGBA/LA are premultiplied by Pillow and are not handled here (callers fall back to the stock path)."""
    if u8.dtype != torch.uint8 or u8.dim() != 4:
        raise ValueError("lanczos_u8: expected uint8 (N, C, H, W), got %s %s" % (u8.dtype, tuple(u8.shape)))
    n, c, h, w = u8.shape
    width, height = int(width), int(height)
    need_h = width != w
    need_v = height != h
    if not need_h and not need_v:
        return u8.clone()
    cur = u8.to(torch.int32)
    if need_h:
        cur = _resample_pass(cur, 3, w, width)
    if need_v:
        cur = _resample_pass(cur, 2, h, height)
    return cur.to(torch.uint8)


def image_scale_lanczos(image, scale_by, device, chunk=4, pin_cap_bytes=0):
    """``ImageScaleBy(image, "lanczos", scale_by)`` computed on ``device``.

    Same values, shape, dtype and strides as the stock node (comfy.utils.lanczos stacks (3, H, W) views into a
    contiguous (B, 3, H, W) tensor, ImageScaleBy returns its movedim(1, -1) view). Returns None when the input is
    not a float32 (B, H, W, 3) IMAGE: the caller then runs the stock path."""
    if image.dim() != 4 or image.shape[-1] != 3 or image.dtype != torch.float32 or image.shape[0] < 1:
        return None
    samples = image.movedim(-1, 1)
    width = round(samples.shape[3] * scale_by)
    height = round(samples.shape[2] * scale_by)
    b = samples.shape[0]
    dev = torch.device(device)
    out = empty_host((b, 3, height, width), torch.float32, pin=(dev.type == "cuda"), cap_bytes=pin_cap_bytes)
    stager = PinnedStager(dev) if dev.type == "cuda" else None
    chunk = max(1, int(chunk))
    try:
        for i in range(0, b, chunk):
            j = min(b, i + chunk)
            x = image[i:j].to(dev)
            y8 = lanczos_u8(quant_u8(x).movedim(-1, 1), width, height)
            f = u8_to_f32(y8)
            if stager is None:
                out[i:j].copy_(f)
            else:
                stager.put(out[i:j], f)
            del x, y8, f
        if stager is not None:
            stager.flush()
    finally:
        if stager is not None:
            stager.close()
    return out.movedim(1, -1)


# ------------------------------------------------------------------------------------------------ quantizers

def quant_u8(x):
    """np.clip(255. * x, 0, 255).astype(np.uint8) for float32 x (numpy 2: weak scalar, float32 product)."""
    if x.dtype != torch.float32:
        raise ValueError("quant_u8: float32 expected (comfy hands float32 IMAGEs), got %s" % x.dtype)
    return torch.clamp(x * 255.0, 0.0, 255.0).to(torch.uint8)


_LUT8 = {}


def u8_lut(device):
    """np.arange(256, uint8).astype(float32) / 255.0 on ``device`` (numpy true division, built on the CPU)."""
    key = str(device)
    t = _LUT8.get(key)
    if t is None:
        t = torch.from_numpy(np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0).to(device)
        _LUT8[key] = t
    return t


def u8_to_f32(u8):
    """uint8 -> float32 exactly as ``np.array(image).astype(np.float32) / 255.0``."""
    lut = u8_lut(u8.device)
    return lut.index_select(0, u8.reshape(-1).to(torch.int64)).view(u8.shape)


def quant_u16(x):
    """(x.float() * 65535).clamp(0, 65535) truncated to uint16, as numpy .astype(np.uint16) does after the clamp."""
    y = (x.float() * 65535).clamp(0, 65535)
    return y.to(torch.int32).to(torch.uint16)


def quant_u16_ref_numpy(x_cpu):
    """The stock expression itself (CPU), for the tests."""
    return (x_cpu.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)


# ------------------------------------------------------------------------------------------------ pinned staging (RT4)

def pinned_ok(nbytes, cap_bytes):
    return torch.cuda.is_available() and nbytes <= cap_bytes


def empty_host(shape, dtype, pin, cap_bytes):
    """CPU tensor, page-locked when ``pin`` and its size is within ``cap_bytes`` (the caching host allocator rounds
    blocks up to a power of two and keeps them, so large requests stay pageable)."""
    nbytes = int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
    if pin and pinned_ok(nbytes, cap_bytes):
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    return torch.empty(shape, dtype=dtype)


class PinnedStager:
    """Device -> CPU copies on a side stream.

    ``put(dst, src)``: ``dst`` is a CPU tensor (view), ``src`` a device tensor of the same shape and dtype.
    A pinned ``dst`` gets a direct asynchronous copy; a pageable one goes through a ring of pinned slots and is
    finished on the CPU when its slot is reused or on ``flush``. ``src`` is kept alive until its copy completed.
    ``flush()`` must be called before the destinations are read.
    """

    def __init__(self, device, slot_bytes=64 << 20, slots=3):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.slot_bytes = int(slot_bytes)
        self.slots = [None] * int(slots)      # (pinned uint8 buffer, event, pending CPU finish or None)
        self.next = 0
        self.pending = []                     # (event, src keep-alive) for direct copies
        self.bytes = 0

    def _slot(self, nbytes):
        i = self.next
        self.next = (self.next + 1) % len(self.slots)
        cur = self.slots[i]
        if cur is not None:
            buf, ev, fin = cur
            ev.synchronize()
            if fin is not None:
                fin()
            if buf.numel() < nbytes:
                buf = None
        else:
            buf = None
        if buf is None:
            buf = torch.empty((max(nbytes, self.slot_bytes),), dtype=torch.uint8, pin_memory=True)
        return i, buf

    def put(self, dst, src):
        if src.device.type != "cuda":
            dst.copy_(src)
            return
        if tuple(dst.shape) != tuple(src.shape) or dst.dtype != src.dtype:
            raise ValueError("PinnedStager.put: %s %s vs %s %s" % (tuple(dst.shape), dst.dtype, tuple(src.shape), src.dtype))
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        nbytes = src.numel() * src.element_size()
        self.bytes += nbytes
        if dst.is_pinned() and dst.is_contiguous() and src.is_contiguous():
            # (a non-contiguous pair would make copy_ stage through a pageable temporary on the CPU: use a slot)
            with torch.cuda.stream(self.stream):
                dst.copy_(src, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            src.record_stream(self.stream)
            self.pending.append((ev, src))
            return
        if nbytes > self.slot_bytes:
            # larger than a slot: split along the first dimension that gives slot-sized pieces
            d = 0
            while d < src.dim() - 1 and src.shape[d] == 1:
                d += 1
            n = src.shape[d]
            per = max(1, n * self.slot_bytes // max(nbytes, 1))
            if per < n:
                for s in range(0, n, per):
                    self.put(dst.narrow(d, s, min(per, n - s)), src.narrow(d, s, min(per, n - s)))
                return
        i, buf = self._slot(nbytes)
        stage = buf[:nbytes].view(src.dtype).view(src.shape)
        with torch.cuda.stream(self.stream):
            stage.copy_(src.contiguous() if not src.is_contiguous() else src, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        src.record_stream(self.stream)

        def fin(dst=dst, stage=stage):
            dst.copy_(stage)
        self.slots[i] = (buf, ev, fin)

    def flush(self):
        for ev, _src in self.pending:
            ev.synchronize()
        self.pending = []
        for i, cur in enumerate(self.slots):
            if cur is None:
                continue
            buf, ev, fin = cur
            ev.synchronize()
            if fin is not None:
                fin()
            self.slots[i] = (buf, ev, None)

    def close(self):
        self.flush()
        self.slots = [None] * len(self.slots)
