"""RT3 nodes (cmp50rt, RUNTIME-DRIVER-PLAN 3.1 + RT4): the SR 4K graph with the frames kept on the card.

Drop-in replacements, each bit-exact to the stock nodes it stands for (same values, shapes, dtypes and strides):

  Cmp50RT3ImageScaleBy    ImageScaleBy(lanczos): Pillow LANCZOS replica on the card (rt3_core).
  Cmp50RT3VAEEncodeTiled  VAEEncodeTiled for SeedVR2: tile blend on the card (RT3 vae.py patch, rt3=True).
  Cmp50RT3VAEDecodeTiled  VAEDecodeTiled for SeedVR2: tile blend + the sd.py output step (fp32, (x+1)/2, clamp) on the
                          card; finalized cells stream to the CPU through pinned slots.
  Cmp50RT3Tail            SeedVR2PostProcessing(lab) + FrameInterpolate + the SaveVideo/S2 uint16 quantization, per
                          frame on the card; writes the S2 raw master (<path>.rgb48 + <path>.json, json last) that the
                          S2 finalizer encodes with the stock ProRes encoder. Only uint16 frames cross PCIe back.
Gate helpers (stock behaviour, for the A/B gate graphs):
  Cmp50RT3DumpStock       the stock quantization expression on the CPU, same raw format (reference for Cmp50RT3Tail).
  Cmp50RT3Probe           per-frame sha256 of an IMAGE + the peak allocated memory of the process so far.

The two VAE nodes need the RT3-patched comfy/ldm/seedvr/vae.py (tve/rt3/rt3_patch.py); without it they run the stock
path and log it. Registration: rt3_nodes.register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS).
"""
import hashlib
import inspect
import json
import logging
import os
import queue
import re
import sys
import threading
import time

import numpy as np
import torch

try:
    from . import rt3_core as C
except ImportError:  # imported as a plain module (CPU tests)
    import rt3_core as C

LOG = logging.getLogger("cmp50.rt3")
VERSION = "rt3-nodes-1"
CATEGORY = "cmp50/turing"
RAW_ROOTS_DEFAULT = "/dev/shm/cmp50sr:/data/ep01/ops4k/RT3/raw"
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
LAST_STATS = {}   # node name -> stats of its last run (gate, tests)


def _mm():
    import comfy.model_management as mm
    return mm


def _int_env(name, default):
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _peak(dev):
    """Peak allocated/reserved bytes of the caching allocator since the process start (or the last reset)."""
    if isinstance(dev, torch.device) and dev.type == "cuda":
        return {"max_allocated": torch.cuda.max_memory_allocated(dev), "max_reserved": torch.cuda.max_memory_reserved(dev)}
    return {}


def _sync(dev):
    if isinstance(dev, torch.device) and dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ------------------------------------------------------------------------------------------------ raw master writer

def raw_roots():
    return [os.path.realpath(r) for r in os.environ.get("CMP50_RT3_RAW_ROOTS", RAW_ROOTS_DEFAULT).split(":") if r]


def check_base(path):
    """Raw base path: absolute, directly inside one of the raw roots, plain file name (as S2's check_base)."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("RT3 raw: path must be absolute, got %r" % (path,))
    d, name = os.path.split(path)
    if not _NAME_RE.match(name):
        raise ValueError("RT3 raw: bad file name %r (allowed [A-Za-z0-9_.-])" % name)
    real_d = os.path.realpath(d)
    if real_d not in raw_roots():
        raise ValueError("RT3 raw: %r is not inside the raw roots %s" % (path, raw_roots()))
    return os.path.join(real_d, name)


def _remove(p):
    try:
        os.remove(p)
        return True
    except FileNotFoundError:
        return False


def _write_json_atomic(p, obj):
    tmp = "%s.%d.tmp" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _comfy_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


class RawWriter:
    """<base>.rgb48 (uint16 LE, N x H x W x 3, written as .part then renamed) + <base>.json written LAST, with the fields
    S2's finalizer reads (raw, frames, height, width, frame_bytes, fps, metadata, comfy_root).

    put_gpu(u16): a (n, H, W, 3) uint16 CUDA tensor; copied to a pinned slot on a side stream, written by one thread in
    order. put_cpu(arr): a (n, H, W, 3) uint16 numpy array (written in the caller's thread, in order)."""

    def __init__(self, base, h, w, fps, metadata=None, node="Cmp50RT3Tail", device=None, slots=4):
        self.base = check_base(base)
        self.h, self.w, self.fps = int(h), int(w), float(fps)
        if not self.fps > 0:
            raise ValueError("RT3 raw: fps must be > 0, got %r" % fps)
        self.metadata, self.node = metadata, node
        self.raw, self.part, self.side = self.base + ".rgb48", self.base + ".rgb48.part", self.base + ".json"
        os.makedirs(os.path.dirname(self.base), exist_ok=True)
        self.removed = [p for p in (self.side, self.raw, self.part) if _remove(p)]
        self.frame_bytes = self.h * self.w * 3 * 2
        self.fd = os.open(self.part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o644)
        self.frames = 0
        self.t0 = time.time()
        self.err = None
        self.device = device
        self.write_s = 0.0
        if device is not None and device.type == "cuda":
            self.stream = torch.cuda.Stream(device=device)
            self.free = queue.Queue()
            for _ in range(int(slots)):
                self.free.put(None)
            self.todo = queue.Queue()
            self.thread = threading.Thread(target=self._loop, name="rt3-raw", daemon=True)
            self.thread.start()
        else:
            self.stream = None
            self.thread = None

    def _write(self, mv):
        t = time.time()
        off = 0
        while off < len(mv):
            off += os.write(self.fd, mv[off:])
        self.write_s += time.time() - t

    def _loop(self):
        while True:
            item = self.todo.get()
            if item is None:
                return
            ev, buf, nbytes = item
            try:
                if self.err is None:
                    ev.synchronize()
                    self._write(memoryview(buf[:nbytes].numpy()).cast("B"))
            except BaseException as e:  # noqa: BLE001
                self.err = e
            finally:
                self.free.put(buf)

    def put_gpu(self, u16):
        if self.err is not None:
            raise RuntimeError("RT3 raw writer failed: %r" % (self.err,))
        n, h, w, c = u16.shape
        if (h, w, c) != (self.h, self.w, 3) or u16.dtype != torch.uint16:
            raise ValueError("RT3 raw: frame %s %s, expected (n, %d, %d, 3) uint16" % (tuple(u16.shape), u16.dtype, self.h, self.w))
        u16 = u16.contiguous()
        nbytes = u16.numel() * 2
        buf = self.free.get()
        if buf is None or buf.numel() < nbytes:
            buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        stage = buf[:nbytes].view(torch.uint16).view(u16.shape)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            stage.copy_(u16, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        u16.record_stream(self.stream)
        self.todo.put((ev, buf, nbytes))
        self.frames += n

    def put_cpu(self, arr):
        if arr.dtype != np.uint16 or arr.ndim != 4 or arr.shape[1:] != (self.h, self.w, 3):
            raise ValueError("RT3 raw: array %s %s, expected (n, %d, %d, 3) uint16" % (arr.shape, arr.dtype, self.h, self.w))
        if sys.byteorder != "little":
            arr = arr.byteswap()
        self._write(memoryview(np.ascontiguousarray(arr)).cast("B"))
        self.frames += arr.shape[0]

    def _stop_thread(self):
        if self.thread is not None:
            self.todo.put(None)
            self.thread.join()
            self.thread = None

    def abort(self):
        try:
            self._stop_thread()
        finally:
            try:
                os.close(self.fd)
            except OSError:
                pass
            _remove(self.part)

    def close(self, extra=None):
        self._stop_thread()
        os.close(self.fd)
        if self.err is not None:
            _remove(self.part)
            raise RuntimeError("RT3 raw writer failed: %r" % (self.err,))
        size = os.path.getsize(self.part)
        if size != self.frames * self.frame_bytes:
            _remove(self.part)
            raise RuntimeError("RT3 raw: wrote %d bytes, expected %d" % (size, self.frames * self.frame_bytes))
        os.replace(self.part, self.raw)
        dt = time.time() - self.t0
        fin = os.path.join(os.path.dirname(os.path.realpath(__file__)), "prores_async.py")
        info = {"version": VERSION, "node": self.node, "raw": self.raw, "frames": self.frames, "height": self.h,
                "width": self.w, "channels": 3, "dtype": "uint16le", "layout": "N,H,W,3 rgb48le",
                "frame_bytes": self.frame_bytes, "bytes": self.frames * self.frame_bytes, "fps": self.fps,
                "metadata": self.metadata, "dump_seconds": round(dt, 3),
                "dump_s_per_frame": round(dt / max(1, self.frames), 4), "created_utc": _utc(), "pid": os.getpid(),
                "finalizer": fin if os.path.exists(fin) else None, "comfy_root": _comfy_root(),
                "python": sys.executable, "removed_stale": self.removed}
        if extra:
            info["rt3"] = extra
        _write_json_atomic(self.side, info)   # LAST: the dump is complete
        return info


def _metadata(prompt, extra_pnginfo):
    """Container tags exactly as SaveVideo builds them (none with --disable-metadata)."""
    try:
        from comfy.cli_args import args
        if args.disable_metadata:
            return None
    except Exception:  # noqa: BLE001
        pass
    md = {}
    if extra_pnginfo is not None:
        md.update(extra_pnginfo)
    if prompt is not None:
        md["prompt"] = prompt
    return md or None


# ------------------------------------------------------------------------------------------------ upscale

class Cmp50RT3ImageScaleBy:
    """ImageScaleBy(lanczos) on the card, bit-exact to Pillow (rt3_core.image_scale_lanczos)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "upscale_method": (["lanczos"],),
                             "scale_by": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 8.0, "step": 0.01})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = CATEGORY

    def upscale(self, image, upscale_method, scale_by):
        t0 = time.time()
        dev = _mm().get_torch_device()
        out, path = None, "stock"
        if upscale_method == "lanczos" and dev.type == "cuda" and os.environ.get("CMP50_RT3_LANCZOS", "1") == "1":
            out = C.image_scale_lanczos(image, scale_by, dev, chunk=_int_env("CMP50_RT3_LANCZOS_CHUNK", 4))
            path = "rt3"
        if out is None:
            import comfy.utils
            samples = image.movedim(-1, 1)
            width = round(samples.shape[3] * scale_by)
            height = round(samples.shape[2] * scale_by)
            out = comfy.utils.common_upscale(samples, width, height, upscale_method, "disabled").movedim(1, -1)
            path = "stock"
        dt = time.time() - t0
        LAST_STATS["Cmp50RT3ImageScaleBy"] = {"path": path, "frames": int(image.shape[0]), "seconds": round(dt, 3)}
        LOG.info("Cmp50RT3ImageScaleBy %s: %d frames %s -> %s in %.2fs", path, image.shape[0], tuple(image.shape[1:3]),
                 tuple(out.shape[1:3]), dt)
        return (out,)


# ------------------------------------------------------------------------------------------------ VAE (SeedVR2)

def _rt3_patched(first_stage_model, name):
    fn = getattr(first_stage_model, name, None)
    if fn is None:
        return False
    try:
        return "rt3" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class Cmp50RT3VAEDecodeTiled:
    """VAEDecodeTiled (SeedVR2) with the tile blend and the sd.py output step on the card."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",),
                             "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 32}),
                             "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                             "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4}),
                             "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, vae, samples, tile_size, overlap=64, temporal_size=64, temporal_overlap=8):
        t0 = time.time()
        # == nodes.VAEDecodeTiled.decode
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2
        temporal_compression = vae.temporal_compression_decode()
        if temporal_compression is not None:
            temporal_size = max(2, temporal_size // temporal_compression)
            temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // temporal_compression))
        else:
            temporal_size = None
            temporal_overlap = None
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        compression = vae.spacial_compression_decode()
        tile_x = tile_y = tile_size // compression
        ov = overlap // compression
        fsm = vae.first_stage_model
        path = "stock"
        if getattr(vae, "handles_tiling", False) and (latent.ndim - 2) in (2, 3) and _rt3_patched(fsm, "decode_tiled"):
            # == sd.VAE.decode_tiled + _decode_tiled_owned, with rt3=True and the output step on the card
            mm = _mm()
            vae.throw_exception_if_invalid()
            memory_used = vae.memory_used_decode(vae._tile_bounded_shape(latent.shape, tile_x, tile_y, temporal_size), vae.vae_dtype)
            mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
            with mm.cuda_device_context(vae.device):
                out = fsm.decode_tiled(latent.to(vae.vae_dtype).to(vae.device),
                                       **vae._owned_tiled_args(tile_x, tile_y, ov, temporal_size, temporal_overlap),
                                       rt3=True, rt3_out="processed")
                if getattr(out, "_rt3_mode", None) == "processed":
                    path = "rt3"
                else:   # single tile or an RT3 fallback: the stock output step
                    out = vae.process_output(out.to(device=vae.output_device, dtype=vae.vae_output_dtype(), copy=True))
                    path = "rt3-fallback"
            images = out.movedim(1, -1)
        else:
            LOG.warning("Cmp50RT3VAEDecodeTiled: vae.py has no RT3 patch (or not SeedVR2): stock decode_tiled")
            images = vae.decode_tiled(latent, tile_x=tile_x, tile_y=tile_y, overlap=ov, tile_t=temporal_size,
                                      overlap_t=temporal_overlap)
        if len(images.shape) == 5:   # Combine batches
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        dt = time.time() - t0
        st = {"path": path, "frames": int(images.shape[0]), "seconds": round(dt, 3)}
        try:
            import comfy.ldm.seedvr.vae as sv
            st["blend"] = dict(getattr(sv, "RT3_LAST", {}))
        except Exception:  # noqa: BLE001
            pass
        LAST_STATS["Cmp50RT3VAEDecodeTiled"] = st
        LOG.info("Cmp50RT3VAEDecodeTiled %s: %d frames in %.2fs", path, images.shape[0], dt)
        return (images,)


class Cmp50RT3VAEEncodeTiled:
    """VAEEncodeTiled (SeedVR2) with the tile blend on the card (pixels prepared exactly as sd.py does)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pixels": ("IMAGE",), "vae": ("VAE",),
                             "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 64}),
                             "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                             "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4}),
                             "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY

    def encode(self, vae, pixels, tile_size, overlap, temporal_size=64, temporal_overlap=8):
        t0 = time.time()
        fsm = vae.first_stage_model
        path = "stock"
        if getattr(vae, "handles_tiling", False) and vae.latent_dim == 3 and _rt3_patched(fsm, "encode_tiled"):
            # == sd.VAE.encode_tiled for latent_dim 3 + handles_tiling, with rt3=True
            mm = _mm()
            vae.throw_exception_if_invalid()
            pixel_samples = vae.vae_encode_crop_pixels(pixels)
            pixel_samples = pixel_samples.movedim(-1, 1)
            if pixel_samples.ndim < 5:
                if not vae.not_video:
                    pixel_samples = pixel_samples.movedim(1, 0).unsqueeze(0)
                else:
                    pixel_samples = pixel_samples.unsqueeze(2)
            memory_used = vae.memory_used_encode(pixel_samples.shape, vae.vae_dtype)
            mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
            with mm.cuda_device_context(vae.device):
                x = vae.process_input(pixel_samples).to(vae.vae_dtype).to(vae.device)
                out = fsm.encode_tiled(x, **vae._owned_tiled_args(tile_size, tile_size, overlap, temporal_size,
                                                                    temporal_overlap), rt3=True)
                path = "rt3" if getattr(out, "_rt3_mode", None) == "raw" else "rt3-fallback"
                t = out.to(device=vae.output_device, dtype=vae.vae_output_dtype())
            if vae.format_encoded is not None:
                t = vae.format_encoded(t)
        else:
            LOG.warning("Cmp50RT3VAEEncodeTiled: vae.py has no RT3 patch (or not SeedVR2): stock encode_tiled")
            t = vae.encode_tiled(pixels, tile_x=tile_size, tile_y=tile_size, overlap=overlap, tile_t=temporal_size,
                                 overlap_t=temporal_overlap)
        dt = time.time() - t0
        st = {"path": path, "seconds": round(dt, 3)}
        try:
            import comfy.ldm.seedvr.vae as sv
            if path == "rt3":
                st["blend"] = dict(getattr(sv, "RT3_LAST", {}))
        except Exception:  # noqa: BLE001
            pass
        LAST_STATS["Cmp50RT3VAEEncodeTiled"] = st
        LOG.info("Cmp50RT3VAEEncodeTiled %s in %.2fs", path, dt)
        return ({"samples": t},)


# ------------------------------------------------------------------------------------------------ tail: LAB + RIFE + quant

def _upload_frame(frame_hwc, dev):
    """(H, W, 3) CPU view -> (3, H, W) contiguous on ``dev`` without a CPU gather when the planes are contiguous."""
    chw = frame_hwc.permute(2, 0, 1)
    if chw.is_contiguous():
        return chw.to(dev)
    planes = [chw[c] for c in range(chw.shape[0])]
    if all(p.is_contiguous() for p in planes):
        return torch.stack([p.to(dev) for p in planes])
    return chw.contiguous().to(dev)


def stock_lab_frame_strides(x5):
    """Strides of one frame as SeedVR2PostProcessing hands it to lab_color_transfer: raw = x.mul(2).sub(1) on the CPU,
    flat = raw.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w), frame = flat[s:s + 1].to(vae_device).clone().
    Replayed on meta tensors (the same stride rules, no data); the cross-device .to() lays a non-dense tensor out as
    empty_like(preserve_format) does (infer_dense_strides) - checked against CUDA by tve/rt3/check_3070.py."""
    m = torch.empty_strided(tuple(x5.shape), tuple(x5.stride()), dtype=x5.dtype, device="meta").mul(2.0).sub(1.0)
    b, t, h, w, c = m.shape
    f = m.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)[0:1]
    return tuple(torch.empty_like(f).clone().stride())


def tail_frames(images, reference, interp_model, multiplier, sink, stats=None, post_hash=None):
    """SeedVR2PostProcessing(lab) + FrameInterpolate(multiplier) + clamp, frame by frame on the card.

    ``sink(frames_f32)`` receives each output frame batch (n, 3, H, W) float32 on the RIFE device, already clamped to
    [0, 1] exactly as FrameInterpolate's final clamp_; frames arrive in output order. ``post_hash`` (optional list)
    gets the sha256 of every post-processed frame (float32, H x W x 3), for the gate. Returns the output frame count.
    Mirrors the stock code step for step (layouts included: the LAB inputs are contiguous NCHW, the RIFE inputs are
    contiguous NCHW in the model dtype, converted from the same float32 values)."""
    from comfy.ldm.seedvr.color_fix import lab_color_transfer
    from comfy_extras.nodes_seedvr import SeedVR2PostProcessing as PP
    mm = _mm()
    stats = stats if stats is not None else {}
    for k in ("upload_s", "lab_s", "rife_s", "sink_s"):
        stats.setdefault(k, 0.0)
    if images.ndim != 4 or reference.ndim != 4 or images.shape[-1] != 3 or reference.shape[-1] != 3:
        raise ValueError("Cmp50RT3Tail: 4-D RGB IMAGEs expected (alpha and 5-D batches: use the stock nodes), got %s / %s"
                         % (tuple(images.shape), tuple(reference.shape)))
    # == SeedVR2PostProcessing.execute preamble
    decoded_5d, _was4d = PP._as_bthwc(images)
    reference_full, _ = PP._as_bthwc(reference)
    decoded_5d = PP._restore_reference_batch_time(decoded_5d, reference_full)
    b = min(decoded_5d.shape[0], reference_full.shape[0])
    t = min(decoded_5d.shape[1], reference_full.shape[1])
    if b != 1:
        raise ValueError("Cmp50RT3Tail: one video expected, got batch %d (use the stock nodes)" % b)
    decoded_5d = decoded_5d[:b, :t, :, :, :]
    target_h = min(decoded_5d.shape[2], reference_full.shape[2])
    target_w = min(decoded_5d.shape[3], reference_full.shape[3])
    decoded_5d = decoded_5d[:, :, :target_h, :target_w, :]
    reference_5d = reference_full[:b, :t, :, :, :]
    reference_5d = PP._resize_reference(reference_5d, target_h, target_w)
    h2 = target_h - (target_h % 2)
    w2 = target_w - (target_w % 2)
    color_device = mm.vae_device()
    c_strides = stock_lab_frame_strides(decoded_5d)
    s_strides = stock_lab_frame_strides(reference_5d)

    def post(s):
        t0 = time.time()
        dec = _upload_frame(decoded_5d[0, s], color_device).unsqueeze(0)
        ref = _upload_frame(reference_5d[0, s], color_device).unsqueeze(0)
        t1 = time.time()
        # stock: images.mul(2.0).sub(1.0) (CPU) -> frame .to(color_device).clone(): same values (x*2 is exact, one
        # rounding in -1) and the same strides as the stock frame, size-1 dims included
        content = torch.empty_strided(dec.shape, c_strides, dtype=dec.dtype, device=dec.device)
        content.copy_(dec).mul_(2.0).sub_(1.0)
        style = torch.empty_strided(ref.shape, s_strides, dtype=ref.dtype, device=ref.device)
        style.copy_(ref).mul_(2.0).sub_(1.0)
        del dec, ref
        out = lab_color_transfer(content, style)
        del content, style
        p = out.add(1.0).div(2.0).clamp(0.0, 1.0)[:, :, :h2, :w2]
        if post_hash is not None:
            post_hash.append(hashlib.sha256(p[0].permute(1, 2, 0).contiguous().cpu().numpy().tobytes()).hexdigest())
        stats["upload_s"] += t1 - t0
        stats["lab_s"] += time.time() - t1
        return p

    def emit(f):
        t0 = time.time()
        sink(f.clamp_(0.0, 1.0))
        stats["sink_s"] += time.time() - t0

    num_frames = t
    if num_frames < 2 or multiplier < 2:   # FrameInterpolate returns its input unchanged (no clamp)
        for s in range(num_frames):
            p = post(s)
            t0 = time.time()
            sink(p)
            stats["sink_s"] += time.time() - t0
        return num_frames

    # == FrameInterpolate.execute
    device = interp_model.load_device
    dtype = interp_model.model_dtype()
    inference_model = interp_model.model
    activation_mem = inference_model.memory_used_forward((num_frames, h2, w2, 3), dtype)
    mm.load_models_gpu([interp_model], memory_required=activation_mem)
    if torch.device(device) != torch.device(color_device):
        raise ValueError("Cmp50RT3Tail: RIFE device %s != LAB device %s (use the stock nodes)" % (device, color_device))
    align = getattr(inference_model, "pad_align", 1)
    H, W = h2, w2

    def prepare(p):
        frame = p.contiguous().to(dtype=dtype)
        if align > 1:
            from comfy.ldm.common_dit import pad_to_patch_size
            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    total_pairs = num_frames - 1
    num_interp = multiplier - 1
    batch = num_interp
    t_values = [tv / multiplier for tv in range(1, multiplier)]
    out_dtype = mm.intermediate_dtype()
    p_prev = post(0)
    img0_single = prepare(p_prev)   # (stock: prepare_frame reads the same frame values)
    emit(p_prev.to(out_dtype))
    n_out = 1
    pH, pW = img0_single.shape[2], img0_single.shape[3]
    ts_full = torch.tensor(t_values, device=device, dtype=dtype).reshape(num_interp, 1, 1, 1)
    ts_full = ts_full.expand(-1, 1, pH, pW)
    multi_fn = getattr(inference_model, "forward_multi_timestep", None)
    feat_cache = {}
    prev_frame = img0_single
    del p_prev
    for i in range(total_pairs):
        p_next = post(i + 1)
        t0 = time.time()
        img0_single = prev_frame
        img1_single = prepare(p_next)
        prev_frame = img1_single
        feat_cache["img0"] = feat_cache.pop("next") if "next" in feat_cache else inference_model.extract_features(img0_single)
        feat_cache["img1"] = inference_model.extract_features(img1_single)
        feat_cache["next"] = feat_cache["img1"]
        used_multi = False
        if multi_fn is not None:
            try:
                mids = multi_fn(img0_single, img1_single, t_values, cache=feat_cache)
                stats["rife_s"] += time.time() - t0
                emit(mids[:, :, :H, :W].to(out_dtype))
                n_out += num_interp
                used_multi = True
                t0 = time.time()
            except mm.OOM_EXCEPTION:
                mm.soft_empty_cache()
                multi_fn = None
        if not used_multi:
            j = 0
            while j < num_interp:
                bb = min(batch, num_interp - j)
                try:
                    img0 = img0_single.expand(bb, -1, -1, -1)
                    img1 = img1_single.expand(bb, -1, -1, -1)
                    mids = inference_model(img0, img1, timestep=ts_full[j:j + bb], cache=feat_cache)
                    stats["rife_s"] += time.time() - t0
                    emit(mids[:, :, :H, :W].to(out_dtype))
                    t0 = time.time()
                    n_out += bb
                    j += bb
                except mm.OOM_EXCEPTION:
                    if batch <= 1:
                        raise
                    batch = max(1, batch // 2)
                    mm.soft_empty_cache()
        stats["rife_s"] += time.time() - t0
        emit(p_next.to(out_dtype))
        n_out += 1
        del p_next
    return n_out


class Cmp50RT3Tail:
    """SeedVR2PostProcessing(lab) + FrameInterpolate + SaveVideo's uint16 quantization on the card -> S2 raw master."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "images": ("IMAGE",),
                    "original_resized_images": ("IMAGE",),
                    "interp_model": ("INTERP_MODEL",),
                    "multiplier": ("INT", {"default": 3, "min": 2, "max": 16}),
                    "fps": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 240.0, "step": 1.0}),
                    "path": ("STRING", {"default": "/dev/shm/cmp50sr/master"}),
                },
                "optional": {"verify_hashes": ("BOOLEAN", {"default": False})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, images, original_resized_images, interp_model, multiplier, fps, path, verify_hashes=False,
            prompt=None, extra_pnginfo=None):
        t0 = time.time()
        dev = torch.device(interp_model.load_device)
        h2 = min(images.shape[1], original_resized_images.shape[1])
        w2 = min(images.shape[2], original_resized_images.shape[2])
        h2, w2 = h2 - h2 % 2, w2 - w2 % 2
        w = RawWriter(path, h2, w2, fps, metadata=_metadata(prompt, extra_pnginfo), node="Cmp50RT3Tail", device=dev)
        stats = {}
        post_hash = [] if verify_hashes else None
        out_hash = [] if verify_hashes else None

        def sink(f):
            q = C.quant_u16(f).permute(0, 2, 3, 1).contiguous()   # (n, H, W, 3) uint16 = the stock .numpy().astype
            if out_hash is not None:
                for k in range(q.shape[0]):
                    out_hash.append(hashlib.sha256(q[k].cpu().numpy().tobytes()).hexdigest())
            w.put_gpu(q)

        try:
            n = tail_frames(images, original_resized_images, interp_model, multiplier, sink, stats, post_hash)
            _sync(dev)
            stats.update(_peak(dev))
            stats.update(frames_in=int(images.shape[0]), frames_out=n, seconds=round(time.time() - t0, 3),
                         write_s=round(w.write_s, 3))
            info = w.close(extra=stats)
        except BaseException:
            w.abort()
            raise
        if verify_hashes:
            _write_json_atomic(w.base + ".rt3hash.json", {"post": post_hash, "out": out_hash})
        LAST_STATS["Cmp50RT3Tail"] = stats
        LOG.info("Cmp50RT3Tail %s: %d -> %d frames %dx%d in %.2fs (%s)", w.raw, images.shape[0], n, w2, h2,
                 time.time() - t0, ", ".join("%s %.2f" % (k, v) for k, v in stats.items() if k.endswith("_s")))
        return {"ui": {"text": [w.side, "%d frames, %.2fs" % (n, time.time() - t0)]}}


class Cmp50RT3DumpStock:
    """Stock reference: (frame.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16) on the CPU, same raw."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",),
                             "fps": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 240.0, "step": 1.0}),
                             "path": ("STRING", {"default": "/data/ep01/ops4k/RT3/raw/stock"})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, images, fps, path, prompt=None, extra_pnginfo=None):
        t0 = time.time()
        n, h, wd = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        w = RawWriter(path, h, wd, fps, metadata=_metadata(prompt, extra_pnginfo), node="Cmp50RT3DumpStock")
        try:
            chunk = _int_env("CMP50_RAW_CHUNK", 4)
            for i in range(0, n, chunk):
                img = (images[i:i + chunk].float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
                w.put_cpu(img)
            info = w.close(extra=dict(_peak(_mm().get_torch_device()), seconds=round(time.time() - t0, 3)))
        except BaseException:
            w.abort()
            raise
        LAST_STATS["Cmp50RT3DumpStock"] = {"frames": n, "seconds": round(time.time() - t0, 3)}
        return {"ui": {"text": [w.side, "%d frames, %.2fs" % (info["frames"], time.time() - t0)]}}


class Cmp50RT3Probe:
    """Gate probe: per-frame sha256 of an IMAGE (float32 H x W x C bytes) + the peak allocated memory so far."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "tag": ("STRING", {"default": "probe"}),
                             "out_dir": ("STRING", {"default": "/data/ep01/ops4k/RT3/gate"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, images, tag, out_dir):
        if not _NAME_RE.match(tag):
            raise ValueError("Cmp50RT3Probe: bad tag %r" % tag)
        t0 = time.time()
        hashes = [hashlib.sha256(images[i].contiguous().numpy().tobytes()).hexdigest() for i in range(images.shape[0])]
        rec = {"tag": tag, "shape": list(images.shape), "dtype": str(images.dtype), "stride": list(images.stride()),
               "device": str(images.device), "pinned": bool(images.is_pinned()),
               "sha256": hashes, "utc": _utc(), "hash_s": round(time.time() - t0, 3), "stats": dict(LAST_STATS)}
        if torch.cuda.is_available():
            rec.update(_peak(_mm().get_torch_device()))   # cumulative since the process start (the gate restarts dev)
        os.makedirs(out_dir, exist_ok=True)
        _write_json_atomic(os.path.join(out_dir, "probe_%s.json" % tag), rec)
        return {"ui": {"text": ["%s: %d frames" % (tag, len(hashes))]}}


NODES = {
    "Cmp50RT3ImageScaleBy": (Cmp50RT3ImageScaleBy, "CMP50 RT3 upscale lanczos (card)"),
    "Cmp50RT3VAEEncodeTiled": (Cmp50RT3VAEEncodeTiled, "CMP50 RT3 VAE encode tiled (blend on card)"),
    "Cmp50RT3VAEDecodeTiled": (Cmp50RT3VAEDecodeTiled, "CMP50 RT3 VAE decode tiled (blend on card)"),
    "Cmp50RT3Tail": (Cmp50RT3Tail, "CMP50 RT3 tail: LAB + RIFE + uint16 raw master (card)"),
    "Cmp50RT3DumpStock": (Cmp50RT3DumpStock, "CMP50 RT3 stock raw dump (gate reference)"),
    "Cmp50RT3Probe": (Cmp50RT3Probe, "CMP50 RT3 probe (gate)"),
}


def register(class_mappings, display_mappings):
    for k, (cls, disp) in NODES.items():
        class_mappings[k] = cls
        display_mappings[k] = disp
