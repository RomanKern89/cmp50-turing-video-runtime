# ==== RT3-BLEND v1 (cmp50rt, RUNTIME-DRIVER-PLAN 3.1): spatial tile blend on the card ==================================
# Inserted into comfy/ldm/seedvr/vae.py by tve/rt3/rt3_patch.py (and importable on its own for the CPU tests).
# tiled_vae() hands the work here when rt3=True or, with rt3=None, when CMP50_RT3=1; anything unexpected (tile shape
# not as predicted, out of memory in the blend) raises _Rt3Fallback and tiled_vae() runs its stock body instead.
#
# Exactness: the stock blend per output element is ((0 + t1*w1) + t2*w2 + ...) / max((0 + w1) + w2 + ..., 1e-6) in fp32,
# tiles in tile_ranges order, then .to(x.dtype). Here the same products and sums run on the card in the same order:
# the weights, the ramps and the count are computed by the stock expressions on the stock storage device and only
# moved, a tile output is widened to fp32 exactly as `.float()` does after the copy, and the division is
# tensor / tensor (IEEE on CUDA, unlike a division by a CPU scalar). The output is streamed: a rectangle ("cell") of
# the output is finalized as soon as no later tile covers it, and its x.dtype values go to the CPU through pinned
# slots on a side stream; open cells are the overlap strips only (no full-size buffer on the card).
import concurrent.futures as _rt3_cf
import logging as _rt3_logging
import os as _rt3_os
import threading as _rt3_threading
import time as _rt3_time

import torch as _rt3_torch

RT3_BLEND_MARK = "RT3-BLEND v1"
_RT3_LOG = _rt3_logging.getLogger("cmp50.rt3")
_RT3_PINNED = {}                    # device -> list of reusable pinned uint8 slots (kept for the process lifetime)
_RT3_PINNED_LOCK = _rt3_threading.Lock()
RT3_LAST = {}                       # stats of the last RT3 call (tests, gate)

if "ProgressBar" not in globals():  # standalone import (tests); vae.py has `from comfy.utils import ProgressBar`
    class ProgressBar:  # noqa: D401
        def __init__(self, total):
            self.total = total

        def update(self, n):
            pass


if "_seedvr2_clamped_spatial_overlap" not in globals():  # standalone import; vae.py defines it above tiled_vae
    def _seedvr2_clamped_spatial_overlap(overlap, tile_size):
        overlap = max(0, int(overlap))
        tile_size = max(1, int(tile_size))
        return min(overlap, tile_size - 1)


class _Rt3Fallback(Exception):
    """RT3 cannot reproduce the stock blend for this call: run the stock body."""


def _rt3_env_on():
    return _rt3_os.environ.get("CMP50_RT3") == "1"


def _rt3_wanted(x, rt3):
    if rt3 is None:
        rt3 = _rt3_env_on()
    # CPU tensors only for the CPU node tests (CMP50_RT3_ALLOW_CPU=1); prod: card tensors only
    on_dev = getattr(x, "is_cuda", False) or _rt3_os.environ.get("CMP50_RT3_ALLOW_CPU") == "1"
    return bool(rt3) and on_dev and x.dim() == 5


def _rt3_storage_device():
    try:
        import comfy.model_management as _mm
        return _mm.intermediate_device()
    except Exception:  # noqa: BLE001  (standalone tests: the stock default)
        return _rt3_torch.device("cpu")


def _rt3_int_env(name, default):
    try:
        return max(1, int(_rt3_os.environ.get(name, default)))
    except ValueError:
        return default


class _Rt3Stager:
    """Device -> CPU copies through pinned slots on a side stream; the CPU half runs in one worker thread.

    The worker thread runs dst.copy_(stage) under the caller's inference mode (captured in put): ComfyUI executes nodes
    under torch.inference_mode, which is thread-local, and dst is a view of an output made in that mode (an inference
    tensor) - an in-place copy into it from a thread outside the mode raises (gate 2026-12-08 20:25Z). Slot buffers
    are made with inference mode off (normal tensors), so a slot can be reused by callers in either mode.
    On a CPU device (tests only, CMP50_RT3_CPU_STAGER=thread) the first copy is synchronous; the worker thread and its
    copy are the same as on the card."""

    def __init__(self, device, slot_bytes, nslots):
        self.device = device
        self.cuda = device.type == "cuda"
        self.stream = _rt3_torch.cuda.Stream(device=device) if self.cuda else None
        self.slot_bytes = int(slot_bytes)
        with _RT3_PINNED_LOCK:
            pool = _RT3_PINNED.setdefault(str(device), [])
            self.bufs = [pool.pop() if pool else None for _ in range(nslots)]
        self.futs = [None] * nslots
        self.next = 0
        self.pool = _rt3_cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rt3-d2h")
        self.bytes = 0
        self.copies = 0

    def put(self, dst, src):
        nbytes = src.numel() * src.element_size()
        if nbytes > self.slot_bytes and src.dim() > 0:
            d = 0
            while d < src.dim() - 1 and src.shape[d] == 1:
                d += 1
            n = src.shape[d]
            per = max(1, (n * self.slot_bytes) // max(nbytes, 1))
            if per < n:
                for s in range(0, n, per):
                    m = min(per, n - s)
                    self.put(dst.narrow(d, s, m), src.narrow(d, s, m))
                return
        if not src.is_contiguous():
            src = src.contiguous()
        i = self.next
        self.next = (i + 1) % len(self.bufs)
        if self.futs[i] is not None:
            self.futs[i].result()
            self.futs[i] = None
        buf = self.bufs[i]
        if buf is None or buf.numel() < nbytes:
            with _rt3_torch.inference_mode(False):
                buf = _rt3_torch.empty((max(nbytes, self.slot_bytes),), dtype=_rt3_torch.uint8, pin_memory=self.cuda)
            self.bufs[i] = buf
        stage = buf[:nbytes].view(src.dtype).view(src.shape)
        if self.cuda:
            self.stream.wait_stream(_rt3_torch.cuda.current_stream(self.device))
            with _rt3_torch.cuda.stream(self.stream):
                stage.copy_(src, non_blocking=True)
                ev = _rt3_torch.cuda.Event()
                ev.record(self.stream)
            src.record_stream(self.stream)
        else:
            stage.copy_(src)
            ev = None
        im = _rt3_torch.is_inference_mode_enabled()

        def finish(ev=ev, dst=dst, stage=stage, im=im):
            if ev is not None:
                ev.synchronize()
            with _rt3_torch.inference_mode(im):   # the caller's mode: dst may be an inference tensor
                dst.copy_(stage)
        self.futs[i] = self.pool.submit(finish)
        self.bytes += nbytes
        self.copies += 1

    def flush(self):
        for i, f in enumerate(self.futs):
            if f is not None:
                self.futs[i] = None
                f.result()

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
            with _RT3_PINNED_LOCK:
                pool = _RT3_PINNED.setdefault(str(self.device), [])
                pool.extend(b for b in self.bufs if b is not None)
            self.bufs = []


class _Rt3SyncStager:
    """CPU device (tests): plain synchronous copies, same interface as _Rt3Stager."""

    def __init__(self):
        self.bytes = 0
        self.copies = 0

    def put(self, dst, src):
        dst.copy_(src)
        self.bytes += src.numel() * src.element_size()
        self.copies += 1

    def flush(self):
        pass

    def close(self):
        pass


def _rt3_geometry(x, vae_model, tile_size, tile_overlap, encode):
    """The stock parameter block and tile_ranges of tiled_vae, verbatim."""
    _, _, d, h, w = x.shape
    sf_s, sf_t = vae_model.spatial_downsample_factor, vae_model.temporal_downsample_factor
    if encode:
        ti_h, ti_w = tile_size
        ov_h = _seedvr2_clamped_spatial_overlap(tile_overlap[0], ti_h)
        ov_w = _seedvr2_clamped_spatial_overlap(tile_overlap[1], ti_w)
        blend_ov_h, blend_ov_w = ov_h // sf_s, ov_w // sf_s
        target_d = (d + sf_t - 1) // sf_t
        target_h, target_w = (h + sf_s - 1) // sf_s, (w + sf_s - 1) // sf_s
    else:
        ti_h, ti_w = max(1, tile_size[0] // sf_s), max(1, tile_size[1] // sf_s)
        ov_h = _seedvr2_clamped_spatial_overlap(tile_overlap[0] // sf_s, ti_h)
        ov_w = _seedvr2_clamped_spatial_overlap(tile_overlap[1] // sf_s, ti_w)
        blend_ov_h, blend_ov_w = ov_h * sf_s, ov_w * sf_s
        target_d = max(1, d * sf_t - (sf_t - 1))
        target_h, target_w = h * sf_s, w * sf_s
    stride_h, stride_w = max(1, ti_h - ov_h), max(1, ti_w - ov_w)
    tile_ranges = []
    for y_idx in range(0, h, stride_h):
        y_end = min(y_idx + ti_h, h)
        if y_idx > 0 and (y_end - y_idx) <= ov_h:
            continue
        for x_idx in range(0, w, stride_w):
            x_end = min(x_idx + ti_w, w)
            if x_idx > 0 and (x_end - x_idx) <= ov_w:
                continue
            tile_ranges.append((y_idx, y_end, x_idx, x_end))
    return dict(d=d, h=h, w=w, sf_s=sf_s, sf_t=sf_t, ti_h=ti_h, ti_w=ti_w, blend_ov_h=blend_ov_h,
                blend_ov_w=blend_ov_w, target_d=target_d, target_h=target_h, target_w=target_w,
                tile_ranges=tile_ranges)


def _rt3_plan(g, encode, storage_device):
    """Predicted tile outputs, their stock weights and the stock count, all by the stock expressions."""
    torch = _rt3_torch
    ramp_cache = {}

    def get_ramp(steps):
        if steps not in ramp_cache:
            t = torch.linspace(0, 1, steps=steps, device=storage_device, dtype=torch.float32)
            ramp_cache[steps] = 0.5 - 0.5 * torch.cos(t * torch.pi)
        return ramp_cache[steps]

    sf_s, sf_t, h, w = g["sf_s"], g["sf_t"], g["h"], g["w"]
    count = torch.zeros((1, 1, 1, g["target_h"], g["target_w"]), device=storage_device, dtype=torch.float32)
    tiles = []
    for y_idx, y_end, x_idx, x_end in g["tile_ranges"]:
        if encode:
            th, tw = -(-(y_end - y_idx) // sf_s), -(-(x_end - x_idx) // sf_s)
            td = g["target_d"]
            ys, xs = y_idx // sf_s, x_idx // sf_s
        else:
            th, tw = (y_end - y_idx) * sf_s, (x_end - x_idx) * sf_s
            td = max(1, g["d"] * sf_t - (sf_t - 1))
            ys, xs = y_idx * sf_s, x_idx * sf_s
        ye, xe = ys + th, xs + tw
        if ye > g["target_h"] or xe > g["target_w"]:
            raise _Rt3Fallback("tile %s ends outside the output" % ((y_idx, y_end, x_idx, x_end),))
        cur_ov_h = min(g["blend_ov_h"], th // 2)
        cur_ov_w = min(g["blend_ov_w"], tw // 2)
        w_h = torch.ones((th,), device=storage_device)
        w_w = torch.ones((tw,), device=storage_device)
        if cur_ov_h > 0:
            r = get_ramp(cur_ov_h)
            if y_idx > 0:
                w_h[:cur_ov_h] = r
            if y_end < h:
                w_h[-cur_ov_h:] = 1.0 - r
        if cur_ov_w > 0:
            r = get_ramp(cur_ov_w)
            if x_idx > 0:
                w_w[:cur_ov_w] = r
            if x_end < w:
                w_w[-cur_ov_w:] = 1.0 - r
        final_weight = w_h.view(1, 1, 1, -1, 1) * w_w.view(1, 1, 1, 1, -1)
        count[:, :, :, ys:ye, xs:xe] += final_weight
        tiles.append(dict(src=(y_idx, y_end, x_idx, x_end), ys=ys, ye=ye, xs=xs, xe=xe, th=th, tw=tw, td=td,
                          fw=final_weight))
    den = count.clamp(min=1e-6)
    # cells: rectangles between all tile edges; cover = tiles containing the cell, in tile order
    ybs = sorted(set([0, g["target_h"]] + [t["ys"] for t in tiles] + [t["ye"] for t in tiles]))
    xbs = sorted(set([0, g["target_w"]] + [t["xs"] for t in tiles] + [t["xe"] for t in tiles]))
    cells = []
    for i in range(len(ybs) - 1):
        for j in range(len(xbs) - 1):
            y0, y1, x0, x1 = ybs[i], ybs[i + 1], xbs[j], xbs[j + 1]
            cover = [k for k, t in enumerate(tiles) if t["ys"] <= y0 and t["ye"] >= y1 and t["xs"] <= x0 and t["xe"] >= x1]
            cells.append(dict(y0=y0, y1=y1, x0=x0, x1=x1, cover=cover))
    return tiles, den, cells


def _rt3_tiled_vae(x, vae_model, tile_size, tile_overlap, encode, rt3_out=None):
    """GPU replica of tiled_vae's multi-tile path. Returns None for the single-tile case (stock path)."""
    torch = _rt3_torch
    t_start = _rt3_time.time()
    g = _rt3_geometry(x, vae_model, tile_size, tile_overlap, encode)
    if g["h"] <= g["ti_h"] and g["w"] <= g["ti_w"]:
        return None
    processed = rt3_out == "processed"
    if processed and encode:
        raise ValueError("RT3: rt3_out='processed' is a decode option")
    if rt3_out not in (None, "raw", "processed"):
        raise ValueError("RT3: rt3_out must be None, 'raw' or 'processed', got %r" % (rt3_out,))
    dev = x.device
    storage_device = _rt3_storage_device()
    tiles, den_s, cells = _rt3_plan(g, encode, storage_device)
    target_d, target_h, target_w = g["target_d"], g["target_h"], g["target_w"]
    tchunk = _rt3_int_env("CMP50_RT3_TCHUNK", 4)
    # all (default): every open accumulator goes to pinned host memory after each tile, so the next tile decodes with
    # the stock VRAM peak (prod peak 19.5 of 19.9 GB); next: keep the cells the next tile needs on the card (fewer
    # copies, + ~T x 1.5 MB per open strip cell on the card during that decode); none: keep all on the card
    park = _rt3_os.environ.get("CMP50_RT3_PARK", "all")
    out_dtype = torch.float32 if processed else x.dtype

    def run(tile):
        tile = tile.contiguous()
        out = vae_model.encode(tile) if encode else vae_model.slicing_decode(tile)
        if out.ndim == 4:   # encode drops the time axis of a single-frame latent
            out = out.unsqueeze(2)
        return out

    cells_of = [[] for _ in tiles]
    for ci, c in enumerate(cells):
        for k in c["cover"]:
            cells_of[k].append(ci)
    stats = dict(tiles=len(tiles), cells=len(cells), d2h_bytes=0, parked_bytes=0, blend_s=0.0, run_s=0.0,
                 encode=bool(encode), processed=processed, park=park, out_dtype=str(out_dtype))
    on_cuda = dev.type == "cuda"
    if on_cuda or _rt3_os.environ.get("CMP50_RT3_CPU_STAGER") == "thread":
        stager = _Rt3Stager(dev, _rt3_int_env("CMP50_RT3_SLOT_MB", 64) << 20, _rt3_int_env("CMP50_RT3_SLOTS", 3))
    else:
        stager = _Rt3SyncStager()
    den = None
    fw_dev = {}
    acc = {}
    parked = {}
    out = None
    bar = ProgressBar(len(tiles))
    try:
        den = den_s.to(dev)

        def emit(ci, f0, f1, val_acc):
            c = cells[ci]
            val = val_acc / den[:, :, :, c["y0"]:c["y1"], c["x0"]:c["x1"]]
            val = val.to(dtype=x.dtype)
            if processed:
                val = val.float().add_(1.0).div_(2.0).clamp_(0.0, 1.0)
            stager.put(out[:, :, f0:f1, c["y0"]:c["y1"], c["x0"]:c["x1"]], val)

        def emit_zero(ci, f0, f1, b, ch):
            if f1 <= f0:
                return
            c = cells[ci]
            z = torch.zeros((b, ch, f1 - f0, c["y1"] - c["y0"], c["x1"] - c["x0"]), device=dev, dtype=torch.float32)
            emit(ci, f0, f1, z)

        for k, t in enumerate(tiles):
            y_idx, y_end, x_idx, x_end = t["src"]
            t0 = _rt3_time.time()
            tile_out = run(x[:, :, :, y_idx:y_end, x_idx:x_end])
            t1 = _rt3_time.time()
            stats["run_s"] += t1 - t0
            if tile_out.dim() != 5 or tuple(tile_out.shape[2:]) != (t["td"], t["th"], t["tw"]):
                raise _Rt3Fallback("tile %d output %s, predicted (.., %d, %d, %d)" % (
                    k, tuple(tile_out.shape), t["td"], t["th"], t["tw"]))
            if out is None:
                b, ch = tile_out.shape[0], tile_out.shape[1]
                out = torch.empty((b, ch, target_d, target_h, target_w), dtype=out_dtype)
                for ci, c in enumerate(cells):
                    if not c["cover"]:
                        emit_zero(ci, 0, target_d, b, ch)
            elif tuple(tile_out.shape[:2]) != (out.shape[0], out.shape[1]):
                raise _Rt3Fallback("tile %d batch/channels %s differ from the first tile" % (k, tuple(tile_out.shape[:2])))
            b, ch = out.shape[0], out.shape[1]
            valid_d = min(tile_out.shape[2], target_d)
            key = (t["th"], t["tw"], t["src"][0] > 0, t["src"][1] < g["h"], t["src"][2] > 0, t["src"][3] < g["w"])
            fw = fw_dev.get(key)
            if fw is None:
                fw = t["fw"].to(dev)
                fw_dev[key] = fw
            for ci in cells_of[k]:
                c = cells[ci]
                if ci in parked:
                    acc[ci] = parked.pop(ci).to(dev)
                elif c["cover"][0] == k and len(c["cover"]) > 1:
                    acc[ci] = torch.zeros((b, ch, target_d, c["y1"] - c["y0"], c["x1"] - c["x0"]),
                                          device=dev, dtype=torch.float32)
            for f0 in range(0, valid_d, tchunk):
                f1 = min(valid_d, f0 + tchunk)
                # == stock tile_out.float() (after the copy) then tile_out.mul_(final_weight), for these frames
                tw_ = tile_out[:, :, f0:f1].float().mul_(fw)
                for ci in cells_of[k]:
                    c = cells[ci]
                    part = tw_[:, :, :, c["y0"] - t["ys"]:c["y1"] - t["ys"], c["x0"] - t["xs"]:c["x1"] - t["xs"]]
                    if len(c["cover"]) == 1:
                        emit(ci, f0, f1, torch.zeros_like(part).add_(part))   # 0 + t*w, as result += tile_out
                    else:
                        acc[ci][:, :, f0:f1].add_(part)
                    part = None
                tw_ = None
            for ci in cells_of[k]:
                c = cells[ci]
                if len(c["cover"]) == 1:
                    emit_zero(ci, valid_d, target_d, b, ch)
                elif c["cover"][-1] == k:
                    a = acc.pop(ci)
                    for f0 in range(0, target_d, tchunk):
                        emit(ci, f0, min(target_d, f0 + tchunk), a[:, :, f0:min(target_d, f0 + tchunk)])
                    del a
            del tile_out
            if park in ("next", "all") and k + 1 < len(tiles):
                nxt = set(cells_of[k + 1]) if park == "next" else set()
                for ci in list(acc.keys()):
                    if ci not in nxt:
                        a = acc.pop(ci)
                        h_ = torch.empty(a.shape, dtype=a.dtype, pin_memory=on_cuda)
                        h_.copy_(a)
                        stats["parked_bytes"] += a.numel() * 4
                        parked[ci] = h_
                        del a
            stats["blend_s"] += _rt3_time.time() - t1
            bar.update(1)
        if acc or parked:
            raise RuntimeError("RT3: open cells left after the last tile: %s" % sorted(list(acc) + list(parked)))
        stager.flush()
    except _rt3_torch.cuda.OutOfMemoryError as e:
        acc.clear()
        parked.clear()
        raise _Rt3Fallback("out of memory in the RT3 blend: %s" % (str(e).splitlines()[0] if str(e) else "OOM"))
    finally:
        stager.close()
        fw_dev.clear()
        den = None
    stats["stager"] = type(stager).__name__
    stats["d2h_bytes"] = stager.bytes
    stats["d2h_copies"] = stager.copies
    stats["total_s"] = _rt3_time.time() - t_start
    RT3_LAST.clear()
    RT3_LAST.update(stats)
    _RT3_LOG.info("RT3 blend %s: %d tiles %d cells, run %.2fs blend %.2fs, d2h %.1f MB, parked %.1f MB",
                  "encode" if encode else "decode", len(tiles), len(cells), stats["run_s"], stats["blend_s"],
                  stats["d2h_bytes"] / 1e6, stats["parked_bytes"] / 1e6)
    out._rt3_mode = "processed" if processed else "raw"
    return out
# ==== end RT3-BLEND v1 =================================================================================================
