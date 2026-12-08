"""RT3 CPU gate: rt3_core.image_scale_lanczos == stock ImageScaleBy(lanczos) (Pillow) bit for bit.

usage: python test_lanczos_cpu.py CODE_DIR [VIDEO] [NFRAMES]
CPU only (CUDA_VISIBLE_DEVICES=). Prints PASS/FAIL lines and a final RESULT line; exit 0 only when every check
passed, including the negative controls (a mutated implementation MUST be caught).
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from PIL import Image
import PIL

CODE = sys.argv[1]
VIDEO = sys.argv[2] if len(sys.argv) > 2 else "/data/ep01/wan/040/master.mov"
NFR = int(sys.argv[3]) if len(sys.argv) > 3 else 6
sys.path.insert(0, CODE)
import rt3_core as R  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- stock code, verbatim from comfy/utils.py + nodes.py
def stock_lanczos(samples, width, height):
    if samples.ndim == 4:
        samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    images = [Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8)) for image in samples]
    images = [image.resize((width, height), resample=Image.Resampling.LANCZOS) for image in images]
    images = [torch.from_numpy(t).movedim(-1, 0) if (t := np.array(image).astype(np.float32) / 255.0).ndim == 3 else torch.from_numpy(t) for image in images]
    result = torch.stack(images)
    return result.to(samples.device, samples.dtype)


def stock_image_scale_by(image, scale_by):
    samples = image.movedim(-1, 1)
    width = round(samples.shape[3] * scale_by)
    height = round(samples.shape[2] * scale_by)
    s = stock_lanczos(samples, width, height)   # common_upscale(..., "lanczos", "disabled") for 4-D input
    s = s.movedim(1, -1)
    return s


def same(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride() and torch.equal(a, b))


def diff_info(a, b):
    if a.shape != b.shape:
        return "shape %s vs %s" % (tuple(a.shape), tuple(b.shape))
    d = (a.double() - b.double()).abs()
    return "max|d| %.3g ndiff %d/%d strides %s vs %s" % (float(d.max()), int((d > 0).sum()), d.numel(), a.stride(), b.stride())


def run_case(name, image, scale):
    t0 = time.time()
    ref = stock_image_scale_by(image, scale)
    t1 = time.time()
    got = R.image_scale_lanczos(image, scale, "cpu", chunk=2)
    t2 = time.time()
    ok = got is not None and same(got, ref)
    check("lanczos " + name, ok, "%s x%.3g -> %s | stock %.2fs rt3-cpu %.2fs | %s" % (
        tuple(image.shape), scale, tuple(ref.shape), t1 - t0, t2 - t1, "" if ok else diff_info(got, ref)))
    return ref


def video_frames(path, n):
    import av
    out24, out48 = [], []
    with av.open(path) as c:
        st = c.streams.video[0]
        for i, fr in enumerate(c.decode(st)):
            if i >= n:
                break
            out24.append(torch.from_numpy(fr.to_ndarray(format="rgb24")).float() / 255.0)
            u16 = fr.to_ndarray(format="rgb48le").astype(np.float32)
            out48.append(torch.from_numpy(u16) / 65535.0)
    return torch.stack(out24), torch.stack(out48)


print("versions: PIL %s numpy %s torch %s" % (PIL.__version__, np.__version__, torch.__version__))
print("rt3_core:", os.path.realpath(R.__file__))

# 1) real frames of the shot, both float flavours ComfyUI produces (k/255 for 8-bit sources, continuous for others)
if os.path.exists(VIDEO):
    f24, f48 = video_frames(VIDEO, NFR)
    print("video %s: %d frames %s" % (VIDEO, f24.shape[0], tuple(f24.shape[1:])))
    ref24 = run_case("video-rgb24/255", f24.contiguous(), 2.0)
    run_case("video-rgb48/65535", f48.contiguous(), 2.0)
else:
    check("video present", False, VIDEO)
    ref24 = None

# 2) synthetic: ringing (clip8 below 0 / above 255), out-of-range floats, k/255 boundaries, odd/down/non-integer scales
g = torch.Generator().manual_seed(1234)
H, W = 90, 160
checker = ((torch.arange(H)[:, None] // 3 + torch.arange(W)[None, :] // 3) % 2).float()
impulse = torch.zeros(H, W)
impulse[::7, ::11] = 1.0
synth = torch.stack([
    torch.rand(H, W, 3, generator=g) * 1.2 - 0.1,
    checker[..., None].expand(H, W, 3).clone(),
    impulse[..., None].expand(H, W, 3).clone(),
    (torch.randint(0, 256, (H, W, 3), generator=g).float() / 255.0),
    torch.ones(H, W, 3), torch.zeros(H, W, 3),
]).contiguous()
run_case("synthetic x2", synth, 2.0)
run_case("synthetic odd x2", synth[:, :37, :23].contiguous(), 2.0)
run_case("synthetic down x0.33", synth, 0.33)
run_case("synthetic x1.5", synth, 1.5)
run_case("synthetic x1 (no resize, quantization only)", synth, 1.0)
run_case("synthetic width-only", synth[:, :40].contiguous(), 1.25)

# 3) a non-contiguous input view (ImageFromBatch slices / permuted tensors)
nc = synth.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
run_case("non-contiguous input", nc, 2.0)

# 4) quantizers against numpy
x = torch.cat([torch.rand(100000, generator=g) * 1.4 - 0.2, torch.arange(256).float() / 255.0,
               torch.arange(65536).float() / 65535.0, torch.tensor([0.0, 1.0, -0.0, 0.5, 1.0 - 2 ** -24])])
q8 = R.quant_u8(x).numpy()
q8ref = np.clip(255. * x.numpy(), 0, 255).astype(np.uint8)
check("quant_u8 == numpy", np.array_equal(q8, q8ref), "n=%d" % x.numel())
lut = R.u8_to_f32(torch.arange(256, dtype=torch.uint8)).numpy()
check("u8_to_f32 == numpy /255", np.array_equal(lut, np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0))
q16 = R.quant_u16(x).numpy()
q16ref = R.quant_u16_ref_numpy(x)
check("quant_u16 == stock expression", q16.dtype == np.uint16 and np.array_equal(q16, q16ref), "n=%d" % x.numel())

# 5) negative controls: each mutation MUST be caught on the real frames (or synthetic when no video)
probe = f24.contiguous() if ref24 is not None else synth
probe_ref = ref24 if ref24 is not None else stock_image_scale_by(synth, 2.0)


def mutated(fn_patch, label):
    saved = R.pil_lanczos_tables
    saved_tables = dict(R._TABLES)
    R._TABLES.clear()
    try:
        fn_patch()
        got = R.image_scale_lanczos(probe, 2.0, "cpu", chunk=2)
        caught = not same(got, probe_ref)
        check("negative control caught: " + label, caught, "" if not caught else diff_info(got, probe_ref))
    finally:
        R.pil_lanczos_tables = saved
        R._TABLES.clear()
        R._TABLES.update(saved_tables)


def patch_coeff():
    orig = R.pil_lanczos_tables

    def p(i, o, d):
        k, idx, kk = orig(i, o, d)
        kk = kk.clone()
        kk[o // 2, 2] += 1          # one integer coefficient of one output column, off by one
        return k, idx, kk
    R.pil_lanczos_tables = p


def patch_shift():
    orig = R.pil_lanczos_tables

    def p(i, o, d):
        k, idx, kk = orig(i, o, d)
        return k, (idx + 1).clamp_(max=i - 1), kk   # taps shifted by one source pixel
        # (the clamp keeps indices valid; the result must differ)
    R.pil_lanczos_tables = p


mutated(patch_coeff, "one coefficient +1")
mutated(patch_shift, "taps shifted by 1 px")

# a float-domain variant that is close but not Pillow: bicubic antialias resize (must differ)
alt = torch.nn.functional.interpolate(probe.movedim(-1, 1), scale_factor=2.0, mode="bicubic", antialias=True)
alt = R.u8_to_f32(R.quant_u8(alt.clamp(0, 1))).movedim(1, -1)
check("negative control caught: bicubic instead of lanczos", not torch.equal(alt.contiguous(), probe_ref.contiguous()))
# quant_u8 with rounding instead of truncation must differ from numpy on the probe values
q_round = torch.clamp(torch.round(x * 255.0), 0, 255).to(torch.uint8).numpy()
check("negative control caught: round instead of truncate", not np.array_equal(q_round, q8ref))

print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), ",".join(FAILS)))
sys.exit(0 if not FAILS else 1)
