"""RT3 light CUDA checks (RTX 3070 on the PC; small tensors, < 1 GB of VRAM).

usage: python check_3070.py NODES_DIR TMP_DIR
  1. stock_lab_frame_strides (meta replay) == the strides of flat[s:s+1].to("cuda").clone() for the prod layouts
  2. fp32 -> fp16: CPU == CUDA == the stock cross-device x.to(dtype=fp16, device=cuda), all RNE ties in [0, 1] +- 1 ulp
  3. quant_u16 on CUDA == the stock numpy expression on the CPU for every u16 boundary k/65535 +- 1 ulp + random values
  4. image_scale_lanczos on CUDA == on the CPU (the CPU path equals stock ImageScaleBy, server test_lanczos_cpu)
  5. PinnedStager / RawWriter.put_gpu: bytes equal, throughput (GB/s), pageable copy for comparison
Negative controls: a stride replay without the meta step, round-to-zero fp16, quant with round(), a lanczos with one
coefficient off -> each must be detected.
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NODES, TMP = sys.argv[1], sys.argv[2]
sys.path.insert(0, NODES)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import rt3_core as C  # noqa: E402
import rt3_nodes as N  # noqa: E402

DEV = torch.device("cuda")
FAILS = []
if "--infer" in sys.argv:   # as ComfyUI executes nodes (RawWriter's thread, PinnedStager under inference mode)
    _IM = torch.inference_mode()
    _IM.__enter__()
print("inference_mode", torch.is_inference_mode_enabled())


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)
    if not ok:
        FAILS.append(name)


print("torch", torch.__version__, torch.cuda.get_device_name(0))

# ------------------------------------------------------------------ 1. strides
def stock_frame_cuda(x5):
    raw = x5.mul(2.0).sub(1.0)
    b, t, h, w, c = raw.shape
    flat = raw.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)
    return flat[1:2].to(device=DEV).clone()


T, H, W = 3, 36, 52
v = torch.rand((1, 3, T, H, W))
layouts = {
    "decoded (VAEDecodeTiled view)": v.movedim(1, -1),
    "decoded cropped": v.movedim(1, -1)[:, :, :32, :48, :],
    "reference (ImageScaleBy view)": torch.rand((T, 3, H, W)).movedim(1, -1).unsqueeze(0),
    "contiguous NHWC": torch.rand((1, T, H, W, 3)),
}
for name, x5 in layouts.items():
    want = tuple(stock_frame_cuda(x5).stride())
    got = N.stock_lab_frame_strides(x5)
    naive = tuple(x5[0, 1].permute(2, 0, 1).contiguous().unsqueeze(0).stride())
    check("strides %s" % name, got == want, "stock %s replay %s (plain contiguous %s)" % (want, got, naive))
naive_differs = any(tuple(stock_frame_cuda(x5).stride()) != tuple(x5[0, 1].permute(2, 0, 1).contiguous().unsqueeze(0).stride())
                    for x5 in layouts.values())
check("strides negative control: plain .contiguous() differs for some layout", naive_differs)

# ------------------------------------------------------------------ 2. fp32 -> fp16
h = torch.arange(0, 0x3C01, dtype=torch.int32).to(torch.int16).view(torch.float16).float()   # all fp16 in [0, 1]
mid = ((h[:-1].double() + h[1:].double()) / 2).float()                                       # the RNE ties
cand = torch.cat([h, mid])
bits = cand.view(torch.int32)
x = torch.cat([cand, (bits + 1).view(torch.float32), (bits - 1).abs().view(torch.float32), torch.rand(4_000_000)])
x = x[(x >= 0) & (x <= 1)]
cpu16 = x.to(torch.float16)
gpu16 = x.to(DEV).to(torch.float16).cpu()
cross = x.to(dtype=torch.float16, device=DEV).cpu()
eq = torch.equal(cpu16.view(torch.int16), gpu16.view(torch.int16)) and torch.equal(cpu16.view(torch.int16), cross.view(torch.int16))
check("fp32->fp16 CPU == CUDA == cross-device .to(fp16, cuda)", eq, "%d values" % x.numel())
trunc = (x.view(torch.int32) & ~0x1FFF).view(torch.float32).to(torch.float16)
check("fp16 negative control: truncation differs", not torch.equal(trunc.view(torch.int16), cpu16.view(torch.int16)))

# ------------------------------------------------------------------ 3. quant_u16
k = torch.arange(0, 65536, dtype=torch.float64)
b32 = (k / 65535).float()
bb = b32.view(torch.int32)
q_in = torch.cat([b32, (bb + 1).view(torch.float32), (bb - 1).clamp(min=0).view(torch.float32),
                  ((k + 0.5) / 65535).float(), torch.rand(2_000_000), torch.tensor([-0.5, 1.5, 0.0, 1.0])])
ref_q = (q_in.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
got_q = C.quant_u16(q_in.to(DEV)).cpu().numpy()
check("quant_u16 CUDA == stock numpy expression", np.array_equal(ref_q, got_q), "%d values" % q_in.numel())
bad_q = (q_in.to(DEV).float() * 65535).clamp(0, 65535).round().to(torch.int32).to(torch.uint16).cpu().numpy()
check("quant negative control: round() differs", not np.array_equal(ref_q, bad_q))

# ------------------------------------------------------------------ 4. lanczos CUDA == CPU
g = torch.Generator().manual_seed(5)
img = torch.rand((2, 360, 640, 3), generator=g)
img = img.contiguous()
out_cpu = C.image_scale_lanczos(img, 2.0, torch.device("cpu"))
t0 = time.time()
out_gpu = C.image_scale_lanczos(img, 2.0, DEV)
torch.cuda.synchronize()
dt = time.time() - t0
same = out_cpu.shape == out_gpu.shape and torch.equal(out_cpu.contiguous().view(torch.int32), out_gpu.contiguous().view(torch.int32))
check("lanczos CUDA == CPU", same and out_gpu.stride() == out_cpu.stride(), "%s stride %s, %.3fs" % (tuple(out_gpu.shape), out_gpu.stride(), dt))
ks, idx, kk = C.pil_lanczos_tables(640, 1280, DEV)
orig = kk.clone()
kk[5, 0] += 1 << 14   # (+1 flips ~1 element in 66M on real frames, server test; here a visible step)
bad = C.image_scale_lanczos(img, 2.0, DEV)
kk.copy_(orig)
check("lanczos negative control: one coefficient +2^14 differs", not torch.equal(bad.contiguous().view(torch.int32), out_cpu.contiguous().view(torch.int32)))

# ------------------------------------------------------------------ 5. staging + raw writer
n_mb = 128
src = torch.randint(0, 65535, ((n_mb << 20) // 2,), dtype=torch.int32, device=DEV).to(torch.uint16)   # n_mb MB
dst = torch.empty(src.shape, dtype=torch.uint16)
torch.cuda.synchronize()
st = C.PinnedStager(DEV, slot_bytes=64 << 20, slots=3)
for rep in range(2):   # rep 0 allocates the pinned slots (cudaHostAlloc), rep 1 is timed
    dst.zero_()
    t0 = time.time()
    for i in range(0, src.numel(), (32 << 20) // 2):
        st.put(dst[i:i + (32 << 20) // 2], src[i:i + (32 << 20) // 2])
    st.flush()
    dt_st = time.time() - t0
pin = torch.empty(src.shape, dtype=torch.uint16, pin_memory=True)
t0 = time.time()
pin.copy_(src, non_blocking=True)
torch.cuda.synchronize()
print("INFO direct D2H into pinned %.2f GB/s" % (src.numel() * 2 / (time.time() - t0) / 1e9))
check("PinnedStager bytes", torch.equal(dst.view(torch.int16), src.cpu().view(torch.int16)), "%.2f GB/s" % (src.numel() * 2 / dt_st / 1e9))
t0 = time.time()
for i in range(0, src.numel(), (32 << 20) // 2):
    dst[i:i + (32 << 20) // 2].copy_(src[i:i + (32 << 20) // 2])
torch.cuda.synchronize()
dt_pg = time.time() - t0
print("INFO pageable copy_ %.2f GB/s, pinned stager %.2f GB/s" % (src.numel() * 2 / dt_pg / 1e9, src.numel() * 2 / dt_st / 1e9))

os.makedirs(TMP, exist_ok=True)
os.environ["CMP50_RT3_RAW_ROOTS"] = TMP
N.check_base = os.path.abspath   # the server rule wants POSIX absolute paths; the writer is what is tested here
Hh, Ww, nf = 270, 480, 24
frames = torch.randint(0, 65535, (nf, Hh, Ww, 3), dtype=torch.int32, device=DEV).to(torch.uint16)
w = N.RawWriter(os.path.join(TMP, "g1"), Hh, Ww, 60.0, device=DEV)
t0 = time.time()
for i in range(0, nf, 3):
    w.put_gpu(frames[i:i + 3].clone())
info = w.close()
dt = time.time() - t0
data = open(os.path.join(TMP, "g1.rgb48"), "rb").read()
want = frames.cpu().numpy().astype("<u2").tobytes()
check("RawWriter.put_gpu bytes", data == want and info["frames"] == nf, "%d bytes, %.1f MB/s incl. disk" % (len(data), len(data) / dt / 1e6))
for f in ("g1.rgb48", "g1.json"):
    os.remove(os.path.join(TMP, f))

print("RESULT %s (%d fails: %s)" % ("PASS" if not FAILS else "FAIL", len(FAILS), ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
