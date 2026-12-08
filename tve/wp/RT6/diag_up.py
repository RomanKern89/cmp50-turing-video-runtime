import os, sys
sys.path.insert(0, r"G:/PearlCoin/cmp50-studio/tve/rt6")
os.environ["TVE6_CUBIN"] = os.path.abspath(sys.argv[1])
import torch
import tve6, up_fold as U
dev = torch.device("cuda"); CL = torch.channels_last_3d
torch.manual_seed(77)
c, n, h, w, sig, tr = 128, 128, 5, 7, ((0, 0), (0, 0), (0, 0)), 1
w1 = torch.randn(4 * tr * c, c, 1, 1, 1, dtype=torch.float64) / c ** 0.5
b1 = torch.randn(4 * tr * c, dtype=torch.float64) * 0.1
w3 = torch.randn(n, c, 3, 3, 3, dtype=torch.float64) / (27 * c) ** 0.5
b3 = torch.randn(n, dtype=torch.float64) * 0.1
wc, bc = U.fold_weights(w1, b1, w3, b3, tr, sig)
wc16 = U.round_fp16(wc, "rn")
x16 = torch.randn(c, h, w, dtype=torch.float64).to(torch.float16)
pf = U.pad_frame(x16.double())
ref = U.fold_conv([pf], wc16, bc)
ref32 = U.fold_conv([pf.float()], wc16.float(), bc.float()).double()
t = torch.empty((1, c, 1, h + 2, w + 2), dtype=torch.float16, device=dev, memory_format=CL); t.copy_(pf[None, :, None].half())
tab = wc16.half().reshape(4, n, c // 32, 32, 1, 2, 2).permute(0, 1, 4, 2, 5, 6, 3).contiguous().to(dev)
btab = bc.float().reshape(4, 4, n).contiguous().to(dev)
out = torch.empty((1, n, 1, 2 * h, 2 * w), dtype=torch.float16, device=dev, memory_format=CL)
tve6.up_conv([t], tab, btab, out); torch.cuda.synchronize()
y = out[0, :, 0].double().cpu()
r16 = ref.half().double()
def ulp(v):
    a = v.abs().clamp(min=2.0 ** -14)
    return 2.0 ** (torch.floor(torch.log2(a)) - 10)
d = (y - ref).abs(); du = d / ulp(ref)
i = int(du.argmax()); idx = torch.unravel_index(torch.tensor(i), d.shape)
print("ref absmax", ref.abs().max().item(), "max err ulps", du.max().item(), "at", [int(v) for v in idx],
      "ref", ref.flatten()[i].item(), "kernel", y.flatten()[i].item(), "ref32", ref32.flatten()[i].item())
print("kernel vs fp16(ref): mismatches", int((y != r16).sum()), "of", y.numel(), "; >1ulp:", int((du > 1.0001).sum()))
print("kernel vs fp16(ref32):", int((y != ref32.half().double()).sum()))
# by phase
for a in range(2):
    for b in range(2):
        dd = du[:, a::2, b::2]
        print("phase", a, b, "max ulps", dd.max().item(), "mismatch", int((y[:, a::2, b::2] != r16[:, a::2, b::2]).sum()))
