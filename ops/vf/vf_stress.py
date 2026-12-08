#!/usr/bin/env python3
"""vf_stress.py UUID CAP CORE SECONDS - deterministic compute stress for a V/F point (one card, CUDA_VISIBLE_DEVICES set).
1) at the OLD point 1970/+200: reference outputs of fixed workloads (heavy: fp16 GEMM 8192^3 on tensor cores, fp16 conv3d
   128->128 3x3x3 with deterministic cuDNN, int8 GEMM if supported; light: small fp16 GEMM 1024^3 with idle gaps, so
   the card sits at the top clock instead of the power cap); a 40 s baseline loop at the old point must give 0 mismatches
   (proves the workloads are deterministic) and a flipped-bit copy must be caught (comparator control);
2) at CAP/+CORE: loop SECONDS, every output compared bit-exactly (torch.equal on the card) with its reference;
3) prints STRESS lines with counts, clocks, power; exit 0 only if baseline 0, control caught, new point 0 mismatches.
The caller restores/keeps the V/F point; this script leaves the card at CAP/+CORE."""
import os
import subprocess
import sys
import time

import torch

UUID, CAP, CORE, SECS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
VF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vfcard.py")
dev = torch.device("cuda:0")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False


def vf(cap, core):
    out = subprocess.run(["python3", VF, "set", UUID, str(cap), str(core)], capture_output=True, text=True)
    print("VF", out.stdout.strip(), out.stderr.strip(), flush=True)
    if out.returncode != 0:
        raise SystemExit("vf set failed")


def smi():
    q = subprocess.run(["nvidia-smi", "-i", UUID, "--query-gpu=clocks.sm,power.draw,clocks_event_reasons.sw_power_cap,temperature.gpu",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return q


g = torch.Generator(device="cpu").manual_seed(1234)
A = (torch.randn(8192, 8192, generator=g) * 0.05).half().to(dev)
B = (torch.randn(8192, 8192, generator=g) * 0.05).half().to(dev)
a1 = (torch.randn(1024, 1024, generator=g) * 0.05).half().to(dev)
b1 = (torch.randn(1024, 1024, generator=g) * 0.05).half().to(dev)
X = (torch.randn(1, 128, 6, 180, 320, generator=g) * 0.5).half().to(dev)
Wc = (torch.randn(128, 128, 3, 3, 3, generator=g) * 0.02).half().to(dev)
Ai = torch.randint(-127, 127, (8192, 8192), generator=g, dtype=torch.int8).to(dev)
Bi = torch.randint(-127, 127, (8192, 8192), generator=g, dtype=torch.int8).to(dev)


def w_gemm():
    return A @ B


def w_conv():
    return torch.nn.functional.conv3d(X, Wc, padding=1)


def w_int8():
    return torch._int_mm(Ai, Bi)


def w_small():
    return a1 @ b1


work = {"gemm16": w_gemm, "conv3d16": w_conv, "int8mm": w_int8, "small16": w_small}
vf(1970, 200)
refs = {}
for k, f in list(work.items()):
    try:
        refs[k] = f()
        torch.cuda.synchronize()
    except Exception as e:  # int8 may be unsupported on this build
        print("SKIP workload %s: %s" % (k, str(e)[:200]), flush=True)
        del work[k]
print("workloads:", list(work), flush=True)

# comparator control: one flipped bit in a copy must be caught
for k in work:
    c = refs[k].clone().view(-1)
    v = c.view(torch.int16) if c.dtype == torch.float16 else c.view(torch.int32)
    v[12345] ^= 1
    caught = not torch.equal(c.view_as(refs[k]), refs[k])
    print("CONTROL flipped bit in %s caught=%s" % (k, caught), flush=True)
    if not caught:
        raise SystemExit("comparator control failed")


def loop(secs, tag):
    t_end = time.time() + secs
    n = {k: 0 for k in work}
    bad = {k: 0 for k in work}
    samples = []
    phase = 0
    while time.time() < t_end:
        phase += 1
        heavy = (phase % 3) != 0  # 2 heavy rounds, then 1 light round with gaps (top clock, low voltage)
        for k, f in work.items():
            if (k == "small16") == heavy:
                continue
            reps = 1 if heavy else 50
            for _ in range(reps):
                y = f()
                if not heavy:
                    torch.cuda.synchronize()
                    time.sleep(0.004)
                n[k] += 1
                if not torch.equal(y, refs[k]):
                    bad[k] += 1
        torch.cuda.synchronize()
        if phase % 6 == 0:
            samples.append(smi())
    print("STRESS %s runs=%s mismatches=%s" % (tag, n, bad), flush=True)
    for s in samples[:: max(1, len(samples) // 8)]:
        print("   smi %s: %s" % (tag, s), flush=True)
    return sum(bad.values())


base_bad = loop(40, "baseline_1970_+200")
vf(CAP, CORE)
new_bad = loop(SECS, "new_%d_+%d" % (CAP, CORE))
ok = base_bad == 0 and new_bad == 0
print("STRESS_VERDICT %s baseline_bad=%d new_bad=%d" % ("PASS" if ok else "FAIL", base_bad, new_bad), flush=True)
sys.exit(0 if ok else 1)
