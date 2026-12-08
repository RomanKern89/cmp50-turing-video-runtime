"""RT6 / V2 proof on the CPU in float64: the folded upsampler (up_fold.FoldStream, low-res 2x2 per phase + border biases +
low-res cache ring) against the unfolded Upsample3D (up_fold.ref_upsample = expansion, shuffle, drop_head, causal conv
over the whole video), with vae.py's call patterns, random and real weights; negative controls with error localisation;
decoder FLOP table; fp16 analysis (rounding as on the GPU paths, accumulation emulated in fp64).
usage: fold_test.py [WEIGHTS.safetensors] [--quick] [--json OUT.json]
Prints FOLD_TEST_PASS / FOLD_TEST_FAIL as the last verdict line.
"""
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import up_fold as U  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
D = torch.float64
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
WEIGHTS = ARGS[0] if ARGS else None
QUICK = "--quick" in sys.argv
JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
EXACT_REL = 1e-12      # fp64 rounding level for "exact" (relative to max |ref|)
FAULT_REL = 1e-6       # a negative control must exceed this
results = {"exact": [], "neg": [], "fp16": [], "flops": None}
ok_all = True


def rnd_weights(c, tr, gen):
    w1 = torch.randn(4 * tr * c, c, 1, 1, 1, generator=gen, dtype=D) / math.sqrt(c)
    b1 = torch.randn(4 * tr * c, generator=gen, dtype=D) * 0.3
    w3 = torch.randn(c, c, 3, 3, 3, generator=gen, dtype=D) / math.sqrt(27 * c)
    b3 = torch.randn(c, generator=gen, dtype=D) * 0.3
    return w1, b1, w3, b3


def real_weights(path):
    from safetensors.torch import load_file
    sd = load_file(path)
    out = {}
    for blk, tr in ((0, 2), (1, 2), (2, 1)):
        pre = "decoder.up_blocks.%d.upsamplers.0." % blk
        out[blk] = (sd[pre + "upscale_conv.weight"], sd[pre + "upscale_conv.bias"],
                    sd[pre + "conv.weight"], sd[pre + "conv.bias"], tr)
    return out


def run_pattern(stream, x, pattern):
    """Feed the low-res video x (C, F, h, w) through the stream in vae.py's call pattern; returns (N, T, 2h, 2w)."""
    outs = []
    f = x.shape[1]
    if pattern == "disabled":                    # one call, nothing cached (MemoryState.DISABLED)
        outs += stream.run(x, U.DISABLED)
    elif pattern == "init_whole":                # one call, INITIALIZING (slicing_decode with a single slice)
        outs += stream.run(x, U.INIT)
    elif pattern.startswith("run:"):             # Upsample3D.run over slices, e.g. run:2,1,1 (first slice INIT)
        sizes = [int(s) for s in pattern[4:].split(",")]
        k = 0
        for i, s in enumerate(sizes):
            outs += stream.run(x[:, k:k + s], U.INIT if i == 0 else U.ACTIVE)
            k += s
        assert k == f, (k, f)
    elif pattern == "frames":                    # Upsample3D.frames one input frame at a time (decoder up_block 1)
        for i in range(f):
            outs += stream.frames(x[:, i:i + 1], U.INIT if i == 0 else U.ACTIVE)
    elif pattern == "run1":                      # Upsample3D.run on 1-frame sources (decoder up_block 2 via _tail)
        for i in range(f):
            outs += stream.run(x[:, i:i + 1], U.INIT if i == 0 else U.ACTIVE)
    else:
        raise ValueError(pattern)
    return torch.stack(outs, dim=1)


def rel_err(a, ref):
    d = (a - ref).abs()
    return (d.max() / ref.abs().max()).item(), d


def check_exact(tag, w, x, pattern):
    global ok_all
    w1, b1, w3, b3, tr = w
    ref = U.ref_upsample(x, w1.to(D), b1.to(D), w3.to(D), b3.to(D), tr)
    st = U.FoldStream(w1, b1, w3, b3, tr)
    t0 = time.time()
    out = run_pattern(st, x, pattern)
    dt = time.time() - t0
    if out.shape != ref.shape:
        print("EXACT %-34s %-12s SHAPE MISMATCH %s vs %s FAIL" % (tag, pattern, tuple(out.shape), tuple(ref.shape)))
        ok_all = False
        return
    r, _ = rel_err(out, ref)
    ok = r <= EXACT_REL
    ok_all &= ok
    sigs = sorted(set(st.sigs))
    print("EXACT %-34s %-12s out %s rel_max %.2e (%s) sigs %d  %.1fs" % (
        tag, pattern, tuple(out.shape), r, "PASS" if ok else "FAIL", len(sigs), dt), flush=True)
    results["exact"].append({"tag": tag, "pattern": pattern, "shape": list(out.shape), "rel_max": r, "ok": ok,
                             "signatures": [list(map(list, s)) for s in sigs]})


def check_fault(tag, w, x, pattern, fault, where):
    """A negative control must break equality; ``where`` names the region the error must be confined to."""
    global ok_all
    w1, b1, w3, b3, tr = w
    ref = U.ref_upsample(x, w1.to(D), b1.to(D), w3.to(D), b3.to(D), tr)
    out = run_pattern(U.FoldStream(w1, b1, w3, b3, tr, fault=fault), x, pattern)
    r, d = rel_err(out, ref)
    scale = ref.abs().max()
    n, t, hh, ww = d.shape
    info = ""
    ok = r > FAULT_REL
    if where == "edges":
        m = torch.zeros(hh, ww, dtype=torch.bool)
        m[0, :] = m[-1, :] = True
        m[:, 0] = m[:, -1] = True
        inner = (d[:, :, ~m].max() / scale).item()
        edge = (d[:, :, m].max() / scale).item()
        ok = ok and inner <= EXACT_REL and edge > FAULT_REL
        info = "interior %.1e edge %.1e" % (inner, edge)
    elif where.startswith("frames:"):
        bad = [int(v) for v in where[7:].split(",")]
        per = [(d[:, i].max() / scale).item() for i in range(t)]
        inside = max(per[i] for i in bad)
        outside = max([per[i] for i in range(t) if i not in bad] or [0.0])
        ok = ok and inside > FAULT_REL and outside <= EXACT_REL
        info = "per-frame rel " + " ".join("%.0e" % v for v in per)
    ok_all &= ok
    print("NEG   %-34s %-12s fault %-12s rel_max %.2e %s (%s)" % (tag, pattern, fault, r, info,
                                                                   "PASS: broke as expected" if ok else "FAIL"),
          flush=True)
    results["neg"].append({"tag": tag, "pattern": pattern, "fault": fault, "rel_max": r, "where": where,
                           "info": info, "ok": ok})


def h16(t):
    return t.to(torch.float16).to(D)


def _pattern_rms(d):
    """RMS of the 2x2-periodic (phase-locked) part of an error map (N, T, 2h, 2w): per channel and output phase the mean
    error, minus its mean over the 4 phases. A fixed checkerboard shows up here, white rounding noise averages out."""
    m = torch.stack([d[:, :, a::2, b::2].mean(dim=(1, 2, 3)) for a in range(2) for b in range(2)], dim=1)
    return (m - m.mean(dim=1, keepdim=True)).pow(2).mean().sqrt().item()


def fp16_analysis(tag, w, x16):
    """Module output of both fp16 paths against the fp64 value of the same stored weights and fp16 input.
    unfolded (GPU today): E = fp16(W1 x + b1) [cuDNN, fp32 acc], out = fp16(W3 * E + b3) [TVE, fp32 acc]
    folded: Wc = fp16(composite of the fp16 weights, computed wide), Bc kept fp32, out = fp16(Wc * x + Bc).
    'int' = before the final fp16 rounding of the output (the path's own error), 'out' = after it (what the next layer
    reads). 'pat' = RMS of the 2x2 phase-locked error component (checkerboard risk)."""
    w1, b1, w3, b3, tr = w
    w1d, b1d, w3d, b3d = (v.to(D) for v in (w1, b1, w3, b3))
    xd = x16.to(D)
    ref = U.ref_upsample(xd, w1d, b1d, w3d, b3d, tr)
    # unfolded fp16 path
    c = xd.shape[0]
    e = torch.nn.functional.conv3d(xd[None], w1d.reshape(w1d.shape[0], c, 1, 1, 1), b1d)
    e = h16(e)
    _, _, f, h, ww = e.shape
    e = e.view(1, 2, 2, tr, c, f, h, ww).permute(0, 4, 5, 3, 6, 1, 7, 2).reshape(1, c, f * tr, 2 * h, 2 * ww)
    if tr == 2:
        e = torch.cat((e[:, :, :1], e[:, :, 2:]), dim=2)
    ep = torch.cat((e[:, :, :1], e[:, :, :1], e), dim=2)
    orig_int = torch.nn.functional.conv3d(ep, w3d, b3d, padding=(0, 1, 1))[0]
    orig = h16(orig_int)
    # folded fp16 path: composites rounded to fp16, border biases fp32
    st = U.FoldStream(w1d, b1d, w3d, b3d, tr)
    real_comp = st._composite
    comp_cache = {}

    def comp16(sig):
        key = (sig, ROUND[0])
        if key not in comp_cache:
            wc, bc = real_comp(sig)
            comp_cache[key] = (U.round_fp16(wc, ROUND[0]), bc.to(torch.float32).to(D))
        return comp_cache[key]
    st._composite = comp16
    ROUND = ["rn"]
    fold_int = run_pattern(st, xd, "disabled")
    fold = h16(fold_int)
    ROUND[0] = "sum"
    st.sigs = []
    folds_int = run_pattern(st, xd, "disabled")
    folds = h16(folds_int)
    wc_all = torch.cat([real_comp(s)[0].flatten() for s in set(st.sigs)])
    sub = ((wc_all.abs() < 2.0 ** -14) & (wc_all != 0)).double().mean().item()
    zero16 = ((h16(wc_all) == 0) & (wc_all != 0)).double().mean().item()
    rref = ref.pow(2).mean().sqrt().item()
    floor = (h16(ref) - ref).pow(2).mean().sqrt().item() / rref   # rounding the exact result once: the fp16 floor

    def stats(o):
        d = o - ref
        rms = d.pow(2).mean().sqrt().item()
        return {"rel_rms": rms / rref, "max_abs": d.abs().max().item(), "pat_rel": _pattern_rms(d) / rref,
                "psnr_peak": 20 * math.log10(ref.abs().max().item() / max(rms, 1e-300))}
    so, sf, soi, sfi = stats(orig), stats(fold), stats(orig_int), stats(fold_int)
    ss, ssi = stats(folds), stats(folds_int)
    row = {"tag": tag, "shape": list(ref.shape), "ref_rms": rref, "fp16_floor_rel_rms": floor,
           "orig": so, "fold": sf, "orig_int": soi, "fold_int": sfi, "fold_sum": ss, "fold_sum_int": ssi,
           "wc_absmax": wc_all.abs().max().item(), "wc_subnormal_frac": sub, "wc_flush_to_zero_frac": zero16,
           "ratio_rms_fold_over_orig": sf["rel_rms"] / so["rel_rms"],
           "ratio_int_fold_over_orig": sfi["rel_rms"] / soi["rel_rms"]}
    results["fp16"].append(row)
    print("FP16  %-34s floor %.2e | out: unfolded %.3e folded %.3e (x%.3f) | int: unfolded %.3e folded %.3e (x%.3f) "
          "| pat: unfolded %.1e folded %.1e | max: %.2e / %.2e | psnr %.1f / %.1f dB | |Wc|max %.3g sub %.1e ftz %.1e" % (
              tag, floor, so["rel_rms"], sf["rel_rms"], row["ratio_rms_fold_over_orig"], soi["rel_rms"],
              sfi["rel_rms"], row["ratio_int_fold_over_orig"], soi["pat_rel"], sfi["pat_rel"], so["max_abs"],
              sf["max_abs"], so["psnr_peak"], sf["psnr_peak"], row["wc_absmax"], sub, zero16), flush=True)
    print("FP16s %-34s sum-preserving rounding: out %.3e (x%.3f vs unfolded) int %.3e (x%.3f) pat %.1e max %.2e" % (
        tag, ss["rel_rms"], ss["rel_rms"] / so["rel_rms"], ssi["rel_rms"], ssi["rel_rms"] / soi["rel_rms"],
        ssi["pat_rel"], ss["max_abs"]), flush=True)
    return row


def ramp(c, f, h, w, gen, scale):
    """Smooth activations: per channel a plane over the frame plus a slow temporal drift (gradient / banding test)."""
    a = torch.randn(c, 1, 1, 1, generator=gen, dtype=D)
    by = torch.randn(c, 1, 1, 1, generator=gen, dtype=D)
    bx = torch.randn(c, 1, 1, 1, generator=gen, dtype=D)
    bt = torch.randn(c, 1, 1, 1, generator=gen, dtype=D) * 0.1
    yy = torch.linspace(-1, 1, h, dtype=D)[None, None, :, None]
    xx = torch.linspace(-1, 1, w, dtype=D)[None, None, None, :]
    tt = torch.arange(f, dtype=D)[None, :, None, None]
    return ((a + by * yy + bx * xx + bt * tt) * scale).to(torch.float16)


def main():
    global ok_all
    gen = torch.Generator().manual_seed(20261208)
    print("torch", torch.__version__, "threads", torch.get_num_threads(), "weights", WEIGHTS, flush=True)

    # ---- T1 exactness, random weights, all call patterns and odd sizes
    for tr in (1, 2):
        w = rnd_weights(16 if QUICK else 32, tr, gen) + (tr,)
        for (h, ww, f) in ((5, 7, 6), (1, 4, 5), (4, 1, 5), (1, 1, 4), (6, 9, 7)):
            x = torch.randn(w[0].shape[1], f, h, ww, generator=gen, dtype=D)
            pats = ["disabled", "init_whole", "run1"]
            pats += ["run:2," + ",".join(["1"] * (f - 2)), "run:1," + ",".join(["1"] * (f - 1)), "run:3,2," + ",".join(
                ["1"] * (f - 5)) if f > 5 else "run:3,%d" % (f - 3)]
            if tr == 2:
                pats.append("frames")
            for p in pats:
                check_exact("rnd tr=%d %dx%d F=%d" % (tr, h, ww, f), w, x, p.rstrip(","))
            if QUICK:
                break

    # ---- T2 negative controls (random weights): each must break, in the right place
    w2 = rnd_weights(16, 2, gen) + (2,)
    w1t = rnd_weights(16, 1, gen) + (1,)
    x2 = torch.randn(16, 5, 5, 7, generator=gen, dtype=D)
    for w, pat, tag in ((w2, "run:2,1,1,1", "rnd tr=2 5x7"), (w1t, "run1", "rnd tr=1 5x7")):
        check_fault(tag, w, x2, pat, "swap_phase", "any")
        check_fault(tag, w, x2, pat, "shift", "any")
        check_fault(tag, w, x2, pat, "drop_slice", "any")
        check_fault(tag, w, x2, pat, "no_edge", "edges")
        check_fault(tag, w, x2, pat, "head_zero", "frames:0,1")
    check_fault("rnd tr=2 5x7", w2, x2, "run:2,1,1,1", "ring_tag", "any")
    check_fault("rnd tr=2 5x7", w2, x2, "frames", "ring_tag", "any")

    # ---- T3 real weights (fp16 as stored, computed in fp64)
    if WEIGHTS:
        rw = real_weights(WEIGHTS)
        for blk, pat_list in ((0, ["run:2,1,1", "disabled"]), (1, ["frames", "run:2,1,1"]), (2, ["run1", "disabled"])):
            w = rw[blk]
            c = w[0].shape[1]
            f = 4 if w[4] == 2 else 5
            hh, ww = (4, 6) if QUICK else (6, 10)
            x = torch.randn(c, f, hh, ww, generator=gen, dtype=D)
            for p in pat_list:
                check_exact("REAL up_blocks.%d C=%d tr=%d %dx%d" % (blk, c, w[4], hh, ww), w, x, p)
            if blk == 2:
                check_fault("REAL up_blocks.2", w, x, "run1", "no_edge", "edges")
                check_fault("REAL up_blocks.2", w, x, "run1", "head_zero", "frames:0,1")
            if blk == 1:
                check_fault("REAL up_blocks.1", w, x, "frames", "swap_phase", "any")
                check_fault("REAL up_blocks.1", w, x, "frames", "ring_tag", "any")

    # ---- T4 FLOP table: one 2560x1440 output frame (latent 180x320), and per tile with the 3x2 tiling overlap
    rows = U.decoder_flops(180, 320)
    tot_now = sum(r[1] for r in rows)
    tot_fold = sum(r[2] if r[2] is not None else r[1] for r in rows)
    print("FLOP per 2560x1440 output frame (decoder convs, amortised over the temporal rate):")
    for name, now, fold in rows:
        print("  %-58s %8.2f TF  -> %8.2f TF" % (name, now / 1e12, (fold if fold is not None else now) / 1e12))
    print("  %-58s %8.2f TF  -> %8.2f TF  (-%.1f %%)" % ("TOTAL", tot_now / 1e12, tot_fold / 1e12,
                                                         100 * (1 - tot_fold / tot_now)))
    results["flops"] = {"rows": [[r[0], r[1], r[2]] for r in rows], "total_now": tot_now, "total_fold": tot_fold}

    # ---- T5 fp16 analysis, real weights, gaussian activations at two scales
    if WEIGHTS:
        rw = real_weights(WEIGHTS)
        for blk in (0, 1, 2):
            w = rw[blk]
            c = w[0].shape[1]
            f = 3 if w[4] == 2 else 4
            hh, ww = (6, 8) if QUICK else (12, 16)
            for s in (1.0, 4.0):
                x16 = (torch.randn(c, f, hh, ww, generator=gen, dtype=D) * s).to(torch.float16)
                fp16_analysis("REAL up_blocks.%d x~N(0,%g)" % (blk, s), w, x16)
            fp16_analysis("REAL up_blocks.%d ramp" % blk, w, ramp(c, f, hh, ww, gen, 1.0))

    verdict = "FOLD_TEST_PASS" if ok_all else "FOLD_TEST_FAIL"
    results["verdict"] = verdict
    if JSON:
        with open(JSON, "w") as fh:
            json.dump(results, fh, indent=1)
    print(verdict)


if __name__ == "__main__":
    main()
