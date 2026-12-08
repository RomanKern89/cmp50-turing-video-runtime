"""RT6: short summary of a gate_<ts>.json (plain python3, no torch). usage: gate_summary.py [JSON] (default: newest
/data/ep01/ops4k/RT6/gate_*.json that is not a smoke run)."""
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = sys.argv[1] if len(sys.argv) > 1 else max(
    (p for p in glob.glob("/data/ep01/ops4k/RT6/gate_*.json") if "_small" not in p), key=os.path.getmtime)
d = json.load(open(path))
print(path, d.get("device"), "SMs", d.get("sms"), "verdict:", d.get("verdict"))


def med(rows, k):
    v = sorted(r.get(k, float("nan")) for r in rows)
    return v[len(v) // 2]


k = d.get("kernel")
if isinstance(k, list):
    print("kernel: shape | equal(all 4) k1v1 | v5 TF  v6 TF  ratio | MHz v5/v6 | W v5/v6 | cap v6 | v6 TF/GHz %peak")
    r5, r6, wsum5, wsum6 = [], [], 0.0, 0.0
    for r in k:
        s5, s6 = r["v5"], r["v6"]
        t5, t6 = med(s5, "tf"), med(s6, "tf")
        r5.append(t5)
        r6.append(t6)
        print("  %-28s | %s %s | %5.1f %5.1f x%.3f | %4.0f/%4.0f | %3.0f/%3.0f | %3.0f%% | %5.1f %3.0f%%" % (
            r["shape"], all(r["equal"].values()), r.get("equal_k1v1_cubin"), t5, t6, t6 / t5, med(s5, "mhz"),
            med(s6, "mhz"), med(s5, "w"), med(s6, "w"), 100 * med(s6, "cap_frac"), med(s6, "tf_per_ghz"),
            med(s6, "pct_peak")))
    prod = [i for i, r in enumerate(k) if r["shape"][3] * r["shape"][4] >= 256 * 384]
    print("  geomean v6/v5 on production shapes (%d): x%.3f" % (len(prod), __import__("math").exp(
        sum(__import__("math").log(r6[i] / r5[i]) for i in prod) / max(len(prod), 1))))
elif k is not None:
    print("kernel:", k)
f = d.get("fold")
if isinstance(f, dict) and "module" in f:
    for r in f["module"]:
        print("fold up_blocks.%d: unfolded %.3e folded %.3e (x%.3f) pat %.1e floor %.2e neg %.2e %s" % (
            r["block"], r["unfolded"]["rel_rms"], r["folded"]["rel_rms"], r["ratio"], r["folded"]["pat"], r["floor"],
            r["neg_swapped"]["rel_rms"], "PASS" if r["pass"] else "FAIL"))
    for r in f["speed"]:
        print("fold speed up_blocks.%d %s G=%d: fold %.1f ms %.1f TF | x%.2f vs v5-unfolded, x%.2f vs v6 | %.0f MHz %.0f W" % (
            r["block"], r["lowres"], r["G"], r["fold"]["ms"], r["fold"]["tf"], r["speedup_vs_v5"], r["speedup_vs_v6"],
            r["fold"].get("mhz", 0), r["fold"].get("w", 0)))
elif f is not None:
    print("fold:", f)
e = d.get("e2e")
if isinstance(e, dict) and "psnr_fold" in e:
    print("e2e %s: PSNR vs fp32 unfold %.2f fold %.2f (fold-unfold %.2f) neg %.2f | locked p2 %.1e/%.1e p4 %.1e/%.1e "
          "p8 %.1e/%.1e | t unfold %.2fs fold %.2fs (x%.3f) | %s" % (
              e["video"], e["psnr_unfold"], e["psnr_fold"], e["psnr_fold_vs_unfold"], e["psnr_neg"],
              e["locked2_unfold"], e["locked2_fold"], e["locked4_unfold"], e["locked4_fold"], e["locked8_unfold"],
              e["locked8_fold"], e["t_unfold_s"], e["t_fold_s"], e["t_unfold_s"] / e["t_fold_s"],
              "PASS" if e["pass"] else "FAIL"))
elif e is not None:
    print("e2e:", e)
