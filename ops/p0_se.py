#!/usr/bin/env python3
"""P0: least-squares intercept/slope with standard errors from the journal table of p0_analyze out_main.txt.
Second, independent recomputation of the 'shot = a + b x frames' fit (read-only, no GPU)."""
import sys, math
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def fit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in res) / (n - 2)
    se_b = math.sqrt(s2 / sxx); se_a = math.sqrt(s2 * (1.0 / n + mx * mx / sxx))
    return a, b, se_a, se_b, math.sqrt(s2), n, min(xs), max(xs)

path = sys.argv[1]
rows = []
injour = False
for line in open(path, encoding="utf-8"):
    if line.startswith("## Journal"):
        injour = True; continue
    if injour and line.startswith("## "):
        break
    if not injour or not line.startswith("| ") or "---" in line or "GPU" in line:
        continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    try:
        gpu, idx, shot, fr, ex, win, ok, disk = c[0], int(c[1]), c[2], int(c[3]), float(c[4]), float(c[5]), c[6], c[7]
    except (ValueError, IndexError):
        continue
    rows.append((gpu, shot, fr, ex, win, ok == "True", disk == "True"))

print("journal rows parsed:", len(rows))
for label, sel, col in (("executed-in, no disk load", lambda r: r[5] and not r[6], 3),
                        ("executed-in, all", lambda r: r[5], 3),
                        ("prod4k.log win s, no disk load", lambda r: r[5] and not r[6], 4)):
    s = [r for r in rows if sel(r)]
    a, b, sa, sb, rms, n, lo, hi = fit([r[2] for r in s], [r[col] for r in s])
    print(f"{label}: n={n} frames {lo}..{hi}: a={a:.2f} s (SE {sa:.2f}), b={b:.4f} s/frame (SE {sb:.4f}), rms {rms:.2f} s;"
          f" 95% CI a [{a - 2.07 * sa:.1f}, {a + 2.07 * sa:.1f}]")
    for f in (51, 66, 91):
        print(f"   at {f} frames: fit {a + b * f:.1f} s vs lead model 13 + 4.5 x f = {13 + 4.5 * f:.1f} s")
