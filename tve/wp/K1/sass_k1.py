"""K-1 proof from SASS (cuobjdump -sass of the built cubins), no GPU.
usage: python sass_k1.py FILE.sass [FILE.sass ...]
Per kernel: the 128 HMMA.1688.F32 of the main loop (2 kk x 4 mt x 8 nt x 2 k-halves). Each accumulator (destination
register quad, D == C) gets 4 HMMAs per K tile: (kk0 lo, kk0 hi, kk1 lo, kk1 hi). For each dependent pair (lo, hi) of
one 16-wide k step it reports
  order   A_hi - A_lo and B_hi - B_lo: (+2, +1) = k 0-7 then k 8-15 (v4 order; ldmatrix.x4 gives a0..a3 in R+0..R+3,
          b[np][hi], b[np][hi+1] in consecutive registers); (-2, -1) = k 8-15 first (the kswap control)
  gap     HMMAs issued between the pair (the source of v4 issues the pair back to back; K-1 puts one warp-tile pass
          between them - what ptxas does with either is what this measures)
Verdict: "k 0-7 then k 8-15" when every pair has order (+2, +1) (the v4 summation order), "k-halves SWAPPED" when every
pair has (-2, -1), else UNCLEAR. Fact found 2026-12-08: ptxas already interleaves the pair in v4 (min gap 6, median
31) and the K-1 source gives an instruction-identical kernel (sass_diff.py), so K-1 changes nothing in the binary.
"""
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HM = re.compile(r"HMMA\.1688\.F32\s+R(\d+),\s*R(\d+),\s*R(\d+),\s*R(\d+)")


def kernels(path):
    cur, out = None, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if "Function :" in line:
            cur = line.split("Function :")[1].strip()
            out[cur] = []
        elif cur is not None:
            m = HM.search(line)
            if m:
                out[cur].append(tuple(int(x) for x in m.groups()))
    return out


summary = []
for path in sys.argv[1:]:
    for name, hm in kernels(path).items():
        bad_dc = sum(1 for d, a, b, c in hm if d != c)  # renamed accumulators (followed below)
        seq = defaultdict(list)  # accumulator chain -> [(issue index, A, B)]; D may differ from C (renaming), so a
        where = {}               # chain is followed through registers: C names the chain, D is where it lives next
        for i, (d, a, b, c) in enumerate(hm):
            ch = where.pop(c, None)
            if ch is None:
                ch = len(seq)
            seq[ch].append((i, a, b))
            where[d] = ch
        orders, gaps = Counter(), []
        for d, lst in seq.items():
            for j in range(0, len(lst) - 1, 2):
                (i0, a0, b0), (i1, a1, b1) = lst[j], lst[j + 1]
                orders[(a1 - a0, b1 - b0)] += 1
                gaps.append(i1 - i0 - 1)
        per_acc = Counter(len(v) for v in seq.values())
        pairs = sum(orders.values())
        if orders == Counter({(2, 1): pairs}):
            verdict = "k 0-7 then k 8-15"
        elif orders == Counter({(-2, -1): pairs}):
            verdict = "k-halves SWAPPED"
        else:
            verdict = "UNCLEAR"
        line = ("%-22s %-18s HMMA %3d accs %2d (x%s) D!=C %d | pairs %d order %s | gap min %d med %.0f max %d -> %s"
                % (path.split("/")[-1].split("\\")[-1], name, len(hm), len(seq), dict(per_acc), bad_dc, pairs,
                   dict(orders), min(gaps), statistics.median(gaps), max(gaps), verdict))
        print(line)
        summary.append((path, name, verdict))
print("SASS_K1_DONE")
