import re, sys, difflib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
def fn(path, name):
    out, cur = [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        if "Function :" in line:
            cur = line.split("Function :")[1].strip(); continue
        if cur == name:
            m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;", line)
            if m: out.append(m.group(1))
    return out
pairs = [(a.split(':')[0], a.split(':')[1]) for a in sys.argv[1:]]
seqs = [fn(p, n) for p, n in pairs]
for (p, n), s in zip(pairs, seqs):
    print(p, n, "instr", len(s), "HMMA", sum("HMMA" in x for x in s))
base = seqs[0]
for (p, n), s in zip(pairs[1:], seqs[1:]):
    sm = difflib.SequenceMatcher(a=base, b=s, autojunk=False)
    print("vs", p, n, "identical" if base == s else "ratio %.4f, opcodes non-equal %d" % (sm.ratio(), sum(1 for t in sm.get_opcodes() if t[0] != 'equal')))
    hb = [x for x in base if "HMMA" in x]; hs = [x for x in s if "HMMA" in x]
    print("   HMMA sequence identical:", hb == hs)
