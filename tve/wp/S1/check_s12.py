# -*- coding: utf-8 -*-
"""S1.2 offline checks (no GPU, no server): the new window rule and SKIP logic of the candidate sr4k.py against the
server sr4k.py dd72095f and final_cut_4k.py - the code under test is the real code text of each file:
  new  = functions window/up_to_date/even_chunks of tve/wp/S1/sr4k.py (imported; main() is not run),
  old  = the window assignment and the SKIP condition cut out of base/sr4k.dd72095f.py by ast and executed,
  cut  = the check block of prod/final_cut_4k.py (from "a, b = plan[" to "parts.append") cut out and executed.
Inputs: masters.json (collect_masters.py on the server: master frame counts, mtimes, finished win.json),
        base/edit_plan.server.json (== prod/edit_plan.json).
usage: python check_s12.py [--sr4k PATH]   (PATH: a deliberately broken copy for the negative control)"""
import ast
import importlib.util
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "sr4k.py")
if "--sr4k" in sys.argv:
    NEW = sys.argv[sys.argv.index("--sr4k") + 1]
OLD = os.path.join(HERE, "base", "sr4k.dd72095f.py")
CUT = "G:/Multfilm/episodes/ep01/prod/final_cut_4k.py"
CHUNK = "21/1"   # prod4k_chunk.txt of the running pass (SR4K_CHUNK)
MODEL = "7b"

os.environ.pop("SR4K_TAIL", None)
spec = importlib.util.spec_from_file_location("sr4k_new", NEW)
new = importlib.util.module_from_spec(spec)
spec.loader.exec_module(new)
assert new.tail_mode() == "4", new.tail_mode()   # 2026-12-08 evening: tail is a switch, default = old tail 4

old_src = open(OLD, encoding="utf-8").read()
old_tree = ast.parse(old_src)
old_win_stmt, old_skip_expr = None, None
for node in ast.walk(old_tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple) and \
            [getattr(e, "id", None) for e in node.targets[0].elts] == ["s0", "s1"]:
        old_win_stmt = ast.get_source_segment(old_src, node)
    if isinstance(node, ast.If) and "old.get(\"src\") == [s0, s1]" in (ast.get_source_segment(old_src, node.test) or ""):
        old_skip_expr = ast.get_source_segment(old_src, node.test)
assert old_win_stmt and old_skip_expr, (old_win_stmt, old_skip_expr)
print("old window code : %s" % old_win_stmt)
print("old SKIP code   : %s" % " ".join(old_skip_expr.split()))
old_margin = 4
for node in old_tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "MARGIN":
        old_margin = ast.literal_eval(node.value)


def old_window(a, b, nb):
    ns = {"a": a, "b": b, "nb": nb, "MARGIN": old_margin}
    exec(old_win_stmt, {}, ns)
    return ns["s0"], ns["s1"]


def old_skip(old, s0, s1, win):
    return bool(eval(old_skip_expr, {}, {"old": old, "s0": s0, "s1": s1, "win": win, "model": MODEL,
                                         "CHUNK": CHUNK}))


cut_src = open(CUT, encoding="utf-8").read()
i0 = cut_src.index("    a, b = plan[")
i1 = cut_src.index("    parts.append((loc, f0, f1))")
cut_block = "\n".join(ln[4:] for ln in cut_src[i0:i1].splitlines())
print("final_cut_4k block: %d lines (%s ... %s)" % (len(cut_block.splitlines()), cut_block.splitlines()[0],
                                                    cut_block.splitlines()[-1]))


def cut_check(plan, n, win, nf):
    """Run the real final_cut_4k check block; returns 'ok' or the SystemExit text."""
    ns = {"plan": plan, "n": n, "win": win, "loc": "x.mov", "probe": lambda f: (2560, 1440, "60/1", nf)}
    try:
        exec(cut_block, {}, ns)
    except SystemExit as e:
        return str(e)
    return "ok"


M = json.load(open(os.path.join(HERE, "masters.json")))
plan = json.load(open(os.path.join(HERE, "base", "edit_plan.server.json"), encoding="utf-8"))
fails = []
tot = {"plan": 0, "old_real": 0, "new_real": 0, "old_padded": 0, "new_padded": 0}
cnt = {"old_4n1": 0, "new_4n1": 0, "clamped": 0, "tail4_same": 0, "cut_ok": 0, "cut_short_rejected": 0,
       "cut_head_rejected": 0, "chunk_warn": 0}
tails = {}


def padded(L):
    return L if L <= 1 or (L - 1) % 4 == 0 else (5 if L <= 4 else L + 4 - (L - 1) % 4)


for key in sorted(plan):
    a, b = plan[key]
    nb = M["masters"][key]["nb"]
    o0, o1 = old_window(a, b, nb)
    s0, s1 = new.window(a, b, nb, "4n1")
    L = s1 - s0
    tot["plan"] += b - a
    tot["old_real"] += o1 - o0
    tot["new_real"] += L
    tot["old_padded"] += padded(o1 - o0)
    tot["new_padded"] += padded(L)
    cnt["old_4n1"] += (o1 - o0 - 1) % 4 == 0
    cnt["new_4n1"] += (L - 1) % 4 == 0
    tails[s1 - b] = tails.get(s1 - b, 0) + 1
    if (s0, s1 - b) != (o0, s1 - b) or s0 != o0:
        fails.append("%s head changed %s vs %s" % (key, s0, o0))
    if not (s0 <= a and b <= s1 and 0 <= s1 - b <= 3):
        fails.append("%s plan [%d,%d) not inside new window [%d,%d) or tail out of 0..3" % (key, a, b, s0, s1))
    if (L - 1) % 4 != 0:
        if s1 == nb and b + (s0 + 1 - b) % 4 > nb:
            cnt["clamped"] += 1
        else:
            fails.append("%s new window %d frames is not 4n+1 and not clamped" % (key, L))
    if new.window(a, b, nb, "4") == (o0, o1):
        cnt["tail4_same"] += 1
    else:
        fails.append("%s SR4K_TAIL=4 window %s != old %s" % (key, new.window(a, b, nb, "4"), (o0, o1)))
    if padded(L) > padded(o1 - o0):
        fails.append("%s new padded length %d > old %d" % (key, padded(L), padded(o1 - o0)))
    win = {"plan": [a, b], "src": [s0, s1]}
    r = cut_check(plan, int(key), win, 3 * (L - 1) + 1)
    cnt["cut_ok"] += r == "ok"
    if r != "ok":
        fails.append("%s final_cut rejects the new window: %s" % (key, r))
    # negative controls: one frame short at the tail / at the head must be refused by final_cut_4k
    r = cut_check(plan, int(key), {"plan": [a, b], "src": [s0, b - 1]}, 3 * (b - 1 - s0 - 1) + 1)
    cnt["cut_short_rejected"] += r.startswith("plan outside master")
    r = cut_check(plan, int(key), {"plan": [a, b], "src": [a + 1, s1]}, 3 * (s1 - a - 1 - 1) + 1)
    cnt["cut_head_rejected"] += r.startswith("plan outside master")
    fpc, ov, sizes = new.even_chunks(L, 21, 1) if L > 0 else (0, 0, [0])
    cnt["chunk_warn"] += min(sizes) < new.MIN_CHUNK

print("shots %d: plan frames %d" % (len(plan), tot["plan"]))
print("window frames (real)   old %d  new %d  (%+.2f %%)" % (tot["old_real"], tot["new_real"],
                                                            100.0 * (tot["new_real"] / tot["old_real"] - 1)))
print("window frames (padded to 4n+1 = VAE/DiT work)  old %d  new %d  (%+.2f %%)" % (
    tot["old_padded"], tot["new_padded"], 100.0 * (tot["new_padded"] / tot["old_padded"] - 1)))
print("4n+1 windows: old %d, new %d (+ %d clamped at the master end, padded by the node as before)" % (
    cnt["old_4n1"], cnt["new_4n1"], cnt["clamped"]))
print("new tail e (frames after b): %s" % dict(sorted(tails.items())))
print("SR4K_TAIL=4 reproduces the old window: %d / %d" % (cnt["tail4_same"], len(plan)))
print("final_cut_4k accepts new windows: %d / %d; rejects 1-short tail: %d / %d; rejects 1-short head: %d / %d" % (
    cnt["cut_ok"], len(plan), cnt["cut_short_rejected"], len(plan), cnt["cut_head_rejected"], len(plan)))
print("even_chunks 21/1 on new windows: shots with a chunk < %d latent: %d" % (new.MIN_CHUNK, cnt["chunk_warn"]))

# SKIP on the finished prod shots (made by dd72095f with the 4-frame tail)
wins = M["wins"]
sk = {"new_skip": 0, "old_code_new_window_redo": 0, "old_code_old_window_skip": 0}
for key, old in sorted(wins.items()):
    a, b = plan[key]
    nb, mt = M["masters"][key]["nb"], M["masters"][key]["mtime"]
    s0, s1 = new.window(a, b, nb, "4n1")
    o0, o1 = old_window(a, b, nb)
    win = {"plan": [a, b], "src": [s0, s1], "model": MODEL, "master_mtime": mt, "chunk": CHUNK}
    if new.up_to_date(old, win, exact=False):
        sk["new_skip"] += 1
    else:
        fails.append("%s new SKIP would redo a finished shot: old %s new %s" % (key, old.get("src"), [s0, s1]))
    sk["old_code_new_window_redo"] += not old_skip(old, s0, s1, win)
    if old_skip(old, o0, o1, dict(win, src=[o0, o1])):
        sk["old_code_old_window_skip"] += 1
    else:
        fails.append("%s test data: the old code would not skip its own finished shot" % key)
    # negative controls of up_to_date
    neg = [
        ("tail one short", dict(old, src=[old["src"][0], b - 1])),
        ("head inside the margin", dict(old, src=[s0 + 1, old["src"][1]])),
        ("other master", dict(old, master_mtime=mt + 1)),
        ("other chunk", dict(old, chunk="auto")),
        ("other model", dict(old, model="3b")),
        ("no src", {k: v for k, v in old.items() if k != "src"}),
    ]
    for label, o in neg:
        if new.up_to_date(o, win, exact=False):
            fails.append("%s up_to_date accepted negative case: %s" % (key, label))
    if new.up_to_date(old, win, exact=True) != (old.get("src") == [s0, s1]):
        fails.append("%s exact mode differs from src equality" % key)
print("finished prod shots %d: new SKIP keeps %d; old SKIP code with the new window would redo %d; "
      "old SKIP code with the old window keeps %d; up_to_date negative cases x6 per shot: all refused = %s" % (
          len(wins), sk["new_skip"], sk["old_code_new_window_redo"], sk["old_code_old_window_skip"],
          not any("negative case" in f for f in fails)))
for f in fails[:40]:
    print("FAIL", f)
print("S12_OFFLINE %s (%d failures)" % ("PASS" if not fails else "FAIL", len(fails)))
sys.exit(1 if fails else 0)
