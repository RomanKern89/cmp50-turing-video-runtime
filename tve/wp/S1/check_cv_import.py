# -*- coding: utf-8 -*-
"""Load cmp50_video.py the way sr4k.py does (spec_from_file_location + exec_module) under a given module name and
check the code that is actually loaded (bytecode constants), not just the source text.
usage: python3 check_cv_import.py PATH MODNAME s11|base"""
import importlib.util
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path, name, want = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location(name, path)
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
for attr in ("run_graph", "free_worker", "_queued", "add_upscale", "add_interp", "add_master", "G", "COMFY_IN",
             "COMFY_OUT", "vae_tile_px", "subprocess"):
    if not hasattr(cv, attr):
        raise SystemExit("IMPORT_CHECK_FAIL missing %s" % attr)
# Local variable names and the bare float constants: CPython 3.13 folds "a, b, c = 0.5, 3.0, 6.0" into one tuple
# constant, 3.14 keeps three separate constants - so no check on the tuple (ERR, 2026-12-08).
code = cv.run_graph.__code__
names = set(code.co_varnames)
floats = set()
for k in code.co_consts:
    floats.update(x for x in (k if isinstance(k, tuple) else (k,)) if isinstance(x, float))
s11 = {"poll", "queue_every", "lost_after", "lost_since", "next_queue"} <= names and "lost" not in names \
    and {0.5, 3.0, 6.0} <= floats
print("loaded %s as %s (python %s): run_graph S1.1 names+consts = %s, COMFY_OUT=%s" % (
    path, name, sys.version.split()[0], s11, cv.COMFY_OUT))
if (want == "s11") != s11:
    raise SystemExit("IMPORT_CHECK_FAIL expected %s" % want)
print("IMPORT_CHECK_OK %s" % want)
