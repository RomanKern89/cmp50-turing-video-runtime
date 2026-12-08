#!/bin/bash
cat > /data/ep01/ops4k/S1/probe_consts.py <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("x", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c = m.run_graph.__code__
print(sys.version.split()[0], "consts:", [k for k in c.co_consts if not isinstance(k, str)], "vars:", c.co_varnames)
PY
python3 /data/ep01/ops4k/S1/probe_consts.py /data/ep01/ops4k/S1/cmp50_video.s11.py </dev/null
