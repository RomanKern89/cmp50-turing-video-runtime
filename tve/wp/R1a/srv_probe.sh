#!/bin/bash
date -u
for g in 0 1; do echo "== prod4k_g$g.log"; tail -n 40 /data/ep01/prod4k_g$g.log; done
echo "== prod4k.log"; tail -n 15 /data/ep01/prod4k.log
echo "== sr4k dirs"; ls -la --time-style=+%H:%M:%S /data/ep01/sr4k/ | tail -n 30
echo "== bad"; ls /data/ep01/bad | tr '\n' ' '; echo
echo PROBE_DONE
