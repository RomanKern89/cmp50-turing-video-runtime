#!/bin/bash
for g in 0 1; do f=/data/ep01/prod4k_g$g.log; [ -f $f ] && { echo "== $f"; grep -h "^SR4K" $f | tail -40; }; done
true
