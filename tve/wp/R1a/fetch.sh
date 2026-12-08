#!/bin/bash
# local: download 4K masters (ok after 17:27Z) and Wan 720p masters for the RIFE phase check
L=G:/PearlCoin/cmp50-studio/tools/lm.py
for s in 001 002 003 004 005; do
  MSYS_NO_PATHCONV=1 PYTHONUTF8=1 python $L get /data/ep01/sr4k/$s/sr.mov G:/Multfilm/_analysis/rife/sr4k/$s.mov
  echo "GET sr $s rc=$?"
done
for s in 029 037 040 084; do
  MSYS_NO_PATHCONV=1 PYTHONUTF8=1 python $L get /data/ep01/wan/$s/master.mov G:/Multfilm/_analysis/rife/wan/$s.mov
  echo "GET wan $s rc=$?"
done
echo FETCH_DONE
