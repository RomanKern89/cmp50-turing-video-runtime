#!/bin/bash
# read-only: how prod4k.sh hands shots to the cards; poll interval in the live client; how sr4k.py measures seconds.
echo "== prod4k.sh md5: $(md5sum /home/lmserver/mf1207/prod4k.sh | cut -c1-8)"
grep -nE 'claim|queue|next|lock|for s|while|pause|idle|sr4k.py' /home/lmserver/mf1207/prod4k.sh | head -n 40
echo "== cmp50_video.py md5: $(md5sum /data/studio-video/bin/cmp50_video.py | cut -c1-8)"
grep -nE 'time.sleep|def run_graph|POLL|poll' /data/studio-video/bin/cmp50_video.py | head -n 20
echo "== sr4k.py md5: $(md5sum /home/lmserver/mf1207/sr4k.py | cut -c1-8)"
grep -nE 'time.time|seconds|free_worker|SR4K_FREE|sleep' /home/lmserver/mf1207/sr4k.py | head -n 20
echo "== shots done so far"
grep -cE ' ok SR4K ' /data/ep01/prod4k.log
tail -n 4 /data/ep01/prod4k.log
