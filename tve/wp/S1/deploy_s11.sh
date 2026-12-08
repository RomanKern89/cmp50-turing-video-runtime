#!/bin/bash
# S1.1 deploy (root): /data/studio-video/bin/cmp50_video.py d68997e3 -> 7fe4debd (run_graph polls /history every 0.5 s).
# Atomic: backup to /data/ep01/ops4k/rollback_<UTC>/, checks on the uploaded copy, temp file in the same dir + mv.
# Each prod shot is a new python3 sr4k.py process that loads this file again -> takes effect from the next shot.
set -euo pipefail
F=/data/studio-video/bin/cmp50_video.py
S=/data/ep01/ops4k/S1
NEWSRC=$S/cmp50_video.s11.py
OLD_MD5=d68997e334bd9232bba4f11b8483425c
NEW_MD5=7fe4debd8bb6c0a260475413e5c44ec2
TS=$(date -u +%Y%m%dT%H%M%SZ)
RB=/data/ep01/ops4k/rollback_$TS
echo "S1.1 deploy start $TS, python3 = $(command -v python3) $(python3 --version 2>&1)"
cur=$(md5sum $F | cut -d' ' -f1)
[ "$cur" = "$OLD_MD5" ] || { echo "ABORT: current $F md5 $cur != $OLD_MD5"; exit 2; }
new=$(md5sum $NEWSRC | cut -d' ' -f1)
[ "$new" = "$NEW_MD5" ] || { echo "ABORT: uploaded md5 $new != $NEW_MD5"; exit 2; }
mkdir -p $RB
cp -p $F $RB/cmp50_video.py
[ "$(md5sum $RB/cmp50_video.py | cut -d' ' -f1)" = "$OLD_MD5" ] || { echo "ABORT: backup md5"; exit 2; }
echo "backup: $RB/cmp50_video.py"
python3 -m py_compile $NEWSRC </dev/null
echo "py_compile OK"
python3 $S/check_cv_import.py $NEWSRC cv_s11_pre s11 </dev/null
TMP=/data/studio-video/bin/.cmp50_video.py.s11.$TS
cp $NEWSRC $TMP
chown root:root $TMP
chmod 755 $TMP
mv -f $TMP $F
[ "$(md5sum $F | cut -d' ' -f1)" = "$NEW_MD5" ] || { echo "POST: md5 mismatch after mv"; exit 3; }
python3 $S/check_cv_import.py $F cv s11 </dev/null
ls -la --time-style=full-iso $F $RB/cmp50_video.py
echo "ROLLBACK (root): cp -p $RB/cmp50_video.py $F.rb && mv -f $F.rb $F"
echo "DEPLOY_S11_OK $(date -u +%T)"
