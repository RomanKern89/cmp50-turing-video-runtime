#!/bin/bash
# CPU self-test of the SHORT verdict (no GPU, no ComfyUI): read-only symlinks to prod masters.
# POS: C = prod master of the picked shot itself -> S2_GATE PASS.  NEG: C = master of another shot with the same
# window length -> EQ_PROD must FAIL (and the verdict FAIL).  Pinned to 4 cores, nice 19.
S2=/data/ep01/ops4k/S2
cd "$S2" || exit 1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
VENV=/data/ai-venv-cu130/bin/python
read -r SHOT L SRC < <(python3 -B s2_pick.py "$S2/../S1/sr4k.py" "$(cat /home/lmserver/mf1207/prod4k_chunk.txt)")
echo "pick: $SHOT $L $SRC"
[[ "$SHOT" =~ ^[0-9]{3}$ ]] || { echo "S2_SHORT_MOCK FAIL (no shot)"; exit 1; }
OTHER=$(cd /data/ep01/sr4k && for k in *; do [ "$k" != "$SHOT" ] && [ -f "$k/win.json" ] && python3 -c "import json,sys
s = json.load(open(sys.argv[1]))['src']; sys.exit(0 if s[1] - s[0] == int(sys.argv[2]) else 1)" "$k/win.json" "$L" && { echo "$k"; break; }; done)
echo "neg shot: $OTHER"
mk() {  # dir source_shot
  local G=$1 src=$2
  rm -rf "$G"; mkdir -p "$G/C/$SHOT"
  ln -s "/data/ep01/sr4k/$src/sr.mov" "$G/C/$SHOT/sr.mov"
  python3 - "/data/ep01/sr4k/$SHOT/win.json" "$G/C/$SHOT/win.json" "$G/meta.json" "$SHOT" "$S2" <<'EOF'
import json, sys, hashlib
w = json.load(open(sys.argv[1])); w["master"] = "async"; w["graph_seconds"] = 1.0
json.dump(w, open(sys.argv[2], "w"))
node = sys.argv[5] + "/node/prores_async.py"
json.dump({"card": 0, "shot": sys.argv[4], "plan": [0, 1], "plan_a": 0, "chunk": "21/1", "limit": 600, "node": node,
           "node_md5": hashlib.md5(open(node, "rb").read()).hexdigest(), "sr4k": "-", "sr4k_md5": "mockmockmock",
           "ts": "mock", "dev": "-", "mode": "short", "prod_root": "/data/ep01/sr4k", "raw_dir": "/dev/shm/cmp50sr",
           "port": 8190}, open(sys.argv[3], "w"))
EOF
  printf 'G_PRE\tPASS\tmock\nG_INSTALL\tPASS\tmock\nG_NODE\tPASS\tmock\n' > "$G/gate_checks.tsv"
  printf 'C\t0\t0\t1\n' > "$G/renders.tsv"
  echo "unit=sr4kfin-mock before_stop=active after_stop=active after_start=inactive start_rc=0" > "$G/restart.txt"
}
mk "$S2/mockshort/pos" "$SHOT"
mk "$S2/mockshort/neg" "$OTHER"
for t in pos neg; do
  timeout 400 taskset -c 32-35 nice -n 19 "$VENV" -B s2_verdict.py "$S2/mockshort/$t" --wait-max 5 > "$S2/mockshort/$t.log" 2>&1
  echo "rc_$t=$?" >> "$S2/mockshort/$t.log"
  echo "== $t"; grep -E '^(CHECK|S2_GATE|rc_)' "$S2/mockshort/$t.log" | cut -c1-260
done
P=$(grep -c '^S2_GATE PASS' "$S2/mockshort/pos.log"); N=$(grep -c '^CHECK EQ_PROD   FAIL' "$S2/mockshort/neg.log")
NF=$(grep -c '^S2_GATE FAIL' "$S2/mockshort/neg.log")
[ "$P" = 1 ] && [ "$N" = 1 ] && [ "$NF" = 1 ] && R=PASS || R=FAIL
echo "S2_SHORT_MOCK $R (pos PASS=$P, neg EQ_PROD FAIL=$N, neg verdict FAIL=$NF)"
rm -f "$S2"/mockshort/*/neg_drop.mov
