#!/bin/bash
# read-only: node inputs of one prod prompt (from the P0 history copy) for ImageScaleBy, SaveVideo, PostProcessing, RIFE.
F=$(ls /data/ep01/ops4k/P0/raw2_175208/history/*.json | head -n 1)
echo "file $F"
python3 - "$F" <<'EOF'
import json, sys
h = json.load(open(sys.argv[1]))
g = h["prompt"][2]
for nid, n in sorted(g.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0):
    if n["class_type"] in ("ImageScaleBy", "SaveVideo", "CreateVideo", "SeedVR2PostProcessing", "FrameInterpolate",
                           "VAEEncodeTiled", "VAEDecodeTiled", "SeedVR2Preprocess", "LoadVideo", "GetVideoComponents"):
        ins = {k: v for k, v in n["inputs"].items() if not isinstance(v, list)}
        print(nid, n["class_type"], json.dumps(ins)[:300])
EOF
