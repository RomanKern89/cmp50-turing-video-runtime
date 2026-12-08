#!/bin/bash
# W0 negative control for the sync verification: plant a modified file and an extra file in the DEV tree only;
# the same dry-run that devcomfy.sh sync uses must list both; a re-sync must restore 0 differences.
DEV=/opt/ai/ComfyUI-dev
EXCL=(--exclude=/models --exclude=/input --exclude=/output --exclude=/temp --exclude=/DEV_COPY.txt)
echo "# planted" >> "$DEV/README.md"
echo "x = 1" > "$DEV/comfy/zz_w0_planted.py"
echo "--- dry-run with planted changes (expected 2 items):"
rsync -a -O --dry-run --delete --itemize-changes "${EXCL[@]}" /opt/ai/ComfyUI/ "$DEV/"
echo "items: $(rsync -a -O --dry-run --delete --itemize-changes "${EXCL[@]}" /opt/ai/ComfyUI/ "$DEV/" | wc -l)"
echo "--- re-sync:"
/home/lmserver/mf1207/ops4k/devcomfy.sh sync 2>&1 | grep -E 'verify|SYNC|FAIL'
echo "planted file present after re-sync: $([ -e "$DEV/comfy/zz_w0_planted.py" ] && echo yes || echo no) (expected no)"
cmp /opt/ai/ComfyUI/README.md "$DEV/README.md" && echo "README.md identical to prod again"
